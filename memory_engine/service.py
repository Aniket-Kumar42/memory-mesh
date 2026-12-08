"""High-level orchestration service for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from database.models import MemoryNode
from database.repository import MemoryRepository
from memory_engine.contradiction_engine import ContradictionEngine
from memory_engine.extractor import ClaimExtractor
from memory_engine.graph_manager import MemoryGraphManager
from memory_engine.retriever import ContextAwareRetriever
from memory_engine.temporal import compute_temporal_status, normalize_dt, utc_now_naive
from utils.config import SOURCE_RELIABILITY_DEFAULTS
from utils.embeddings import EmbeddingIndex


class MemoryMeshService:
    """Coordinates claim extraction, contradiction checks, temporal bounds, graph, and retrieval."""

    def __init__(self, embedding_index: EmbeddingIndex) -> None:
        self.embeddings = embedding_index
        self.extractor = ClaimExtractor()
        self.contradiction_engine = ContradictionEngine(embedding_index)
        self.retriever = ContextAwareRetriever(embedding_index)

    def sync_index(self, db: Session) -> None:
        repo = MemoryRepository(db)
        nodes = repo.list_all_for_index()
        self.embeddings.rebuild([(n.id, n.statement) for n in nodes])

    def ingest(
        self,
        db: Session,
        *,
        statement: str,
        source_id: str = "manual_input",
        source_type: str = "user_note",
        reliability_score: float | None = None,
        confidence: float = 0.85,
        context_env: str | None = None,
        context_domain: str | None = None,
        valid_from: datetime | None = None,
        depends_on_ids: list[int] | None = None,
    ) -> dict:
        repo = MemoryRepository(db)
        if not self.embeddings.id_map:
            self.sync_index(db)

        rel_score = (
            reliability_score
            if reliability_score is not None
            else SOURCE_RELIABILITY_DEFAULTS.get(source_type, 0.70)
        )
        effective_vf = normalize_dt(valid_from) or utc_now_naive()

        claim = self.extractor.extract(
            statement,
            context_env=context_env,
            context_domain=context_domain,
            valid_from=effective_vf,
        )

        # Gather candidates via exact subject + vector search
        subject_candidates = repo.find_by_subject(claim.subject, exclude_rejected=True)
        vector_hits = self.embeddings.search(claim.statement, top_k=6)
        candidate_map: dict[int, MemoryNode] = {n.id: n for n in subject_candidates}
        for mem_id, sim in vector_hits:
            if sim >= 0.30 and mem_id not in candidate_map:
                node = repo.get_memory(mem_id)
                if node is not None:
                    candidate_map[node.id] = node

        decision = self.contradiction_engine.evaluate(
            claim,
            list(candidate_map.values()),
            incoming_reliability=rel_score,
            incoming_confidence=confidence,
        )

        target_node = repo.get_memory(decision.target_memory_id) if decision.target_memory_id else None
        affected_dependents: list[dict] = []
        resulting_node: MemoryNode

        # Handle corroboration without creating a redundant duplicate memory node
        if decision.action == "COEXIST" and decision.edge_type == "CORROBORATES" and target_node is not None:
            conf_before = target_node.confidence
            target_node.confidence = decision.confidence_after
            repo.add_provenance(
                memory_id=target_node.id,
                source_id=source_id,
                source_type=source_type,
                reliability_score=rel_score,
                evidence_snippet=statement,
            )
            repo.add_audit_log(
                incoming_statement=statement,
                candidate_memory_id=target_node.id,
                resulting_memory_id=target_node.id,
                action="COEXIST",
                reason=decision.reason,
                confidence_before=conf_before,
                confidence_after=target_node.confidence,
                affected_dependents=[],
            )
            db.commit()
            return {
                "action": "COEXIST",
                "edge_type": "CORROBORATES",
                "reason": decision.reason,
                "evaluation_mode": decision.evaluation_mode,
                "extraction_mode": claim.extraction_mode,
                "memory": repo.get_memory(target_node.id),
                "target_memory_id": target_node.id,
                "affected_dependents": [],
            }

        # Apply state transition on existing target memory if needed
        conf_before = target_node.confidence if target_node else None
        if target_node is not None and decision.mark_existing_status:
            target_node.status = decision.mark_existing_status
            if decision.action in {"REPLACE", "MODIFY"}:
                target_node.valid_to = claim.valid_from or effective_vf
                target_node.temporal_status = "historical"

        new_temporal_status = (
            "historical"
            if decision.action == "REJECT"
            else compute_temporal_status(claim.valid_from or effective_vf, claim.valid_to)
        )

        resulting_node = repo.create_memory(
            statement=claim.statement,
            subject=claim.subject,
            predicate=claim.predicate,
            object_value=claim.object_value,
            polarity=claim.polarity,
            context_env=claim.context_env,
            context_domain=claim.context_domain,
            context_scope=claim.context_scope,
            tags=claim.tags,
            valid_from=claim.valid_from or effective_vf,
            valid_to=claim.valid_to,
            temporal_status=new_temporal_status,
            status=decision.mark_new_status,
            confidence=decision.confidence_after,
        )
        repo.add_provenance(
            memory_id=resulting_node.id,
            source_id=source_id,
            source_type=source_type,
            reliability_score=rel_score,
            evidence_snippet=statement,
        )

        if target_node is not None and decision.edge_type:
            repo.add_edge(
                source_memory_id=resulting_node.id,
                target_memory_id=target_node.id,
                relation_type=decision.edge_type,
                reason=decision.reason,
            )

        # Link explicit or inferred dependencies
        linked_dep_ids = set(depends_on_ids or [])
        if claim.depends_on_terms:
            all_active = repo.list_memories(statuses=["active", "disputed", "needs_review"])
            for cand in all_active:
                if cand.id == resulting_node.id:
                    continue
                cand_blob = f"{cand.subject} {cand.object_value} {cand.statement}".lower()
                if all(term in cand_blob for term in claim.depends_on_terms):
                    linked_dep_ids.add(cand.id)

        for dep_id in sorted(linked_dep_ids):
            if dep_id != resulting_node.id and repo.get_memory(dep_id) is not None:
                repo.add_edge(
                    source_memory_id=resulting_node.id,
                    target_memory_id=dep_id,
                    relation_type="DEPENDS_ON",
                    reason="Extracted or explicit dependency relationship",
                )

        if target_node is not None:
            affected_dependents = MemoryGraphManager.propagate_dependency_staleness(
                repo, target_node, decision.action
            )

        repo.add_audit_log(
            incoming_statement=statement,
            candidate_memory_id=target_node.id if target_node else None,
            resulting_memory_id=resulting_node.id,
            action=decision.action,
            reason=decision.reason,
            confidence_before=conf_before,
            confidence_after=resulting_node.confidence,
            affected_dependents=affected_dependents,
        )
        db.commit()
        self.embeddings.add(resulting_node.id, resulting_node.statement)

        return {
            "action": decision.action,
            "edge_type": decision.edge_type,
            "reason": decision.reason,
            "evaluation_mode": decision.evaluation_mode,
            "extraction_mode": claim.extraction_mode,
            "memory": repo.get_memory(resulting_node.id),
            "target_memory_id": target_node.id if target_node else None,
            "affected_dependents": affected_dependents,
        }

    def resolve_manual(
        self,
        db: Session,
        *,
        memory_id: int,
        new_status: str,
        resolution_note: str,
        supersede_memory_id: int | None = None,
    ) -> MemoryNode | None:
        repo = MemoryRepository(db)
        node = repo.get_memory(memory_id)
        if node is None:
            return None

        prev_conf = node.confidence
        node.status = new_status
        if new_status == "active":
            node.stale_reason = None
            node.temporal_status = "current"
            node.valid_to = None
        elif new_status == "superseded":
            node.temporal_status = "historical"
            node.valid_to = utc_now_naive()

        if supersede_memory_id and supersede_memory_id != memory_id:
            other = repo.get_memory(supersede_memory_id)
            if other:
                other.status = "superseded"
                other.temporal_status = "historical"
                other.valid_to = utc_now_naive()
                repo.add_edge(
                    source_memory_id=node.id,
                    target_memory_id=other.id,
                    relation_type="SUPERSEDES",
                    reason=resolution_note,
                )

        repo.add_audit_log(
            incoming_statement=node.statement,
            candidate_memory_id=supersede_memory_id,
            resulting_memory_id=node.id,
            action="MANUAL_RESOLVE",
            reason=resolution_note,
            confidence_before=prev_conf,
            confidence_after=node.confidence,
            affected_dependents=[],
        )
        db.commit()
        return repo.get_memory(node.id)

    def run_conflict_demo(self, db: Session, reset_first: bool = True) -> list[dict]:
        """Run a multi-step demonstration covering REPLACE, DEPENDENCY CASCADE, COEXIST, MODIFY, REJECT, and DISPUTED."""
        repo = MemoryRepository(db)
        if reset_first:
            repo.clear_all()
            db.commit()
            self.embeddings.rebuild([])

        t0 = utc_now_naive() - timedelta(days=30)
        t1 = utc_now_naive() - timedelta(days=25)
        t2 = utc_now_naive() - timedelta(days=10)
        t3 = utc_now_naive() - timedelta(days=5)
        t4 = utc_now_naive() - timedelta(days=2)
        t5 = utc_now_naive() - timedelta(days=1)

        steps = [
            {
                "statement": "Server A uses Python 3.10.",
                "source_id": "infra-inventory",
                "source_type": "deployment_log",
                "context_env": "production",
                "valid_from": t0,
                "confidence": 0.90,
            },
            {
                "statement": "Billing Service depends on Python 3.10 on Server A.",
                "source_id": "service-manifest",
                "source_type": "documentation",
                "context_env": "production",
                "valid_from": t1,
                "confidence": 0.88,
            },
            {
                "statement": "Server A uses Python 3.11 in staging.",
                "source_id": "staging-ci",
                "source_type": "deployment_log",
                "context_env": "staging",
                "valid_from": t2,
                "confidence": 0.88,
            },
            {
                "statement": "Server A migrated to Python 3.12.",
                "source_id": "deploy-pipeline-482",
                "source_type": "system_telemetry",
                "context_env": "production",
                "valid_from": t3,
                "confidence": 0.95,
            },
            {
                "statement": "Server A still uses Python 3.10.",
                "source_id": "slack-thread-old",
                "source_type": "unverified_rumor",
                "context_env": "production",
                "valid_from": t4,
                "confidence": 0.40,
            },
            {
                "statement": "Database backups run daily.",
                "source_id": "ops-runbook-v1",
                "source_type": "documentation",
                "context_env": "production",
                "valid_from": t2,
                "confidence": 0.82,
            },
            {
                "statement": "Database backups run daily at 02:00 UTC with 30-day retention.",
                "source_id": "ops-runbook-v2",
                "source_type": "admin_verified",
                "context_env": "production",
                "valid_from": t4,
                "confidence": 0.92,
            },
            {
                "statement": "API rate limit is 100 requests per second.",
                "source_id": "gateway-docs",
                "source_type": "documentation",
                "context_env": "production",
                "valid_from": t4,
                "confidence": 0.80,
            },
            {
                "statement": "API rate limit is 250 requests per second.",
                "source_id": "backend-eng-note",
                "source_type": "user_note",
                "context_env": "production",
                "valid_from": t5,
                "confidence": 0.78,
            },
        ]

        results = []
        for item in steps:
            results.append(self.ingest(db, **item))
        return results
