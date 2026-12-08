"""Database repository helpers for MemoryMesh."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from database.models import MemoryEdge, MemoryNode, ProvenanceRecord, ResolutionAuditLog


class MemoryRepository:
    """Data access methods over SQLAlchemy sessions."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def list_memories(
        self,
        statuses: Iterable[str] | None = None,
        context_env: str | None = None,
        limit: int = 250,
    ) -> list[MemoryNode]:
        stmt = (
            select(MemoryNode)
            .options(selectinload(MemoryNode.provenance_records))
            .order_by(MemoryNode.id.desc())
            .limit(limit)
        )
        if statuses:
            stmt = stmt.where(MemoryNode.status.in_(list(statuses)))
        if context_env and context_env != "all":
            stmt = stmt.where(MemoryNode.context_env == context_env)
        return list(self.db.scalars(stmt).all())

    def list_all_for_index(self) -> list[MemoryNode]:
        stmt = (
            select(MemoryNode)
            .options(selectinload(MemoryNode.provenance_records))
            .order_by(MemoryNode.id.asc())
        )
        return list(self.db.scalars(stmt).all())

    def get_memory(self, memory_id: int) -> MemoryNode | None:
        stmt = (
            select(MemoryNode)
            .options(
                selectinload(MemoryNode.provenance_records),
                selectinload(MemoryNode.outgoing_edges),
                selectinload(MemoryNode.incoming_edges),
            )
            .execution_options(populate_existing=True)
            .where(MemoryNode.id == memory_id)
        )
        return self.db.scalar(stmt)

    def find_by_subject(self, subject: str, exclude_rejected: bool = True) -> list[MemoryNode]:
        stmt = (
            select(MemoryNode)
            .options(selectinload(MemoryNode.provenance_records))
            .where(MemoryNode.subject == subject.lower())
        )
        if exclude_rejected:
            stmt = stmt.where(MemoryNode.status != "rejected")
        return list(self.db.scalars(stmt).all())

    def create_memory(
        self,
        *,
        statement: str,
        subject: str,
        predicate: str,
        object_value: str,
        polarity: str,
        context_env: str,
        context_domain: str,
        context_scope: str,
        tags: list[str],
        valid_from: datetime,
        valid_to: datetime | None,
        temporal_status: str,
        status: str,
        confidence: float,
        stale_reason: str | None = None,
    ) -> MemoryNode:
        node = MemoryNode(
            statement=statement,
            subject=subject.lower().strip(),
            predicate=predicate.lower().strip(),
            object_value=object_value.strip(),
            polarity=polarity,
            context_env=context_env.lower().strip(),
            context_domain=context_domain.lower().strip(),
            context_scope=context_scope.strip(),
            tags=tags,
            valid_from=valid_from,
            valid_to=valid_to,
            temporal_status=temporal_status,
            status=status,
            confidence=confidence,
            stale_reason=stale_reason,
        )
        self.db.add(node)
        self.db.flush()
        return node

    def add_provenance(
        self,
        *,
        memory_id: int,
        source_id: str,
        source_type: str,
        reliability_score: float,
        evidence_snippet: str | None = None,
    ) -> ProvenanceRecord:
        record = ProvenanceRecord(
            memory_id=memory_id,
            source_id=source_id,
            source_type=source_type,
            reliability_score=reliability_score,
            evidence_snippet=evidence_snippet,
        )
        self.db.add(record)
        self.db.flush()
        return record

    def add_edge(
        self,
        *,
        source_memory_id: int,
        target_memory_id: int,
        relation_type: str,
        weight: float = 1.0,
        reason: str | None = None,
    ) -> MemoryEdge:
        existing = self.db.scalar(
            select(MemoryEdge).where(
                MemoryEdge.source_memory_id == source_memory_id,
                MemoryEdge.target_memory_id == target_memory_id,
                MemoryEdge.relation_type == relation_type,
            )
        )
        if existing:
            return existing
        edge = MemoryEdge(
            source_memory_id=source_memory_id,
            target_memory_id=target_memory_id,
            relation_type=relation_type,
            weight=weight,
            reason=reason,
        )
        self.db.add(edge)
        self.db.flush()
        return edge

    def list_edges(self) -> list[MemoryEdge]:
        return list(self.db.scalars(select(MemoryEdge).order_by(MemoryEdge.id.asc())).all())

    def add_audit_log(
        self,
        *,
        incoming_statement: str,
        candidate_memory_id: int | None,
        resulting_memory_id: int | None,
        action: str,
        reason: str,
        confidence_before: float | None = None,
        confidence_after: float | None = None,
        affected_dependents: list[dict] | None = None,
    ) -> ResolutionAuditLog:
        entry = ResolutionAuditLog(
            incoming_statement=incoming_statement,
            candidate_memory_id=candidate_memory_id,
            resulting_memory_id=resulting_memory_id,
            action=action,
            reason=reason,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            affected_dependents=affected_dependents or [],
        )
        self.db.add(entry)
        self.db.flush()
        return entry

    def list_audit_logs(self, limit: int = 100) -> list[ResolutionAuditLog]:
        stmt = select(ResolutionAuditLog).order_by(ResolutionAuditLog.id.desc()).limit(limit)
        return list(self.db.scalars(stmt).all())

    def list_conflicts_and_stale(self) -> dict[str, list]:
        disputed_nodes = list(
            self.db.scalars(
                select(MemoryNode)
                .options(selectinload(MemoryNode.provenance_records))
                .where(MemoryNode.status.in_(["disputed", "needs_review", "rejected"]))
                .order_by(MemoryNode.id.desc())
            ).all()
        )
        contradiction_edges = list(
            self.db.scalars(
                select(MemoryEdge).where(MemoryEdge.relation_type == "CONTRADICTS")
            ).all()
        )
        return {
            "flagged_nodes": disputed_nodes,
            "contradiction_edges": contradiction_edges,
        }

    def clear_all(self) -> None:
        """Delete all memories, provenance, edges, and audit logs (for clean demo resets)."""
        self.db.execute(delete(ResolutionAuditLog))
        self.db.execute(delete(MemoryEdge))
        self.db.execute(delete(ProvenanceRecord))
        self.db.execute(delete(MemoryNode))
        self.db.flush()
