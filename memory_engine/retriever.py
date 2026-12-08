"""Context-aware and temporally bounded memory retrieval."""

from __future__ import annotations

from datetime import datetime

from database.models import MemoryEdge, MemoryNode
from database.repository import MemoryRepository
from memory_engine.temporal import is_valid_at, normalize_dt, utc_now_naive
from utils.embeddings import EmbeddingIndex


class ContextAwareRetriever:
    """Ranks memories by semantic similarity, context alignment, temporal validity, and trust."""

    def __init__(self, embedding_index: EmbeddingIndex) -> None:
        self.embeddings = embedding_index

    def query(
        self,
        repo: MemoryRepository,
        *,
        query_text: str,
        context_env: str | None = None,
        context_domain: str | None = None,
        as_of: datetime | None = None,
        include_historical: bool = False,
        include_rejected: bool = False,
        top_k: int = 8,
    ) -> list[dict]:
        all_nodes = repo.list_all_for_index()
        edges = repo.list_edges()
        if not all_nodes:
            return []

        target_time = normalize_dt(as_of) or utc_now_naive()
        is_time_travel = as_of is not None
        semantic_scores = dict(self.embeddings.search(query_text, top_k=max(len(all_nodes), top_k)))

        # Index predecessor/conflict links for context enrichment
        edges_by_source: dict[int, list[MemoryEdge]] = {}
        edges_by_target: dict[int, list[MemoryEdge]] = {}
        for e in edges:
            edges_by_source.setdefault(e.source_memory_id, []).append(e)
            edges_by_target.setdefault(e.target_memory_id, []).append(e)

        scored_results: list[dict] = []
        query_lower = query_text.lower()

        for node in all_nodes:
            if node.status == "rejected" and not include_rejected:
                continue

            valid_at_target = is_valid_at(node.valid_from, node.valid_to, target_time)

            if is_time_travel:
                if not valid_at_target and not include_historical:
                    continue
            else:
                if node.status == "superseded" and not include_historical:
                    continue

            # Context filtering / scoring
            env_req = (context_env or "all").lower().strip()
            if env_req not in {"", "all"}:
                if node.context_env == env_req:
                    context_score = 1.0
                elif node.context_env == "global":
                    context_score = 0.70
                else:
                    # Different explicit environment (e.g. querying prod shouldn't return staging)
                    continue
            else:
                context_score = 0.85

            if context_domain and context_domain != "all":
                if node.context_domain == context_domain.lower():
                    context_score = min(1.0, context_score + 0.1)

            sem = semantic_scores.get(node.id, 0.0)
            if node.subject in query_lower:
                sem = min(1.0, sem + 0.25)

            max_rel = max((p.reliability_score for p in node.provenance_records), default=node.confidence)
            trust_score = 0.6 * max_rel + 0.4 * node.confidence
            temporal_bonus = 1.0 if valid_at_target else 0.35

            final_score = round(
                0.45 * sem + 0.25 * context_score + 0.20 * trust_score + 0.10 * temporal_bonus,
                4,
            )

            if final_score < 0.12 and node.subject not in query_lower:
                continue

            scored_results.append(
                {
                    "memory": node,
                    "score": final_score,
                    "semantic_similarity": round(sem, 4),
                    "context_score": round(context_score, 4),
                    "valid_at_query_time": valid_at_target,
                    "edges": {
                        "outgoing": [
                            {
                                "target_id": e.target_memory_id,
                                "relation_type": e.relation_type,
                                "reason": e.reason,
                            }
                            for e in edges_by_source.get(node.id, [])
                        ],
                        "incoming": [
                            {
                                "source_id": e.source_memory_id,
                                "relation_type": e.relation_type,
                                "reason": e.reason,
                            }
                            for e in edges_by_target.get(node.id, [])
                        ],
                    },
                }
            )

        scored_results.sort(key=lambda r: (r["valid_at_query_time"], r["score"]), reverse=True)
        return scored_results[:top_k]
