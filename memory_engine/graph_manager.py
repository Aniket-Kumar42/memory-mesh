"""NetworkX memory graph & dependency cascade propagation."""

from __future__ import annotations

import networkx as nx

from database.models import MemoryEdge, MemoryNode
from database.repository import MemoryRepository


class MemoryGraphManager:
    """Maintains directed relationship graph and propagates dependency staleness."""

    @staticmethod
    def build_graph(nodes: list[MemoryNode], edges: list[MemoryEdge]) -> nx.DiGraph:
        graph = nx.DiGraph()
        for n in nodes:
            graph.add_node(
                n.id,
                statement=n.statement,
                subject=n.subject,
                predicate=n.predicate,
                object_value=n.object_value,
                status=n.status,
                temporal_status=n.temporal_status,
                context_env=n.context_env,
                confidence=n.confidence,
            )
        for e in edges:
            graph.add_edge(
                e.source_memory_id,
                e.target_memory_id,
                relation_type=e.relation_type,
                weight=e.weight,
                reason=e.reason,
            )
        return graph

    @staticmethod
    def find_dependent_memories(
        repo: MemoryRepository,
        changed_memory_id: int,
    ) -> list[MemoryNode]:
        """
        Find all memories that transitively depend on `changed_memory_id`
        via `DEPENDS_ON` edges (A --DEPENDS_ON--> B means changing B affects A).
        """
        nodes = repo.list_all_for_index()
        edges = repo.list_edges()
        graph = MemoryGraphManager.build_graph(nodes, edges)

        if changed_memory_id not in graph:
            return []

        dep_graph = nx.DiGraph()
        for u, v, data in graph.edges(data=True):
            if data.get("relation_type") == "DEPENDS_ON":
                # Reverse edge: target -> dependent so descendants are affected dependents
                dep_graph.add_edge(v, u)

        if changed_memory_id not in dep_graph:
            return []

        affected_ids = nx.descendants(dep_graph, changed_memory_id)
        node_lookup = {n.id: n for n in nodes}
        return [
            node_lookup[mid]
            for mid in sorted(affected_ids)
            if mid in node_lookup and node_lookup[mid].status not in {"superseded", "rejected"}
        ]

    @staticmethod
    def propagate_dependency_staleness(
        repo: MemoryRepository,
        changed_memory: MemoryNode,
        action: str,
    ) -> list[dict]:
        """Flag active dependent memories as `needs_review` when an upstream fact changes."""
        if action not in {"REPLACE", "MODIFY"}:
            return []

        dependents = MemoryGraphManager.find_dependent_memories(repo, changed_memory.id)
        affected: list[dict] = []
        for dep in dependents:
            dep.status = "needs_review"
            dep.stale_reason = (
                f"Upstream dependency #{changed_memory.id} ('{changed_memory.statement}') "
                f"was {action.lower()}d."
            )
            affected.append(
                {
                    "memory_id": dep.id,
                    "statement": dep.statement,
                    "stale_reason": dep.stale_reason,
                }
            )
        return affected
