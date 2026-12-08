"""Verification tests for MemoryMesh engine, contradiction rules, temporal queries, and graph UI."""

from __future__ import annotations

import unittest
from datetime import timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.main as backend_main
from database.models import Base
from database.repository import MemoryRepository
from fastapi.testclient import TestClient
from frontend.graph_view import render_memory_graph_html
from memory_engine.service import MemoryMeshService
from memory_engine.temporal import utc_now_naive
from utils.embeddings import EmbeddingIndex


class MemoryMeshEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        # Use isolated in-memory engine in tests to avoid mutating user's MySQL data
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(bind=self.engine)
        SessionLocal = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)
        self.db = SessionLocal()
        self.embeddings = EmbeddingIndex(backend="local")
        self.service = MemoryMeshService(self.embeddings)

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def test_demo_conflict_suite_and_time_travel(self) -> None:
        results = self.service.run_conflict_demo(self.db, reset_first=False)
        self.assertEqual(len(results), 9)

        # Step 1: Server A uses Python 3.10 -> INSERT
        self.assertEqual(results[0]["action"], "INSERT")
        # Step 2: Billing Service depends on Python 3.10 on Server A -> INSERT
        self.assertEqual(results[1]["action"], "INSERT")
        # Step 3: Staging Python 3.11 -> COEXIST (different environment)
        self.assertEqual(results[2]["action"], "COEXIST")
        self.assertEqual(results[2]["edge_type"], "COEXISTS_WITH")
        # Step 4: Server A migrated to Python 3.12 -> REPLACE + flags Billing Service
        self.assertEqual(results[3]["action"], "REPLACE")
        self.assertEqual(results[3]["edge_type"], "SUPERSEDES")
        self.assertTrue(len(results[3]["affected_dependents"]) >= 1)
        # Step 5: Unverified rumor claiming Python 3.10 -> REJECT
        self.assertEqual(results[4]["action"], "REJECT")
        # Step 7: Backup schedule refinement -> MODIFY
        self.assertEqual(results[6]["action"], "MODIFY")
        self.assertEqual(results[6]["edge_type"], "MODIFIES")
        # Step 8 & 9: Peer-trust conflict on API rate limit -> COEXIST (disputed)
        self.assertEqual(results[8]["action"], "COEXIST")
        self.assertEqual(results[8]["edge_type"], "CONTRADICTS")
        self.assertEqual(results[8]["memory"].status, "disputed")

        repo = MemoryRepository(self.db)

        # Current production query should return Python 3.12, not 3.10
        current_hits = self.service.retriever.query(
            repo,
            query_text="What Python version does Server A use?",
            context_env="production",
        )
        statements = [m["memory"].statement for m in current_hits]
        self.assertIn("Server A migrated to Python 3.12.", statements)
        self.assertNotIn("Server A uses Python 3.10.", statements)

        # Time-travel query 20 days ago should return Python 3.10 as valid
        past_time = utc_now_naive() - timedelta(days=20)
        past_hits = self.service.retriever.query(
            repo,
            query_text="What Python version does Server A use?",
            context_env="production",
            as_of=past_time,
        )
        past_statements = [m["memory"].statement for m in past_hits]
        self.assertIn("Server A uses Python 3.10.", past_statements)
        self.assertNotIn("Server A migrated to Python 3.12.", past_statements)

        # Graph HTML generation works cleanly
        nodes_payload = [
            {
                "id": n.id,
                "statement": n.statement,
                "status": n.status,
                "temporal_status": n.temporal_status,
                "context_env": n.context_env,
                "context_domain": n.context_domain,
                "confidence": n.confidence,
                "valid_from": n.valid_from.isoformat(),
                "valid_to": n.valid_to.isoformat() if n.valid_to else None,
                "stale_reason": n.stale_reason,
                "provenance_records": [
                    {
                        "source_id": p.source_id,
                        "source_type": p.source_type,
                        "reliability_score": p.reliability_score,
                    }
                    for p in n.provenance_records
                ],
            }
            for n in repo.list_all_for_index()
        ]
        edges_payload = [
            {
                "source_memory_id": e.source_memory_id,
                "target_memory_id": e.target_memory_id,
                "relation_type": e.relation_type,
                "reason": e.reason,
            }
            for e in repo.list_edges()
        ]
        html = render_memory_graph_html(nodes_payload, edges_payload)
        self.assertIn("vis-network", html)

    def test_corroboration_avoids_duplicate_bloat(self) -> None:
        r1 = self.service.ingest(
            self.db,
            statement="Server A uses Python 3.12.",
            source_id="src-1",
            source_type="deployment_log",
            confidence=0.80,
        )
        r2 = self.service.ingest(
            self.db,
            statement="Server A uses Python 3.12.",
            source_id="src-2",
            source_type="system_telemetry",
            confidence=0.85,
        )
        self.assertEqual(r1["action"], "INSERT")
        self.assertEqual(r2["action"], "COEXIST")
        self.assertEqual(r2["edge_type"], "CORROBORATES")
        self.assertEqual(r2["memory"].id, r1["memory"].id)
        self.assertGreater(r2["memory"].confidence, 0.85)
        self.assertEqual(len(r2["memory"].provenance_records), 2)


class FastAPIEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)

        def override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        self.orig_ensure_ready = backend_main._ensure_ready
        backend_main._ensure_ready = lambda _db: None
        backend_main.app.dependency_overrides[backend_main.get_db] = override_get_db
        backend_main.embedding_index.rebuild([])
        self.client = TestClient(backend_main.app)

    def tearDown(self) -> None:
        backend_main.app.dependency_overrides.clear()
        backend_main._ensure_ready = self.orig_ensure_ready
        self.engine.dispose()

    def test_api_demo_query_graph_conflicts_and_resolve(self) -> None:
        demo_resp = self.client.post("/demo/run?reset_first=false")
        self.assertEqual(demo_resp.status_code, 200)
        self.assertEqual(demo_resp.json()["steps_executed"], 9)

        query_resp = self.client.post(
            "/memories/query",
            json={"query": "What Python version does Server A use?", "context_env": "production"},
        )
        self.assertEqual(query_resp.status_code, 200)
        stmts = [r["memory"]["statement"] for r in query_resp.json()["results"]]
        self.assertIn("Server A migrated to Python 3.12.", stmts)

        graph_resp = self.client.get("/graph")
        self.assertEqual(graph_resp.status_code, 200)
        self.assertEqual(len(graph_resp.json()["nodes"]), 9)
        self.assertGreaterEqual(len(graph_resp.json()["edges"]), 5)

        conflicts_resp = self.client.get("/conflicts")
        self.assertEqual(conflicts_resp.status_code, 200)
        flagged = conflicts_resp.json()["flagged_nodes"]
        self.assertTrue(any(n["status"] == "needs_review" for n in flagged))
        self.assertTrue(any(n["status"] == "disputed" for n in flagged))

        disputed_node = next(n for n in flagged if n["status"] == "disputed")
        res_resp = self.client.post(
            f"/memories/{disputed_node['id']}/resolve",
            json={"new_status": "active", "resolution_note": "Confirmed by gateway owner"},
        )
        self.assertEqual(res_resp.status_code, 200)
        self.assertEqual(res_resp.json()["status"], "active")

        audit_resp = self.client.get("/audit")
        self.assertEqual(audit_resp.status_code, 200)
        self.assertGreaterEqual(len(audit_resp.json()), 10)


if __name__ == "__main__":
    unittest.main()
