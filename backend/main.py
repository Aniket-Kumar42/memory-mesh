"""FastAPI service exposing the MemoryMesh engine."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.schemas import (
    AuditLogOut,
    GraphResponse,
    IngestRequest,
    IngestResponse,
    MemoryEdgeOut,
    MemoryNodeOut,
    QueryMatchOut,
    QueryRequest,
    QueryResponse,
    ResolveRequest,
)
from database.connection import check_db_health, db_session, get_db, init_db
from database.repository import MemoryRepository
from memory_engine.service import MemoryMeshService
from utils.config import SOURCE_RELIABILITY_DEFAULTS, get_settings
from utils.embeddings import EmbeddingIndex

logger = logging.getLogger(__name__)

embedding_index = EmbeddingIndex()
memory_service = MemoryMeshService(embedding_index)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        init_db()
        with db_session() as db:
            memory_service.sync_index(db)
        logger.info("MemoryMesh database initialized and vector index synced.")
    except Exception as exc:
        logger.warning("Startup DB initialization deferred (%s)", exc)
    yield


app = FastAPI(
    title="MemoryMesh API",
    description="Conflict-aware, temporally reasoned long-term AI memory service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_ready(db: Session) -> None:
    ok, msg = check_db_health()
    if not ok:
        raise HTTPException(
            status_code=503,
            detail=f"MySQL database unavailable: {msg}. Check MYSQL_* / DATABASE_URL in .env.",
        )


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    db_ok, db_msg = check_db_health()
    counts = {"memories": 0, "edges": 0}
    if db_ok:
        try:
            with db_session() as db:
                repo = MemoryRepository(db)
                counts["memories"] = len(repo.list_all_for_index())
                counts["edges"] = len(repo.list_edges())
        except Exception:
            pass
    return {
        "status": "ok" if db_ok else "degraded",
        "database": {"connected": db_ok, "detail": db_msg, "target": settings.mysql_database},
        "reasoning_mode": f"gemini:{settings.gemini_model}" if settings.has_gemini_key else "local_zero_key",
        "embedding_backend": embedding_index.active_backend,
        "source_presets": SOURCE_RELIABILITY_DEFAULTS,
        "counts": counts,
    }


@app.post("/memories/ingest", response_model=IngestResponse)
def ingest_memory(payload: IngestRequest, db: Session = Depends(get_db)):
    _ensure_ready(db)
    result = memory_service.ingest(
        db,
        statement=payload.statement,
        source_id=payload.source_id,
        source_type=payload.source_type,
        reliability_score=payload.reliability_score,
        confidence=payload.confidence,
        context_env=payload.context_env,
        context_domain=payload.context_domain,
        valid_from=payload.valid_from,
        depends_on_ids=payload.depends_on_ids,
    )
    return IngestResponse(**result)


@app.post("/memories/query", response_model=QueryResponse)
def query_memories(payload: QueryRequest, db: Session = Depends(get_db)):
    _ensure_ready(db)
    repo = MemoryRepository(db)
    if not embedding_index.id_map:
        memory_service.sync_index(db)

    matches = memory_service.retriever.query(
        repo,
        query_text=payload.query,
        context_env=payload.context_env,
        context_domain=payload.context_domain,
        as_of=payload.as_of,
        include_historical=payload.include_historical,
        include_rejected=payload.include_rejected,
        top_k=payload.top_k,
    )
    return QueryResponse(
        query=payload.query,
        as_of=payload.as_of,
        context_env=payload.context_env,
        results=[QueryMatchOut(**m) for m in matches],
    )


@app.get("/memories", response_model=list[MemoryNodeOut])
def list_memories(
    status: str | None = Query(default=None),
    context_env: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
):
    _ensure_ready(db)
    repo = MemoryRepository(db)
    statuses = [s.strip() for s in status.split(",") if s.strip()] if status else None
    return repo.list_memories(statuses=statuses, context_env=context_env, limit=limit)


@app.post("/memories/{memory_id}/resolve", response_model=MemoryNodeOut)
def resolve_memory(memory_id: int, payload: ResolveRequest, db: Session = Depends(get_db)):
    _ensure_ready(db)
    updated = memory_service.resolve_manual(
        db,
        memory_id=memory_id,
        new_status=payload.new_status,
        resolution_note=payload.resolution_note,
        supersede_memory_id=payload.supersede_memory_id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found")
    return updated


@app.get("/graph", response_model=GraphResponse)
def get_graph(db: Session = Depends(get_db)):
    _ensure_ready(db)
    repo = MemoryRepository(db)
    return GraphResponse(
        nodes=repo.list_all_for_index(),
        edges=repo.list_edges(),
    )


@app.get("/conflicts")
def get_conflicts(db: Session = Depends(get_db)):
    _ensure_ready(db)
    repo = MemoryRepository(db)
    data = repo.list_conflicts_and_stale()
    return {
        "flagged_nodes": [MemoryNodeOut.model_validate(n) for n in data["flagged_nodes"]],
        "contradiction_edges": [MemoryEdgeOut.model_validate(e) for e in data["contradiction_edges"]],
    }


@app.get("/audit", response_model=list[AuditLogOut])
def get_audit(limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)):
    _ensure_ready(db)
    repo = MemoryRepository(db)
    return repo.list_audit_logs(limit=limit)


@app.post("/demo/run")
def run_demo(reset_first: bool = True, db: Session = Depends(get_db)):
    _ensure_ready(db)
    results = memory_service.run_conflict_demo(db, reset_first=reset_first)
    return {
        "steps_executed": len(results),
        "results": [IngestResponse(**r) for r in results],
    }


@app.post("/demo/reset")
def reset_demo(db: Session = Depends(get_db)):
    _ensure_ready(db)
    repo = MemoryRepository(db)
    repo.clear_all()
    db.commit()
    embedding_index.rebuild([])
    return {"status": "reset"}
