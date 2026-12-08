"""Pydantic schemas for the MemoryMesh REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ProvenanceOut(BaseModel):
    id: int
    source_id: str
    source_type: str
    reliability_score: float
    evidence_snippet: str | None = None
    ingested_at: datetime

    model_config = {"from_attributes": True}


class MemoryNodeOut(BaseModel):
    id: int
    statement: str
    subject: str
    predicate: str
    object_value: str
    polarity: str
    context_env: str
    context_domain: str
    context_scope: str
    tags: list[str]
    valid_from: datetime
    valid_to: datetime | None = None
    recorded_at: datetime
    temporal_status: str
    status: str
    confidence: float
    stale_reason: str | None = None
    provenance_records: list[ProvenanceOut] = Field(default_factory=list)

    model_config = {"from_attributes": True}


class MemoryEdgeOut(BaseModel):
    id: int
    source_memory_id: int
    target_memory_id: int
    relation_type: str
    weight: float
    reason: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class AuditLogOut(BaseModel):
    id: int
    incoming_statement: str
    candidate_memory_id: int | None = None
    resulting_memory_id: int | None = None
    action: str
    reason: str
    confidence_before: float | None = None
    confidence_after: float | None = None
    affected_dependents: list[dict] = Field(default_factory=list)
    created_at: datetime

    model_config = {"from_attributes": True}


class IngestRequest(BaseModel):
    statement: str = Field(..., min_length=3, max_length=2000)
    source_id: str = Field(default="manual_input", max_length=128)
    source_type: str = Field(default="user_note", max_length=64)
    reliability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    context_env: str | None = Field(default=None, max_length=64)
    context_domain: str | None = Field(default=None, max_length=64)
    valid_from: datetime | None = None
    depends_on_ids: list[int] = Field(default_factory=list)


class IngestResponse(BaseModel):
    action: str
    edge_type: str | None = None
    reason: str
    evaluation_mode: str
    extraction_mode: str
    memory: MemoryNodeOut
    target_memory_id: int | None = None
    affected_dependents: list[dict] = Field(default_factory=list)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    context_env: str | None = Field(default=None, max_length=64)
    context_domain: str | None = Field(default=None, max_length=64)
    as_of: datetime | None = None
    include_historical: bool = False
    include_rejected: bool = False
    top_k: int = Field(default=8, ge=1, le=50)


class QueryMatchOut(BaseModel):
    memory: MemoryNodeOut
    score: float
    semantic_similarity: float
    context_score: float
    valid_at_query_time: bool
    edges: dict


class QueryResponse(BaseModel):
    query: str
    as_of: datetime | None = None
    context_env: str | None = None
    results: list[QueryMatchOut]


class ResolveRequest(BaseModel):
    new_status: Literal["active", "superseded", "rejected"]
    resolution_note: str = Field(..., min_length=2, max_length=500)
    supersede_memory_id: int | None = None


class GraphResponse(BaseModel):
    nodes: list[MemoryNodeOut]
    edges: list[MemoryEdgeOut]
