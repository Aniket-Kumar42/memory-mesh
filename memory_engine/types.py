"""Internal data types used across the MemoryMesh engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ExtractedClaim:
    statement: str
    subject: str
    predicate: str
    object_value: str
    polarity: str = "affirmative"  # affirmative | negative
    is_migration: bool = False
    is_refinement_hint: bool = False
    context_env: str = "global"
    context_domain: str = "general"
    context_scope: str = "default"
    tags: list[str] = field(default_factory=list)
    depends_on_terms: list[str] = field(default_factory=list)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    extraction_mode: str = "local"


@dataclass
class ResolutionDecision:
    action: str  # INSERT | REPLACE | MODIFY | COEXIST | REJECT
    reason: str
    target_memory_id: int | None = None
    edge_type: str | None = None  # SUPERSEDES | MODIFIES | CONTRADICTS | COEXISTS_WITH | CORROBORATES
    confidence_after: float = 0.80
    mark_existing_status: str | None = None
    mark_new_status: str = "active"
    evaluation_mode: str = "local"
