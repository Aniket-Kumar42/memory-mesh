"""SQLAlchemy models for memories, provenance, graph edges, and resolution audit logs."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class MemoryNode(Base):
    __tablename__ = "memory_nodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    subject: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    predicate: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    object_value: Mapped[str] = mapped_column(String(512), nullable=False)
    polarity: Mapped[str] = mapped_column(String(16), nullable=False, default="affirmative")

    # Context dimensions
    context_env: Mapped[str] = mapped_column(String(64), nullable=False, default="global", index=True)
    context_domain: Mapped[str] = mapped_column(String(64), nullable=False, default="general", index=True)
    context_scope: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    tags: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    # Temporal validity window (UTC naive datetimes stored consistently)
    valid_from: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, index=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)
    temporal_status: Mapped[str] = mapped_column(String(32), nullable=False, default="current", index=True)

    # Conflict & lifecycle state
    # active | superseded | modified | disputed | rejected | needs_review
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active", index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.80)
    stale_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    provenance_records: Mapped[list["ProvenanceRecord"]] = relationship(
        back_populates="memory",
        cascade="all, delete-orphan",
        order_by="ProvenanceRecord.ingested_at.desc()",
    )
    outgoing_edges: Mapped[list["MemoryEdge"]] = relationship(
        foreign_keys="MemoryEdge.source_memory_id",
        back_populates="source_memory",
        cascade="all, delete-orphan",
    )
    incoming_edges: Mapped[list["MemoryEdge"]] = relationship(
        foreign_keys="MemoryEdge.target_memory_id",
        back_populates="target_memory",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_memory_subject_predicate_env", "subject", "predicate", "context_env"),
    )


class ProvenanceRecord(Base):
    __tablename__ = "provenance_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memory_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("memory_nodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_id: Mapped[str] = mapped_column(String(128), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False, default="user_note")
    reliability_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.70)
    evidence_snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    memory: Mapped[MemoryNode] = relationship(back_populates="provenance_records")


class MemoryEdge(Base):
    __tablename__ = "memory_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_memory_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("memory_nodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_memory_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("memory_nodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # SUPERSEDES | MODIFIES | CONTRADICTS | COEXISTS_WITH | DEPENDS_ON | CORROBORATES
    relation_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    source_memory: Mapped[MemoryNode] = relationship(
        foreign_keys=[source_memory_id], back_populates="outgoing_edges"
    )
    target_memory: Mapped[MemoryNode] = relationship(
        foreign_keys=[target_memory_id], back_populates="incoming_edges"
    )


class ResolutionAuditLog(Base):
    __tablename__ = "resolution_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incoming_statement: Mapped[str] = mapped_column(Text, nullable=False)
    candidate_memory_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    resulting_memory_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # INSERT | REPLACE | MODIFY | COEXIST | REJECT | MANUAL_RESOLVE
    action: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    confidence_before: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_after: Mapped[float | None] = mapped_column(Float, nullable=True)
    affected_dependents: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)
