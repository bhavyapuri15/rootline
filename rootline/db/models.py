"""Postgres schema (SQLAlchemy 2.0; migrations in alembic/): incidents, documents, reports, feedback,
audit_log, agent_runs, users, and the knowledge-base index (kb_corpora, kb_chunks with a generated
full-text column, kb_terms / kb_term_idf for BM25, kb_embeddings with pgvector). LangGraph keeps its
checkpoints in its own tables in the same database.

Trust model: `incidents.trusted` is True only for the curated seed incidents and for incidents
created from a report a human approved or edited. Everything else (agent output, uploads) is
stored with its provenance but never becomes retrievable evidence.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from rootline.config import EMBEDDING_DIM

JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSONType, list[Any]: JSONType}


class IncidentRow(Base):
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(64), index=True)
    error_code: Mapped[str] = mapped_column(String(32), index=True)
    category: Mapped[str | None] = mapped_column(String(16), nullable=True)
    date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    symptoms: Mapped[list[Any]] = mapped_column(JSONType, default=list)
    log_excerpt: Mapped[str] = mapped_column(Text, default="")
    root_cause_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    root_cause: Mapped[str] = mapped_column(Text, default="")
    resolution: Mapped[str] = mapped_column(Text, default="")
    downtime_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    trusted: Mapped[bool] = mapped_column(Boolean, default=False)
    provenance: Mapped[str] = mapped_column(String(200))
    source_report_id: Mapped[str | None] = mapped_column(ForeignKey("reports.report_id"), nullable=True)
    synthetic: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200))
    doc_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    doc_type: Mapped[str] = mapped_column(String(32))          # manual | bulletin | upload
    title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    revision: Mapped[str | None] = mapped_column(String(32), nullable=True)
    published: Mapped[str | None] = mapped_column(String(32), nullable=True)
    media_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str] = mapped_column(String(64))
    chunk_ids: Mapped[list[Any]] = mapped_column(JSONType, default=list)
    in_knowledge_base: Mapped[bool] = mapped_column(Boolean, default=False)
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    provenance: Mapped[str] = mapped_column(String(200))
    synthetic: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ReportRow(Base):
    __tablename__ = "reports"

    report_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_id: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    machine_id: Mapped[str] = mapped_column(String(64), index=True)
    error_code: Mapped[str] = mapped_column(String(32), index=True)
    report: Mapped[dict[str, Any]] = mapped_column(JSONType)       # the IncidentReport as JSON
    provenance: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class FeedbackRow(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[str] = mapped_column(ForeignKey("reports.report_id"), index=True)
    action: Mapped[str] = mapped_column(String(16))             # approve | edit | reject
    reviewer: Mapped[str] = mapped_column(String(100))
    comment: Mapped[str] = mapped_column(Text, default="")
    suggested_cause_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confirmed_cause_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    agreed_with_agent: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditRow(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(100))             # system | agent | human:<name> | upload
    action: Mapped[str] = mapped_column(String(64))
    entity_type: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[str] = mapped_column(String(64), index=True)
    provenance: Mapped[str] = mapped_column(String(200))
    details: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)


class AgentRunRow(Base):
    __tablename__ = "agent_runs"

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    outcome: Mapped[str] = mapped_column(String(16))            # NEEDS_INFO | REPORT
    status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    report_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    retries: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    components: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    incident_input: Mapped[dict[str, Any]] = mapped_column(JSONType)
    follow_up_questions: Mapped[list[Any]] = mapped_column(JSONType, default=list)
    trace: Mapped[list[Any]] = mapped_column(JSONType, default=list)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    awaiting_approval: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_by: Mapped[str | None] = mapped_column(String(100), nullable=True)


class UserRow(Base):
    __tablename__ = "users"

    username: Mapped[str] = mapped_column(String(100), primary_key=True)
    role: Mapped[str] = mapped_column(String(16))               # engineer | reviewer
    password_hash: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ---- knowledge-base index -------------------------------------------------------------------------

class CorpusRow(Base):
    """One searchable corpus (the synthetic KB, D1 train records, D4 train facts, ...)."""

    __tablename__ = "kb_corpora"

    corpus: Mapped[str] = mapped_column(String(64), primary_key=True)
    description: Mapped[str] = mapped_column(Text, default="")
    n_docs: Mapped[int] = mapped_column(Integer, default=0)
    avgdl: Mapped[float] = mapped_column(Float, default=0.0)       # mean BM25 document length (tokens)
    provenance: Mapped[str] = mapped_column(String(200))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class ChunkRow(Base):
    __tablename__ = "kb_chunks"
    __table_args__ = (UniqueConstraint("corpus", "chunk_id"), Index("ix_kb_chunks_corpus_type", "corpus", "doc_type"),
                      Index("ix_kb_chunks_tsv", "tsv", postgresql_using="gin"))

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    corpus: Mapped[str] = mapped_column(ForeignKey("kb_corpora.corpus", ondelete="CASCADE"))
    chunk_id: Mapped[str] = mapped_column(String(128))
    doc_type: Mapped[str] = mapped_column(String(32))
    chunk: Mapped[dict[str, Any]] = mapped_column(JSONType)       # the full Chunk (citation fields, metadata)
    text: Mapped[str] = mapped_column(Text)
    n_tokens: Mapped[int] = mapped_column(Integer, default=0)
    tsv: Mapped[Any] = mapped_column(TSVECTOR, Computed("to_tsvector('english', text)", persisted=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TermRow(Base):
    """BM25 inverted index: term frequency of each tokenised term in a chunk."""

    __tablename__ = "kb_terms"
    __table_args__ = (Index("ix_kb_terms_corpus_term", "corpus", "term"),)

    chunk_pk: Mapped[int] = mapped_column(ForeignKey("kb_chunks.id", ondelete="CASCADE"), primary_key=True)
    term: Mapped[str] = mapped_column(String(200), primary_key=True)
    corpus: Mapped[str] = mapped_column(String(64))
    tf: Mapped[int] = mapped_column(Integer)


class TermIdfRow(Base):
    __tablename__ = "kb_term_idf"

    corpus: Mapped[str] = mapped_column(ForeignKey("kb_corpora.corpus", ondelete="CASCADE"), primary_key=True)
    term: Mapped[str] = mapped_column(String(200), primary_key=True)
    idf: Mapped[float] = mapped_column(Float)


class EmbeddingRow(Base):
    """One vector per chunk and embedder; HNSW indexes are partial per (corpus, embedder)."""

    __tablename__ = "kb_embeddings"

    chunk_pk: Mapped[int] = mapped_column(ForeignKey("kb_chunks.id", ondelete="CASCADE"), primary_key=True)
    embedder: Mapped[str] = mapped_column(String(64), primary_key=True)
    corpus: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM))
