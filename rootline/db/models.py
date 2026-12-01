"""SQLite schema (SQLAlchemy 2.0): incidents, documents, reports, feedback, audit_log, agent_runs.

Trust model: `incidents.trusted` is True only for the curated seed incidents and for incidents
created from a report a human approved or edited. Everything else (agent output, uploads) is
stored with its provenance but never becomes retrievable evidence.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class IncidentRow(Base):
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(64), index=True)
    error_code: Mapped[str] = mapped_column(String(32), index=True)
    category: Mapped[str | None] = mapped_column(String(16), nullable=True)
    date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    symptoms: Mapped[list[Any]] = mapped_column(JSON, default=list)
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
    chunk_ids: Mapped[list[Any]] = mapped_column(JSON, default=list)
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
    report: Mapped[dict[str, Any]] = mapped_column(JSON)       # the IncidentReport as JSON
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
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class AgentRunRow(Base):
    __tablename__ = "agent_runs"

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    outcome: Mapped[str] = mapped_column(String(16))            # NEEDS_INFO | REPORT
    status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    report_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    retries: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    components: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    incident_input: Mapped[dict[str, Any]] = mapped_column(JSON)
    follow_up_questions: Mapped[list[Any]] = mapped_column(JSON, default=list)
    trace: Mapped[list[Any]] = mapped_column(JSON, default=list)
