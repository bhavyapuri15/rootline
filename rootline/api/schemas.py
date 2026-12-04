"""Response models of the /api/v1 endpoints the web client uses.

They document the JSON the store and service already return, so the OpenAPI schema (and the
TypeScript client generated from it, web/src/api/schema.d.ts) is typed end to end. Extra keys are
ignored; every model that carries data shown to users flags it as synthetic or public research data.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from rootline.agent.schema import IncidentReport
from rootline.retrieval.models import Citation


class _Out(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Me(_Out):
    username: str
    role: Literal["engineer", "reviewer"]


class TokenResponse(_Out):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    username: str
    role: Literal["engineer", "reviewer"]


class Usage(_Out):
    llm_calls: int = 0
    cached_calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class TraceEventOut(_Out):
    seq: int
    ts: str
    kind: str
    name: str
    latency_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class DiagnoseResult(_Out):
    run_id: str
    outcome: Literal["NEEDS_INFO", "REPORT"]
    follow_up_questions: list[str] = Field(default_factory=list)
    follow_up_fields: list[Literal["machine_id", "error_code", "symptoms"]] = Field(default_factory=list)
    report: IncidentReport | None = None
    retries: int
    latency_ms: float
    awaiting_approval: bool = False
    usage: Usage = Field(default_factory=Usage)
    synthetic_data: bool = True


class ReviewResult(_Out):
    report: IncidentReport
    incident: IncidentOut | None = None      # the trusted incident created by approve / edit
    added_to_knowledge_base: list[str] = Field(default_factory=list)   # KB chunk ids added


class RunSummary(_Out):
    run_id: str
    outcome: str
    status: str | None = None
    report_id: str | None = None
    retries: int = 0
    latency_ms: float = 0.0
    llm_calls: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    awaiting_approval: bool = False
    created_by: str | None = None
    created_at: str | None = None


class RunDetail(RunSummary):
    components: dict[str, Any] = Field(default_factory=dict)
    incident_input: dict[str, Any] = Field(default_factory=dict)
    follow_up_questions: list[str] = Field(default_factory=list)
    trace: list[TraceEventOut] = Field(default_factory=list)
    uploads: list[DocumentOut] = Field(default_factory=list)


class IncidentOut(_Out):
    incident_id: str
    machine_id: str | None = None
    error_code: str | None = None
    category: str | None = None
    date: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    log_excerpt: str | None = None
    root_cause_id: str | None = None
    root_cause: str | None = None
    resolution: str | None = None
    downtime_min: float | None = None
    trusted: bool
    provenance: str | None = None
    source_report_id: str | None = None
    synthetic: bool = True
    created_at: str | None = None


class DocumentOut(_Out):
    id: int
    name: str
    doc_id: str | None = None
    doc_type: str | None = None
    title: str | None = None
    revision: str | None = None
    published: str | None = None
    media_type: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    in_knowledge_base: bool = False
    run_id: str | None = None
    provenance: str | None = None
    synthetic: bool = True
    created_at: str | None = None


class SearchHit(_Out):
    chunk_id: str
    rank: int
    score: float
    retriever: str
    doc_type: str
    citation: Citation
    label: str
    text: str


class ChunkOut(_Out):
    chunk_id: str
    doc_type: str
    citation: Citation
    label: str
    text: str
    provenance: str | None = None
    synthetic: bool = True


class AuditEntry(_Out):
    id: int
    ts: str | None = None
    actor: str
    action: str
    entity_type: str
    entity_id: str
    provenance: str | None = None
    details: dict[str, Any] | None = None


class FeedbackOut(_Out):
    id: int
    report_id: str
    action: str
    reviewer: str
    comment: str | None = None
    suggested_cause_id: str | None = None
    confirmed_cause_id: str | None = None
    agreed_with_agent: bool | None = None


class EvalRunSummary(_Out):
    name: str
    suite: str
    split: Literal["dev", "test"]
    created_at: str | None = None
    dataset: str | None = None
    git_commit: str | None = None


class EvalRun(EvalRunSummary):
    systems: dict[str, Any] | None = None    # system name -> description from config.json
    metrics: dict[str, Any]                                  # metrics.json as logged (C3)


ReviewResult.model_rebuild()
RunDetail.model_rebuild()
