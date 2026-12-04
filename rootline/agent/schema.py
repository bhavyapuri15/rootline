"""Pydantic models for agent input and the IncidentReport produced for human review."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from rootline.retrieval.models import Citation

CAUSE_ID_PATTERN = r"^RC-[A-Z]+(?:-[A-Z0-9]+)+$"


class Status(str, Enum):
    SUGGESTED = "SUGGESTED"      # produced by the agent, awaiting human review
    CONFIRMED = "CONFIRMED"      # a human approved a root cause
    REJECTED = "REJECTED"        # a human rejected the report
    ABSTAINED = "ABSTAINED"      # the agent declined to suggest a cause


class EvidenceSufficiency(str, Enum):
    SUFFICIENT = "SUFFICIENT"
    PARTIAL = "PARTIAL"
    INSUFFICIENT = "INSUFFICIENT"


class Attachment(BaseModel):
    name: str = Field(max_length=200)
    content: str = Field(max_length=200_000)


class IncidentInput(BaseModel):
    """Raw incident as entered by a technician or uploaded. All text fields are untrusted."""

    machine_id: str | None = Field(default=None, max_length=64)
    error_code: str | None = Field(default=None, max_length=32)
    description: str = Field(default="", max_length=10_000)
    symptoms: list[str] = Field(default_factory=list, max_length=50)
    log_excerpt: str = Field(default="", max_length=200_000)
    attachments: list[Attachment] = Field(default_factory=list, max_length=10)

    @field_validator("machine_id", "error_code")
    @classmethod
    def _strip_upper(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().upper()
        return v or None

    @field_validator("symptoms")
    @classmethod
    def _clean_symptoms(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()]


class SuggestedCause(BaseModel):
    cause_id: str | None = Field(default=None, pattern=CAUSE_ID_PATTERN)
    description: str = Field(min_length=1, max_length=500)
    citations: list[Citation] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    supported: bool = True
    support_notes: str = ""


class TroubleshootingStep(BaseModel):
    step: str = Field(min_length=1, max_length=600)
    citations: list[Citation] = Field(default_factory=list)


class TemplateHit(BaseModel):
    template_id: int                  # -1 = lines that matched no learned template
    template: str                     # learned from train logs, never text of the analysed input
    count: int
    contribution: float               # log-odds contribution to the session's anomaly score


class SessionAnalysis(BaseModel):
    session_id: str                   # an HDFS block id, or "excerpt" when the lines carry none
    lines: int
    score: float
    anomalous: bool
    unmatched_lines: int
    top_templates: list[TemplateHit] = Field(default_factory=list)


class LogAnalysis(BaseModel):
    """Output of the analyze_logs tool (M3). Decision support: a score, not a verdict."""

    tool: Literal["analyze_logs"] = "analyze_logs"
    model: str
    threshold: float
    score: float                      # highest session score
    anomalous: bool
    lines_analysed: int
    unmatched_lines: int
    sessions: list[SessionAnalysis] = Field(default_factory=list)          # highest scores first, at most 10
    anomalous_templates: list[TemplateHit] = Field(default_factory=list)   # over the anomalous sessions
    note: str = ("Model trained on Loghub HDFS_v1 block sessions (research use); scores for other log "
                 "formats or partial sessions are not calibrated.")


class IncidentReport(BaseModel):
    incident_id: str
    run_id: str | None = None
    machine_id: str
    error_code: str
    description: str = ""
    symptoms: list[str] = Field(default_factory=list)
    suggested_causes: list[SuggestedCause] = Field(default_factory=list)
    troubleshooting_steps: list[TroubleshootingStep] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiency
    status: Status
    abstention_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    log_analysis: LogAnalysis | None = None
    entities: list[dict[str, str]] = Field(default_factory=list)    # extracted mentions {text, type}
    calibration: dict[str, Any] | None = None   # confidence signals and calibrated P(correct), if any
    # set only by a human reviewer, never by the agent
    confirmed_cause_id: str | None = Field(default=None, pattern=CAUSE_ID_PATTERN)
    confirmed_cause: str | None = None
    human_resolution: str | None = None
    reviewed_by: str | None = None
    synthetic_data: bool = True
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _status_rules(self) -> IncidentReport:
        if self.status == Status.SUGGESTED and not self.suggested_causes:
            raise ValueError("a SUGGESTED report needs at least one suggested cause")
        if self.status == Status.ABSTAINED and not self.abstention_reason:
            raise ValueError("an ABSTAINED report needs an abstention_reason")
        if self.status == Status.CONFIRMED and not (self.confirmed_cause or self.confirmed_cause_id):
            raise ValueError("a CONFIRMED report needs a confirmed cause")
        if self.status in (Status.SUGGESTED, Status.ABSTAINED) and (self.confirmed_cause or self.confirmed_cause_id):
            raise ValueError("only a human review can set a confirmed cause")
        return self


# --- structured output expected from a diagnosis generator ----------------------------------

class DraftCause(BaseModel):
    cause_id: str | None = None
    description: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)  # small models often omit it


class DraftStep(BaseModel):
    step: str
    citations: list[str] = Field(default_factory=list)


class DiagnosisDraft(BaseModel):
    causes: list[DraftCause] = Field(default_factory=list, max_length=5)
    troubleshooting_steps: list[DraftStep] = Field(default_factory=list, max_length=10)
    evidence_sufficiency: EvidenceSufficiency = EvidenceSufficiency.INSUFFICIENT
    rationale: str = ""
    error: str | None = None  # set when the generator output could not be parsed
    repaired_citations: int = 0          # citations unwrapped by normalise_citations (format repair)
    raw_response: str | None = None      # the model's text, kept for evaluation outputs
