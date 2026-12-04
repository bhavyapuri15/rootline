"""Persistence and the human review gate.

Every write records its provenance and an audit_log entry in the same transaction. Only
`review(...)` with action approve/edit creates a trusted incident, and only from a report that is
still awaiting review (SUGGESTED or ABSTAINED).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Text, cast, create_engine, func, or_, select, update
from sqlalchemy.engine import CursorResult, Engine
from sqlalchemy.orm import Session, sessionmaker

from rootline.agent.safety import quarantine
from rootline.agent.schema import IncidentInput, IncidentReport, Status
from rootline.db.migrate import upgrade
from rootline.db.models import AgentRunRow, AuditRow, DocumentRow, FeedbackRow, IncidentRow, ReportRow, utcnow
from rootline.retrieval.guard import EvalLeakageError, incident_leakage_problems, leakage_problems
from rootline.retrieval.ingest import incident_chunk, parse_front_matter
from rootline.retrieval.models import Chunk

PENDING = (Status.SUGGESTED.value, Status.ABSTAINED.value)
APPROVED_PREFIX = "INC-H"          # incidents created from human-approved reports
SEED_PROVENANCE = "seed:synthetic"
ReviewAction = Literal["approve", "edit", "reject"]


class NotFoundError(LookupError):
    pass


class ReviewConflictError(RuntimeError):
    """The report is not awaiting review (already confirmed or rejected) or the write was refused."""


def _engine(url: str) -> Engine:
    if not url.startswith("postgresql"):
        raise ValueError("the store needs Postgres 16 with pgvector (ROOTLINE_DB_URL=postgresql+psycopg://...)")
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)


def incident_to_dict(row: IncidentRow) -> dict[str, Any]:
    return {
        "incident_id": row.incident_id, "machine_id": row.machine_id, "error_code": row.error_code,
        "category": row.category, "date": row.date, "symptoms": list(row.symptoms or []),
        "log_excerpt": row.log_excerpt, "root_cause_id": row.root_cause_id, "root_cause": row.root_cause,
        "resolution": row.resolution, "downtime_min": row.downtime_min, "trusted": row.trusted,
        "provenance": row.provenance, "source_report_id": row.source_report_id, "synthetic": row.synthetic,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def document_to_dict(row: DocumentRow) -> dict[str, Any]:
    return {c: getattr(row, c) for c in ("id", "name", "doc_id", "doc_type", "title", "revision", "published",
                                         "media_type", "size_bytes", "sha256", "chunk_ids", "in_knowledge_base",
                                         "run_id", "provenance", "synthetic")} | {
        "created_at": row.created_at.isoformat() if row.created_at else None}


def run_to_dict(row: AgentRunRow, with_trace: bool = True) -> dict[str, Any]:
    out = {c: getattr(row, c) for c in ("run_id", "outcome", "status", "report_id", "retries", "latency_ms",
                                        "components", "incident_input", "follow_up_questions", "llm_calls",
                                        "prompt_tokens", "completion_tokens", "cost_usd", "awaiting_approval",
                                        "created_by")}
    out["created_at"] = row.created_at.isoformat() if row.created_at else None
    if with_trace:
        out["trace"] = row.trace
    return out


def audit_to_dict(row: AuditRow) -> dict[str, Any]:
    return {"id": row.id, "ts": row.ts.isoformat() if row.ts else None, "actor": row.actor, "action": row.action,
            "entity_type": row.entity_type, "entity_id": row.entity_id, "provenance": row.provenance,
            "details": row.details}


class Store:
    def __init__(self, url: str, migrate: bool = True):
        self.url = url
        self.engine = _engine(url)
        if migrate:
            upgrade(url)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    # ---- helpers -------------------------------------------------------------------------

    @staticmethod
    def _audit(s: Session, actor: str, action: str, entity_type: str, entity_id: str, provenance: str,
               **details: Any) -> None:
        s.add(AuditRow(actor=actor, action=action, entity_type=entity_type, entity_id=entity_id,
                       provenance=provenance, details=json.loads(json.dumps(details, default=str))))

    # ---- seeding ---------------------------------------------------------------------------

    def seed(self, incidents_file: Path, manuals_dir: Path, chunks: Sequence[Chunk]) -> int:
        """Record the curated synthetic KB (seed incidents and manuals) once. Returns rows added."""
        added = 0
        by_source: dict[str, list[str]] = {}
        for c in chunks:
            if c.doc_type in ("manual", "bulletin"):
                by_source.setdefault(str(c.metadata.get("doc_id") or c.source), []).append(c.chunk_id)
        with self.Session.begin() as s:
            have = set(s.scalars(select(IncidentRow.incident_id)).all())
            for inc in json.loads(incidents_file.read_text()).get("incidents", []):
                if inc["incident_id"] in have:
                    continue
                s.add(IncidentRow(incident_id=inc["incident_id"], machine_id=inc["machine_id"],
                                  error_code=inc["error_code"], category=inc.get("category"), date=inc.get("date"),
                                  symptoms=inc.get("symptoms", []), log_excerpt=inc.get("log_excerpt", ""),
                                  root_cause_id=inc.get("root_cause_id"), root_cause=inc.get("root_cause", ""),
                                  resolution=inc.get("resolution", ""), downtime_min=inc.get("downtime_min"),
                                  trusted=True, provenance=SEED_PROVENANCE, synthetic=True))
                self._audit(s, "system", "seed_incident", "incident", inc["incident_id"], SEED_PROVENANCE)
                added += 1
            have_docs = set(s.scalars(select(DocumentRow.doc_id).where(DocumentRow.provenance == SEED_PROVENANCE)))
            for path in sorted(manuals_dir.glob("*.md")):
                raw = path.read_bytes()
                meta, _ = parse_front_matter(raw.decode("utf-8"))
                doc_id = meta.get("doc_id", path.stem)
                if doc_id in have_docs:
                    continue
                s.add(DocumentRow(name=path.name, doc_id=doc_id, doc_type=meta.get("doc_type", "manual"),
                                  title=meta.get("title"), revision=meta.get("revision"),
                                  published=meta.get("published"), media_type="text/markdown",
                                  size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                                  chunk_ids=sorted(by_source.get(doc_id, [])), in_knowledge_base=True,
                                  provenance=SEED_PROVENANCE, synthetic=True))
                self._audit(s, "system", "seed_document", "document", doc_id, SEED_PROVENANCE, name=path.name)
                added += 1
        return added

    def approved_incident_ids(self) -> set[str]:
        with self.Session() as s:
            return set(s.scalars(select(IncidentRow.incident_id).where(
                IncidentRow.trusted.is_(True), IncidentRow.provenance != SEED_PROVENANCE)))

    def audit(self, actor: str, action: str, entity_type: str, entity_id: str, provenance: str,
              **details: Any) -> None:
        with self.Session.begin() as s:
            self._audit(s, actor, action, entity_type, entity_id, provenance, **details)

    def approved_incidents(self) -> list[dict[str, Any]]:
        """Trusted incidents created by human review (seed incidents are loaded from data/)."""
        with self.Session() as s:
            rows = s.scalars(select(IncidentRow).where(IncidentRow.trusted.is_(True),
                                                       IncidentRow.provenance != SEED_PROVENANCE)
                             .order_by(IncidentRow.incident_id)).all()
            return [incident_to_dict(r) for r in rows]

    # ---- runs, reports, uploads ----------------------------------------------------------------

    def record_upload(self, name: str, media_type: str | None, data: bytes, run_id: str) -> dict[str, Any]:
        prov = f"upload:{name}"
        with self.Session.begin() as s:
            row = DocumentRow(name=name, doc_type="upload", media_type=media_type, size_bytes=len(data),
                              sha256=hashlib.sha256(data).hexdigest(), in_knowledge_base=False, run_id=run_id,
                              provenance=prov, synthetic=True)
            s.add(row)
            s.flush()
            self._audit(s, "upload", "upload_document", "document", str(row.id), prov, name=name, run_id=run_id,
                        size_bytes=len(data), in_knowledge_base=False)
            return document_to_dict(row)

    def save_run(self, result: Any, incident: IncidentInput, components: dict[str, Any],
                 created_by: str | None = None) -> None:
        """Store an agent run with its full trace, token / cost usage and whether it waits for a
        reviewer, plus the report it produced (if any)."""
        usage = getattr(result, "usage", None) or {}
        report: IncidentReport | None = result.report
        with self.Session.begin() as s:
            if report is not None:
                prov = f"agent:{result.run_id}"
                s.add(ReportRow(report_id=report.incident_id, run_id=result.run_id, status=report.status.value,
                                machine_id=report.machine_id, error_code=report.error_code,
                                report=report.model_dump(mode="json"), provenance=prov))
                self._audit(s, "agent", "create_report", "report", report.incident_id, prov,
                            status=report.status.value,
                            suggested=[c.cause_id for c in report.suggested_causes])
            s.add(AgentRunRow(run_id=result.run_id, outcome=result.outcome,
                              status=report.status.value if report else None,
                              report_id=report.incident_id if report else None, retries=result.retries,
                              latency_ms=result.latency_ms, components=components,
                              incident_input=incident.model_dump(mode="json"),
                              follow_up_questions=result.follow_up_questions, trace=result.trace,
                              llm_calls=int(usage.get("llm_calls", 0)),
                              prompt_tokens=int(usage.get("prompt_tokens", 0)),
                              completion_tokens=int(usage.get("completion_tokens", 0)),
                              cost_usd=float(usage.get("cost_usd", 0.0)),
                              awaiting_approval=bool(getattr(result, "awaiting_approval", False)),
                              created_by=created_by))
            self._audit(s, "agent", "agent_run", "agent_run", result.run_id, f"agent:{result.run_id}",
                        outcome=result.outcome, retries=result.retries, created_by=created_by)

    def run_awaiting_approval(self, run_id: str) -> bool:
        with self.Session() as s:
            row = s.get(AgentRunRow, run_id)
            return bool(row is not None and row.awaiting_approval)

    def close_approval(self, run_id: str, decision: dict[str, Any], trace: list[dict[str, Any]]) -> None:
        """Record that a paused run was resumed with a reviewer's decision (its trace is extended)."""
        with self.Session.begin() as s:
            row = s.get(AgentRunRow, run_id)
            if row is None:
                raise NotFoundError(f"run {run_id} not found")
            offset = len(row.trace or [])
            row.trace = [*(row.trace or []), *({**e, "seq": offset + i + 1} for i, e in enumerate(trace))]
            row.awaiting_approval = False
            self._audit(s, f"human:{decision.get('reviewer', '?')}", "resume_run", "agent_run", run_id,
                        f"agent:{run_id}", decision=decision.get("action"), report_id=decision.get("report_id"))

    def get_report(self, report_id: str) -> IncidentReport:
        with self.Session() as s:
            row = s.get(ReportRow, report_id)
            if row is None:
                raise NotFoundError(f"report {report_id} not found")
            return IncidentReport.model_validate(row.report)

    def list_reports(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.Session() as s:
            q = select(ReportRow).order_by(ReportRow.created_at.desc()).limit(limit)
            if status:
                q = q.where(ReportRow.status == status)
            return [r.report for r in s.scalars(q)]

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self.Session() as s:
            row = s.get(AgentRunRow, run_id)
            if row is None:
                raise NotFoundError(f"run {run_id} not found")
            out = run_to_dict(row)
            out["uploads"] = [document_to_dict(d) for d in
                              s.scalars(select(DocumentRow).where(DocumentRow.run_id == run_id))]
            return out

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.Session() as s:
            rows = s.scalars(select(AgentRunRow).order_by(AgentRunRow.created_at.desc()).limit(limit))
            return [run_to_dict(r, with_trace=False) for r in rows]

    def list_incidents(self, q: str | None = None, machine_id: str | None = None, error_code: str | None = None,
                       root_cause_id: str | None = None, category: str | None = None,
                       trusted: bool | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self.Session() as s:
            stmt = select(IncidentRow).order_by(IncidentRow.incident_id).limit(limit)
            for col, val in ((IncidentRow.machine_id, machine_id), (IncidentRow.error_code, error_code),
                             (IncidentRow.root_cause_id, root_cause_id), (IncidentRow.category, category)):
                if val:
                    stmt = stmt.where(func.upper(col) == val.strip().upper())
            if trusted is not None:
                stmt = stmt.where(IncidentRow.trusted.is_(trusted))
            if q:
                term = q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                like = f"%{term}%"
                cols = (IncidentRow.incident_id, IncidentRow.root_cause, IncidentRow.resolution,
                        IncidentRow.log_excerpt, IncidentRow.root_cause_id, cast(IncidentRow.symptoms, Text))
                stmt = stmt.where(or_(*(c.ilike(like, escape="\\") for c in cols)))
            return [incident_to_dict(r) for r in s.scalars(stmt)]

    def list_documents(self, doc_type: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self.Session() as s:
            stmt = select(DocumentRow).order_by(DocumentRow.id).limit(limit)
            if doc_type:
                stmt = stmt.where(DocumentRow.doc_type == doc_type)
            return [document_to_dict(r) for r in s.scalars(stmt)]

    def list_audit(self, entity_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self.Session() as s:
            stmt = select(AuditRow).order_by(AuditRow.id.desc()).limit(limit)
            if entity_id:
                stmt = stmt.where(AuditRow.entity_id == entity_id)
            return [audit_to_dict(r) for r in s.scalars(stmt)]

    def list_feedback(self, report_id: str | None = None) -> list[dict[str, Any]]:
        with self.Session() as s:
            stmt = select(FeedbackRow).order_by(FeedbackRow.id)
            if report_id:
                stmt = stmt.where(FeedbackRow.report_id == report_id)
            return [{c: getattr(r, c) for c in ("id", "report_id", "action", "reviewer", "comment",
                                                 "suggested_cause_id", "confirmed_cause_id", "agreed_with_agent")}
                    for r in s.scalars(stmt)]

    # ---- human review gate ----------------------------------------------------------------------

    def review(self, report_id: str, action: ReviewAction, reviewer: str, *, comment: str = "",
               confirmed_cause_id: str | None = None, confirmed_cause: str | None = None,
               resolution: str | None = None, downtime_min: int | None = None
               ) -> tuple[IncidentReport, dict[str, Any] | None]:
        """Apply a human decision. Returns the updated report and, for approve/edit, the new trusted
        incident. Raises NotFoundError, ReviewConflictError, EvalLeakageError or ValueError."""
        actor = f"human:{reviewer}"
        try:
            with self.Session.begin() as s:
                row = s.get(ReportRow, report_id)
                if row is None:
                    raise NotFoundError(f"report {report_id} not found")
                if row.status not in PENDING:
                    raise ReviewConflictError(f"report {report_id} is already {row.status}")
                report = IncidentReport.model_validate(row.report)
                top = report.suggested_causes[0] if report.suggested_causes else None
                incident: dict[str, Any] | None = None
                if action == "reject":
                    updated = report.model_copy(update={"status": Status.REJECTED, "reviewed_by": reviewer})
                else:
                    if action == "approve":
                        if top is None:
                            raise ValueError("an abstained report has no suggestion to approve; use edit to "
                                             "record the confirmed cause")
                        confirmed_cause_id, confirmed_cause = top.cause_id, top.description
                    updated = IncidentReport.model_validate({
                        **report.model_dump(), "status": Status.CONFIRMED, "reviewed_by": reviewer,
                        "confirmed_cause_id": confirmed_cause_id, "confirmed_cause": confirmed_cause,
                        "human_resolution": resolution})
                    incident = self._new_incident(s, updated, row.run_id, reviewer, downtime_min)
                updated = IncidentReport.model_validate(updated.model_dump())
                # conditional update: a concurrent review of the same report cannot both succeed
                res = s.execute(update(ReportRow).where(ReportRow.report_id == report_id,
                                                        ReportRow.status.in_(PENDING))
                                .values(status=updated.status.value, report=updated.model_dump(mode="json"),
                                        updated_at=utcnow()))
                assert isinstance(res, CursorResult)
                if res.rowcount != 1:
                    raise ReviewConflictError(f"report {report_id} was reviewed concurrently")
                agreed = None if top is None or action == "reject" else (updated.confirmed_cause_id == top.cause_id)
                s.add(FeedbackRow(report_id=report_id, action=action, reviewer=reviewer, comment=comment,
                                  suggested_cause_id=top.cause_id if top else None,
                                  confirmed_cause_id=updated.confirmed_cause_id, agreed_with_agent=agreed))
                self._audit(s, actor, f"review_{action}", "report", report_id, actor, status=updated.status.value,
                            confirmed_cause_id=updated.confirmed_cause_id, comment=comment[:500])
                if incident is not None:
                    self._audit(s, actor, "create_trusted_incident", "incident", incident["incident_id"],
                                incident["provenance"], source_report_id=report_id)
                return updated, incident
        except (ValueError, ReviewConflictError) as exc:  # incl. EvalLeakageError and ValidationError
            with self.Session.begin() as s:
                self._audit(s, actor, f"review_{action}_refused", "report", report_id, actor,
                            reason=f"{type(exc).__name__}: {exc}"[:500])
            raise

    def _new_incident(self, s: Session, report: IncidentReport, run_id: str | None, reviewer: str,
                      downtime_min: int | None) -> dict[str, Any]:
        run = s.get(AgentRunRow, run_id) if run_id else None
        log_text = (run.incident_input.get("log_excerpt", "") if run else "")[:4000]
        log_text, _ = quarantine(log_text)  # instruction-like lines never become trusted evidence
        symptoms = [sym for sym in report.symptoms if not quarantine(sym)[1]]
        # random suffix: unique across processes sharing the database (API and UI)
        incident_id = f"{APPROVED_PREFIX}{uuid.uuid4().hex[:8].upper()}"
        provenance = f"human:{reviewer} via report {report.incident_id}"
        record = {"incident_id": incident_id, "machine_id": report.machine_id, "error_code": report.error_code,
                  "date": report.timestamp.date().isoformat(), "symptoms": symptoms, "log_excerpt": log_text,
                  "root_cause_id": report.confirmed_cause_id, "root_cause": report.confirmed_cause or "",
                  "resolution": report.human_resolution or "", "downtime_min": downtime_min}
        problems = leakage_problems([incident_chunk(record).text]) + incident_leakage_problems(record)
        if problems:
            raise EvalLeakageError(f"refusing to store {incident_id} as a trusted incident: {problems[0]}")
        s.add(IncidentRow(**record, trusted=True, provenance=provenance, source_report_id=report.incident_id,
                          synthetic=True))
        return {**record, "trusted": True, "provenance": provenance, "source_report_id": report.incident_id}


def chunks_for_incidents(incidents: Iterable[dict[str, Any]]) -> list[Chunk]:
    return [incident_chunk(inc, source="approved-reports", provenance=inc["provenance"]) for inc in incidents]
