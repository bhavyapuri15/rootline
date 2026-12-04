"""Application service: agent + knowledge index + store, shared by the API and the UI.

Uploads are validated here (type, size, content) and attached to the incident as untrusted text.
They are recorded in `documents` with their provenance but never added to the knowledge base.
"""

from __future__ import annotations

import io
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rootline.agent import AgentResult, DiagnosisAgent, IncidentInput, IncidentReport, build_agent
from rootline.agent.schema import Attachment
from rootline.agent.tools import default_log_analyzer
from rootline.config import CATALOG_FILE, INCIDENTS_FILE, MANUALS_DIR, db_url
from rootline.db.store import ReviewAction, Store, chunks_for_incidents
from rootline.llm.client import LLMClient, get_llm
from rootline.retrieval import load_knowledge_base
from rootline.retrieval.pg import PgKnowledgeIndex, build_corpus
from rootline.retrieval.retrievers import SearchIndex

KB_CORPUS = "kb"

MAX_UPLOAD_BYTES = 1_000_000
MAX_UPLOADS = 5
# suffix -> accepted declared media types (browsers often send octet-stream for logs)
UPLOAD_TYPES: dict[str, set[str]] = {
    ".txt": {"text/plain", "application/octet-stream"},
    ".log": {"text/plain", "text/x-log", "application/octet-stream"},
    ".md": {"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"},
    ".csv": {"text/csv", "application/vnd.ms-excel", "text/plain", "application/octet-stream"},
    ".json": {"application/json", "text/plain", "application/octet-stream"},
    ".pdf": {"application/pdf", "application/octet-stream"},
}


class UploadError(ValueError):
    def __init__(self, message: str, status_code: int = 415):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Upload:
    name: str
    data: bytes
    media_type: str | None = None


def validate_upload(upload: Upload) -> Attachment:
    """Check type, size and content of an uploaded file and return its text as an attachment."""
    name = Path(upload.name or "").name
    if not name:
        raise UploadError("file has no name", 422)
    suffix = Path(name).suffix.lower()
    if suffix not in UPLOAD_TYPES:
        raise UploadError(f"unsupported file type {suffix or '(none)'}; allowed: {', '.join(sorted(UPLOAD_TYPES))}")
    media = (upload.media_type or "application/octet-stream").split(";")[0].strip().lower()
    if media not in UPLOAD_TYPES[suffix]:
        raise UploadError(f"content type {media} does not match {suffix}")
    size = len(upload.data)
    if size == 0:
        raise UploadError(f"{name} is empty", 422)
    if size > MAX_UPLOAD_BYTES:
        raise UploadError(f"{name} is {size} bytes; the limit is {MAX_UPLOAD_BYTES}", 413)
    if suffix == ".pdf":
        if not upload.data.startswith(b"%PDF-"):
            raise UploadError(f"{name} is not a PDF file")
        try:
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(upload.data)).pages)
        except Exception as exc:  # pypdf raises many types on malformed files
            raise UploadError(f"{name} could not be read as PDF ({type(exc).__name__})", 422) from exc
    else:
        if b"\x00" in upload.data:
            raise UploadError(f"{name} looks like a binary file")
        try:
            text = upload.data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UploadError(f"{name} is not UTF-8 text", 422) from exc
        if suffix == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise UploadError(f"{name} is not valid JSON", 422) from exc
    text = text.strip()
    if not text:
        raise UploadError(f"{name} contains no text", 422)
    if len(text) > 200_000:
        raise UploadError(f"{name} has more than 200000 characters of text", 413)
    return Attachment(name=name, content=text)


def known_causes() -> dict[str, str]:
    return {rc["root_cause_id"]: rc["description"] for rc in json.loads(CATALOG_FILE.read_text())["root_causes"]}


class RootlineService:
    def __init__(self, url: str | None = None, index: SearchIndex | None = None,
                 llm: LLMClient | None = None, use_llm: bool = True, agent: DiagnosisAgent | None = None):
        self.store = Store(url or db_url())
        self._unindexable: set[str] = set()
        self.index = index if index is not None else self._pg_index()
        # approved incidents are added one by one, so a single bad record cannot block start-up
        self.sync_index()
        self.store.seed(INCIDENTS_FILE, MANUALS_DIR, self.index.chunks)
        self.llm = llm if llm is not None else (get_llm() if use_llm else None)
        self.agent = agent or build_agent(self.index, llm=self.llm, log_analyzer=default_log_analyzer())
        self._review_lock = threading.Lock()
        self.cause_descriptions = known_causes()
        self.cause_ids = set(self.cause_descriptions)

    def _pg_index(self) -> PgKnowledgeIndex:
        """The synthetic KB corpus in Postgres; built from data/ on first start if `make seed` has
        not run (it is small: manuals and seed incidents)."""
        index = PgKnowledgeIndex(self.store.engine, KB_CORPUS)
        if not index.chunks:
            build_corpus(self.store.engine, KB_CORPUS, load_knowledge_base(), ["base"],
                         "Synthetic KB: manuals and seed incidents (data/)", provenance="seed:synthetic")
        return index

    def sync_index(self) -> list[str]:
        """Add trusted incidents approved by another process sharing the database (API and UI)."""
        missing = self.store.approved_incident_ids() - {c.chunk_id for c in self.index.chunks}
        if not missing:
            return []
        added: list[str] = []
        for inc in self.store.approved_incidents():
            if inc["incident_id"] not in missing or inc["incident_id"] in self._unindexable:
                continue
            try:
                added += [c.chunk_id for c in self.index.add(chunks_for_incidents([inc]))]
            except Exception as exc:  # noqa: BLE001 - one bad record must not break diagnosis or search
                self._unindexable.add(inc["incident_id"])
                self.store.audit("system", "index_add_failed", "incident", inc["incident_id"], inc["provenance"],
                                 error=f"{type(exc).__name__}: {exc}"[:300])
        return added

    @property
    def components(self) -> dict[str, Any]:
        a = self.agent
        return {"diagnoser": a.diagnoser.name, "judge": a.judge.name, "rewriter": a.rewriter.name,
                "retriever": a.retriever_name, "max_retries": a.max_retries,
                "llm_model": getattr(self.llm, "model", None)}

    def diagnose(self, incident: IncidentInput | dict[str, Any], uploads: list[Upload] | tuple[Upload, ...] = ()
                 ) -> AgentResult:
        incident = incident if isinstance(incident, IncidentInput) else IncidentInput.model_validate(incident)
        if len(uploads) + len(incident.attachments) > MAX_UPLOADS:
            raise UploadError(f"at most {MAX_UPLOADS} files per incident", 413)
        attachments = [validate_upload(u) for u in uploads]   # validate all before recording any
        if attachments:
            incident = IncidentInput.model_validate({**incident.model_dump(),
                                                     "attachments": [*incident.model_dump()["attachments"],
                                                                     *(a.model_dump() for a in attachments)]})
        self.sync_index()
        result = self.agent.run(incident)
        for u in uploads:
            self.store.record_upload(Path(u.name).name, u.media_type, u.data, result.run_id)
        self.store.save_run(result, incident, self.components)
        return result

    def review(self, report_id: str, action: ReviewAction, reviewer: str, **kwargs: Any) -> dict[str, Any]:
        try:
            self._check_review(action, reviewer, kwargs)
        except ValueError as exc:
            self.store.get_report(report_id)  # 404 for an unknown report, before auditing
            actor = f"human:{(reviewer or '').strip() or '?'}"
            self.store.audit(actor, f"review_{action}_refused", "report", report_id, actor,
                             reason=f"{type(exc).__name__}: {exc}"[:500])
            raise
        return self._review(report_id, action, reviewer.strip(), **kwargs)

    def _check_review(self, action: ReviewAction, reviewer: str, kwargs: dict[str, Any]) -> None:
        reviewer = (reviewer or "").strip()
        if not reviewer:
            raise ValueError("reviewer is required")
        cause_id = kwargs.get("confirmed_cause_id")
        if cause_id is not None and cause_id not in self.cause_ids:
            raise ValueError(f"unknown root cause id {cause_id}; use a taxonomy id or describe the cause in text")
        if action in ("approve", "edit") and not (kwargs.get("resolution") or "").strip():
            raise ValueError("a resolution is required to confirm a report")
        if action == "edit" and not (cause_id or (kwargs.get("confirmed_cause") or "").strip()):
            raise ValueError("edit needs confirmed_cause_id or confirmed_cause")
        if action == "reject" and not (kwargs.get("comment") or "").strip():
            raise ValueError("a reason (comment) is required to reject a report")
        if action == "edit" and cause_id and not (kwargs.get("confirmed_cause") or "").strip():
            kwargs["confirmed_cause"] = self.cause_descriptions[cause_id]

    def _review(self, report_id: str, action: ReviewAction, reviewer: str, **kwargs: Any) -> dict[str, Any]:
        with self._review_lock:
            report, incident = self.store.review(report_id, action, reviewer, **kwargs)
            added: list[str] = []
            if incident is not None:
                # the DB is the source of truth (committed above); the index is rebuilt from it on
                # restart, so a failed index update is audited and repaired by sync_index later
                try:
                    added = [c.chunk_id for c in self.index.add(chunks_for_incidents([incident]))]
                except Exception as exc:  # noqa: BLE001 - any indexing failure must not undo the review
                    self.store.audit("system", "index_add_failed", "incident", incident["incident_id"],
                                     incident["provenance"], error=f"{type(exc).__name__}: {exc}"[:300])
        return {"report": report.model_dump(mode="json"), "incident": incident, "added_to_knowledge_base": added}

    def get_report(self, report_id: str) -> IncidentReport:
        return self.store.get_report(report_id)

    def search_knowledge(self, query: str, k: int = 10, doc_types: list[str] | None = None,
                         retriever: str = "hybrid") -> list[dict[str, Any]]:
        self.sync_index()
        hits = self.index.search(query, k=k, doc_types=doc_types or None, retriever=retriever)
        return [{"chunk_id": h.chunk_id, "rank": h.rank, "score": h.score, "retriever": h.retriever,
                 "doc_type": h.chunk.doc_type, "citation": h.citation.model_dump(), "label": h.citation.label(),
                 "text": h.chunk.text} for h in hits]
