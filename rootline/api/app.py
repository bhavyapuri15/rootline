"""FastAPI app: diagnose incidents, review reports, browse the knowledge base and agent runs.

Run: `uvicorn rootline.api.app:app` (the knowledge index is built on first start).
All data served by this API is synthetic.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rootline.agent import IncidentInput
from rootline.db.store import NotFoundError, ReviewConflictError
from rootline.retrieval.guard import EvalLeakageError
from rootline.service import MAX_UPLOAD_BYTES, MAX_UPLOADS, RootlineService, Upload, UploadError

MAX_REQUEST_BYTES = MAX_UPLOADS * MAX_UPLOAD_BYTES + 300_000


class BodySizeLimit:
    """Reject request bodies larger than `limit`, counting the bytes actually received (so a missing
    or false Content-Length, or chunked transfer, cannot get around the limit)."""

    def __init__(self, app: ASGIApp, limit: int = MAX_REQUEST_BYTES):
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.limit:
            await JSONResponse(status_code=413, content={"detail": "request too large"})(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    # HTTPException passes through FastAPI's body parsing (other errors become 400)
                    raise HTTPException(status_code=413, detail="request too large")
            return message

        await self.app(scope, limited_receive, send)


class ApproveRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    resolution: str = Field(min_length=1, max_length=4000)
    comment: str = Field(default="", max_length=4000)
    downtime_min: int | None = Field(default=None, ge=0, le=100_000)


class EditRequest(ApproveRequest):
    confirmed_cause_id: str | None = Field(default=None, max_length=64)
    confirmed_cause: str | None = Field(default=None, max_length=1000)


class RejectRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str = Field(min_length=1, max_length=4000)


class DiagnoseResponse(BaseModel):
    run_id: str
    outcome: Literal["NEEDS_INFO", "REPORT"]
    follow_up_questions: list[str] = Field(default_factory=list)
    report: dict[str, Any] | None = None
    retries: int
    latency_ms: float
    synthetic_data: bool = True


def _split_symptoms(values: list[str]) -> list[str]:
    out: list[str] = []
    for v in values:
        out.extend(s.strip() for s in v.replace(";", "\n").splitlines() if s.strip())
    return out


def create_app(service: RootlineService | None = None) -> FastAPI:
    app = FastAPI(title="Rootline", version="0.1.0",
                  description="Evidence-grounded decision support for industrial fault diagnosis. "
                              "Synthetic data prototype: suggestions only, a human approves every result.")
    app.add_middleware(BodySizeLimit)
    state: dict[str, RootlineService] = {}
    lock = threading.Lock()

    def svc() -> RootlineService:
        if "svc" not in state:
            with lock:  # concurrent first requests must not build (and seed) two services
                if "svc" not in state:
                    state["svc"] = service or RootlineService()
        return state["svc"]

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ReviewConflictError)
    async def _conflict(_: Request, exc: ReviewConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(EvalLeakageError)
    async def _leak(_: Request, exc: EvalLeakageError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(UploadError)
    async def _upload(_: Request, exc: UploadError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(ValidationError)
    async def _invalid(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": json.loads(exc.json(include_url=False))})

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, Any]:
        s = svc()
        return {"status": "ok", "synthetic_data": True, "chunks": len(s.index.chunks), "components": s.components}

    @app.post("/diagnose", response_model=DiagnoseResponse)
    async def diagnose(request: Request) -> DiagnoseResponse:
        """JSON body (IncidentInput), or multipart form with the same fields plus `files` uploads.
        Uploaded files are validated (type, size, content) and attached as untrusted text."""
        ctype = request.headers.get("content-type", "")
        uploads: list[Upload] = []
        if ctype.startswith("multipart/form-data"):
            # the body size is capped by BodySizeLimit; the file count is checked here
            form = await request.form(max_files=1000, max_fields=1000)
            try:
                files = [f for f in form.getlist("files") if not isinstance(f, str)]
                if len(files) > MAX_UPLOADS:
                    raise UploadError(f"at most {MAX_UPLOADS} files per incident", 413)
                for f in files:
                    data = await f.read(MAX_UPLOAD_BYTES + 1)
                    uploads.append(Upload(name=f.filename or "", data=data, media_type=f.content_type))
                text = {k: v for k, v in form.multi_items() if isinstance(v, str)}
            finally:
                await form.close()
            incident = IncidentInput.model_validate({
                "machine_id": text.get("machine_id") or None, "error_code": text.get("error_code") or None,
                "description": text.get("description", ""),
                "symptoms": _split_symptoms([v for v in form.getlist("symptoms") if isinstance(v, str)]),
                "log_excerpt": text.get("log_excerpt", "")})
        elif ctype.startswith("application/json"):
            try:
                body = await request.json()
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="invalid JSON body") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="expected a JSON object")
            # inline attachments go through the same validation and recording as file uploads
            raw = body.pop("attachments", None) or []
            if not isinstance(raw, list) or not all(isinstance(a, dict) for a in raw):
                raise HTTPException(status_code=422, detail="attachments must be a list of {name, content}")
            if not all(isinstance(a.get(k, ""), str) or a.get(k) is None for a in raw
                       for k in ("name", "content", "media_type")):
                raise HTTPException(status_code=422, detail="attachment name, content and media_type must be text")
            uploads = [Upload(name=a.get("name") or "", data=(a.get("content") or "").encode("utf-8"),
                              media_type=a.get("media_type")) for a in raw]
            incident = IncidentInput.model_validate(body)
        else:
            raise HTTPException(status_code=415, detail="use application/json or multipart/form-data")
        result = await run_in_threadpool(svc().diagnose, incident, uploads)
        return DiagnoseResponse(run_id=result.run_id, outcome=result.outcome,
                                follow_up_questions=result.follow_up_questions,
                                report=result.report.model_dump(mode="json") if result.report else None,
                                retries=result.retries, latency_ms=result.latency_ms)

    @app.get("/reports")
    def list_reports(status: str | None = None, limit: int = Query(100, ge=1, le=500)) -> list[dict[str, Any]]:
        return svc().store.list_reports(status=status, limit=limit)

    @app.get("/reports/{report_id}")
    def get_report(report_id: str) -> dict[str, Any]:
        return svc().get_report(report_id).model_dump(mode="json")

    @app.post("/reports/{report_id}/approve")
    def approve(report_id: str, body: ApproveRequest) -> dict[str, Any]:
        """Confirm the agent's top suggested cause. Creates a trusted incident in the KB."""
        return svc().review(report_id, "approve", body.reviewer, resolution=body.resolution, comment=body.comment,
                            downtime_min=body.downtime_min)

    @app.post("/reports/{report_id}/edit")
    def edit(report_id: str, body: EditRequest) -> dict[str, Any]:
        """Confirm a cause chosen or corrected by the reviewer. Creates a trusted incident in the KB."""
        return svc().review(report_id, "edit", body.reviewer, resolution=body.resolution, comment=body.comment,
                            downtime_min=body.downtime_min, confirmed_cause_id=body.confirmed_cause_id,
                            confirmed_cause=body.confirmed_cause)

    @app.post("/reports/{report_id}/reject")
    def reject(report_id: str, body: RejectRequest) -> dict[str, Any]:
        """Reject the report. Nothing is added to the knowledge base."""
        return svc().review(report_id, "reject", body.reviewer, comment=body.comment)

    @app.get("/reports/{report_id}/feedback")
    def feedback(report_id: str) -> list[dict[str, Any]]:
        svc().get_report(report_id)
        return svc().store.list_feedback(report_id)

    @app.get("/incidents")
    def incidents(q: str | None = None, machine_id: str | None = None, error_code: str | None = None,
                  root_cause_id: str | None = None, category: str | None = None, trusted: bool | None = None,
                  limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return svc().store.list_incidents(q=q, machine_id=machine_id, error_code=error_code,
                                          root_cause_id=root_cause_id, category=category, trusted=trusted,
                                          limit=limit)

    @app.get("/documents")
    def documents(doc_type: str | None = None, limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return svc().store.list_documents(doc_type=doc_type, limit=limit)

    @app.get("/search")
    def search(q: str = Query(min_length=1, max_length=2000), k: int = Query(10, ge=1, le=50),
               doc_type: list[str] | None = Query(None),
               retriever: Literal["bm25", "vector", "hybrid"] = "hybrid") -> list[dict[str, Any]]:
        return svc().search_knowledge(q, k=k, doc_types=doc_type, retriever=retriever)

    @app.get("/chunks/{chunk_id:path}")
    def chunk(chunk_id: str) -> dict[str, Any]:
        """The KB chunk behind a citation (text, source, section, page)."""
        c = svc().index.get(chunk_id)
        if c is None:
            raise NotFoundError(f"chunk {chunk_id} not found")
        return {"chunk_id": c.chunk_id, "doc_type": c.doc_type, "citation": c.citation.model_dump(),
                "label": c.citation.label(), "text": c.text,
                "provenance": c.metadata.get("provenance"), "synthetic": True}

    @app.get("/evaluations")
    def evaluations() -> list[dict[str, Any]]:
        """Logged evaluation runs from eval/results/ (the only source of reported numbers)."""
        from rootline.evaluation import list_results
        return list_results()

    @app.get("/evaluations/suites")
    def evaluation_suites() -> list[dict[str, Any]]:
        """System-comparison runs written by `python -m eval.run` (eval/results/<timestamp>/)."""
        from rootline.benchmark.runner import list_suites
        return list_suites()

    @app.get("/runs")
    def runs(limit: int = Query(100, ge=1, le=500)) -> list[dict[str, Any]]:
        return svc().store.list_runs(limit=limit)

    @app.get("/runs/{run_id}")
    def run(run_id: str) -> dict[str, Any]:
        return svc().store.get_run(run_id)

    @app.get("/audit")
    def audit(entity_id: str | None = None, limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return svc().store.list_audit(entity_id=entity_id, limit=limit)

    return app


def __getattr__(name: str) -> Any:  # lazy `app` for `uvicorn rootline.api.app:app`
    if name == "app":
        return create_app()
    raise AttributeError(name)
