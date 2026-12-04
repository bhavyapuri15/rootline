"""FastAPI app: diagnose incidents, review reports, browse the knowledge base, agent runs and jobs.

Run: `uvicorn rootline.api.app:app` (or `make up`). All data served by this API is synthetic.

- Versioned routes under /api/v1; /health and /metrics (Prometheus) stay at the root.
- JWT bearer auth (POST /api/v1/auth/token): `engineer` diagnoses and reads; only `reviewer`
  approves, edits or rejects reports, reads the audit log and runs background jobs. The reviewer
  recorded on a decision is the authenticated user.
- Rate limits per user (per client address for log-in) in Redis; uploads are validated for type,
  size and content (rootline/service.py).
- Each request gets an id (X-Request-ID), one JSON log line and a latency observation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rootline.agent import IncidentInput
from rootline.agent.schema import IncidentReport
from rootline.agent.trace import trace_listener
from rootline.api import schemas as out
from rootline.api.schemas import DiagnoseResult
from rootline.auth import TOKEN_TTL, AuthError, authenticate, decode_token, get_user, issue_token, token_still_valid
from rootline.db.store import NotFoundError, ReviewConflictError
from rootline.observability import HTTP_LATENCY, RATE_LIMITED, bound, configure_logging
from rootline.ratelimit import RateLimiter
from rootline.retrieval.guard import EvalLeakageError
from rootline.service import MAX_UPLOAD_BYTES, MAX_UPLOADS, RootlineService, Upload, UploadError

API = "/api/v1"
log = logging.getLogger("rootline.api")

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
    resolution: str = Field(min_length=1, max_length=4000)
    comment: str = Field(default="", max_length=4000)
    downtime_min: int | None = Field(default=None, ge=0, le=100_000)


class EditRequest(ApproveRequest):
    confirmed_cause_id: str | None = Field(default=None, max_length=64)
    confirmed_cause: str | None = Field(default=None, max_length=1000)


class RejectRequest(BaseModel):
    comment: str = Field(min_length=1, max_length=4000)


class TokenRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class JobRequest(BaseModel):
    kind: Literal["ingest", "index", "train", "evaluate"]
    params: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Principal:
    username: str
    role: str


class DiagnoseResponse(BaseModel):
    run_id: str
    outcome: Literal["NEEDS_INFO", "REPORT"]
    follow_up_questions: list[str] = Field(default_factory=list)
    follow_up_fields: list[str] = Field(default_factory=list)
    report: dict[str, Any] | None = None
    retries: int
    latency_ms: float
    awaiting_approval: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)
    synthetic_data: bool = True


def _split_symptoms(values: list[str]) -> list[str]:
    out: list[str] = []
    for v in values:
        out.extend(s.strip() for s in v.replace(";", "\n").splitlines() if s.strip())
    return out


def create_app(service: RootlineService | None = None, limiter: RateLimiter | None = None,
               enqueue: Callable[..., str] | None = None, job_status: Callable[[str], dict[str, Any]] | None = None
               ) -> FastAPI:
    """`limiter`, `enqueue` and `job_status` default to Redis / RQ (tests pass their own)."""
    app = FastAPI(title="Rootline", version="0.4.0",
                  description="Evidence-grounded decision support for industrial fault diagnosis. "
                              "Synthetic data prototype: suggestions only, a human approves every result.")
    app.add_middleware(BodySizeLimit)
    state: dict[str, Any] = {}
    running: set[asyncio.Task[None]] = set()      # streamed diagnoses still in progress
    lock = threading.Lock()
    bearer = HTTPBearer(auto_error=False)

    def rate_limiter() -> RateLimiter:
        if "limiter" not in state:
            state["limiter"] = limiter or RateLimiter()
        return state["limiter"]

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[[Request], Any]) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        rid = "".join(ch for ch in rid if ch.isalnum() or ch in "-_")[:64] or uuid.uuid4().hex[:16]
        start = time.perf_counter()
        with bound(request_id=rid):
            response = await call_next(request)
            elapsed = time.perf_counter() - start
            route = getattr(request.scope.get("route"), "path", "unmatched")
            HTTP_LATENCY.labels(request.method, route, str(response.status_code)).observe(elapsed)
            log.info("request", extra={"method": request.method, "route": route, "status": response.status_code,
                                       "latency_ms": round(elapsed * 1000, 1),
                                       "user": getattr(request.state, "user", None)})
        response.headers["X-Request-ID"] = rid
        return response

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

    # ---- auth and rate limits ----------------------------------------------------------------------

    def principal(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Principal:
        if creds is None or creds.scheme.lower() != "bearer":
            raise HTTPException(401, "not authenticated", headers={"WWW-Authenticate": "Bearer"})
        try:
            claims = decode_token(creds.credentials)
        except AuthError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc
        user = get_user(svc().store, claims["sub"])
        if user is None or not token_still_valid(claims, user):    # deleted user, changed role or password
            raise HTTPException(401, "token no longer valid", headers={"WWW-Authenticate": "Bearer"})
        request.state.user = user.username
        return Principal(user.username, user.role)

    def rate_limit(scope: str, identity: str) -> None:
        d = rate_limiter().hit(scope, identity)
        if not d.allowed:
            RATE_LIMITED.labels(scope).inc()
            raise HTTPException(429, f"rate limit of {d.limit} requests per minute reached",
                                headers={"Retry-After": str(d.retry_after_s)})

    def user(p: Principal = Depends(principal)) -> Principal:
        rate_limit("api", p.username)
        return p

    def reviewer(p: Principal = Depends(user)) -> Principal:
        if p.role != "reviewer":
            raise HTTPException(403, "only a reviewer can do this")
        return p

    # dependencies as defaults: closures cannot be resolved from string annotations
    as_user, as_reviewer = Depends(user), Depends(reviewer)

    # ---- operations ----------------------------------------------------------------------------------

    @app.get("/health")
    def health() -> dict[str, Any]:
        s = svc()
        return {"status": "ok", "synthetic_data": True, "chunks": len(s.index.chunks), "components": s.components}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    v1 = APIRouter(prefix=API)

    @v1.post("/auth/token", response_model=out.TokenResponse)
    def token(body: TokenRequest, request: Request) -> dict[str, Any]:
        # per client address and per attempted name (guessing one account from many addresses)
        rate_limit("login", f"addr:{request.client.host if request.client else '?'}")
        rate_limit("login", f"name:{body.username[:100]}")
        try:
            row = authenticate(svc().store, body.username, body.password)
        except AuthError as exc:
            # the caller is not authenticated: the attempted name is recorded as data, not as the actor
            svc().store.audit("anonymous", "login_failed", "auth", "login", "auth",
                              attempted_username=body.username[:100])
            raise HTTPException(401, "invalid username or password") from exc
        return {"access_token": issue_token(row.username, row.role, row.password_hash), "token_type": "bearer",
                "expires_in": int(TOKEN_TTL.total_seconds()), "username": row.username, "role": row.role}

    @v1.get("/auth/me", response_model=out.Me)
    def me(p: Principal = as_user) -> dict[str, str]:
        return {"username": p.username, "role": p.role}

    async def read_incident(request: Request) -> tuple[IncidentInput, list[Upload]]:
        """JSON body (IncidentInput), or multipart form with the same fields plus `files` uploads."""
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
        return incident, uploads

    def diagnose_result(result: Any) -> DiagnoseResponse:
        return DiagnoseResponse(run_id=result.run_id, outcome=result.outcome,
                                follow_up_questions=result.follow_up_questions,
                                follow_up_fields=result.follow_up_fields,
                                report=result.report.model_dump(mode="json") if result.report else None,
                                retries=result.retries, latency_ms=result.latency_ms,
                                awaiting_approval=result.awaiting_approval, usage=result.usage)

    @v1.post("/diagnose", response_model=DiagnoseResult)
    async def diagnose(request: Request, p: Principal = as_user) -> DiagnoseResponse:
        """JSON body (IncidentInput), or multipart form with the same fields plus `files` uploads.
        Uploaded files are validated (type, size, content) and attached as untrusted text."""
        incident, uploads = await read_incident(request)
        rate_limit("diagnose", p.username)
        result = await run_in_threadpool(svc().diagnose, incident, uploads, p.username)
        return diagnose_result(result)

    @v1.post("/diagnose/stream", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}},
                              "description": "Server-sent events: `trace` (one per agent node, tool call and "
                                             "check, TraceEvent JSON with run_id), then `result` "
                                             "(DiagnoseResult JSON) or `error` ({status, detail})."}})
    async def diagnose_stream(request: Request, p: Principal = as_user) -> StreamingResponse:
        """The same diagnosis as POST /diagnose, streamed node by node while the agent runs."""
        incident, uploads = await read_incident(request)
        rate_limit("diagnose", p.username)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def on_event(run_id: str, ev: Any) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("trace", {"run_id": run_id, **ev.model_dump(mode="json")}))

        def work() -> Any:
            with trace_listener(on_event):
                return svc().diagnose(incident, uploads, p.username)

        async def run() -> None:
            try:
                result = await run_in_threadpool(work)
                await queue.put(("result", diagnose_result(result).model_dump(mode="json")))
            except HTTPException as exc:
                await queue.put(("error", {"status": exc.status_code, "detail": exc.detail}))
            except UploadError as exc:
                await queue.put(("error", {"status": exc.status_code, "detail": str(exc)}))
            except (ValidationError, ValueError) as exc:
                await queue.put(("error", {"status": 422, "detail": str(exc)[:500]}))
            except Exception:  # noqa: BLE001 - reported to the client, logged with the traceback
                log.exception("streamed diagnosis failed")
                await queue.put(("error", {"status": 500, "detail": "diagnosis failed"}))

        async def events() -> AsyncIterator[str]:
            # a closed connection does not cancel the run: it finishes and is stored as usual
            task = asyncio.create_task(run())
            running.add(task)
            task.add_done_callback(running.discard)
            while True:
                try:
                    kind, data = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield ": keep-alive\n\n"             # comment line: keeps proxies from timing out
                    continue
                yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
                if kind in ("result", "error"):
                    return

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @v1.get("/reports", response_model=list[IncidentReport])
    def list_reports(p: Principal = as_user, status: str | None = None,
                     limit: int = Query(100, ge=1, le=500)) -> list[dict[str, Any]]:
        return svc().store.list_reports(status=status, limit=limit)

    @v1.get("/reports/{report_id}", response_model=IncidentReport)
    def get_report(report_id: str, p: Principal = as_user) -> dict[str, Any]:
        return svc().get_report(report_id).model_dump(mode="json")

    @v1.post("/reports/{report_id}/approve", response_model=out.ReviewResult)
    def approve(report_id: str, body: ApproveRequest, p: Principal = as_reviewer) -> dict[str, Any]:
        """Confirm the agent's top suggested cause. Creates a trusted incident in the KB."""
        return svc().review(report_id, "approve", p.username, resolution=body.resolution, comment=body.comment,
                            downtime_min=body.downtime_min)

    @v1.post("/reports/{report_id}/edit", response_model=out.ReviewResult)
    def edit(report_id: str, body: EditRequest, p: Principal = as_reviewer) -> dict[str, Any]:
        """Confirm a cause chosen or corrected by the reviewer. Creates a trusted incident in the KB."""
        return svc().review(report_id, "edit", p.username, resolution=body.resolution, comment=body.comment,
                            downtime_min=body.downtime_min, confirmed_cause_id=body.confirmed_cause_id,
                            confirmed_cause=body.confirmed_cause)

    @v1.post("/reports/{report_id}/reject", response_model=out.ReviewResult)
    def reject(report_id: str, body: RejectRequest, p: Principal = as_reviewer) -> dict[str, Any]:
        """Reject the report. Nothing is added to the knowledge base."""
        return svc().review(report_id, "reject", p.username, comment=body.comment)

    @v1.get("/reports/{report_id}/feedback", response_model=list[out.FeedbackOut])
    def feedback(report_id: str, p: Principal = as_user) -> list[dict[str, Any]]:
        svc().get_report(report_id)
        return svc().store.list_feedback(report_id)

    @v1.get("/incidents", response_model=list[out.IncidentOut])
    def incidents(p: Principal = as_user, q: str | None = None, machine_id: str | None = None,
                  error_code: str | None = None, root_cause_id: str | None = None, category: str | None = None,
                  trusted: bool | None = None, limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return svc().store.list_incidents(q=q, machine_id=machine_id, error_code=error_code,
                                          root_cause_id=root_cause_id, category=category, trusted=trusted,
                                          limit=limit)

    @v1.get("/documents", response_model=list[out.DocumentOut])
    def documents(p: Principal = as_user, doc_type: str | None = None,
                  limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return svc().store.list_documents(doc_type=doc_type, limit=limit)

    @v1.get("/search", response_model=list[out.SearchHit])
    def search(p: Principal = as_user, q: str = Query(min_length=1, max_length=2000), k: int = Query(10, ge=1, le=50),
               doc_type: list[str] | None = Query(None),
               retriever: Literal["bm25", "vector", "hybrid"] = "hybrid") -> list[dict[str, Any]]:
        return svc().search_knowledge(q, k=k, doc_types=doc_type, retriever=retriever)

    @v1.get("/chunks/{chunk_id:path}", response_model=out.ChunkOut)
    def chunk(chunk_id: str, p: Principal = as_user) -> dict[str, Any]:
        """The KB chunk behind a citation (text, source, section, page)."""
        c = svc().index.get(chunk_id)
        if c is None:
            raise NotFoundError(f"chunk {chunk_id} not found")
        return {"chunk_id": c.chunk_id, "doc_type": c.doc_type, "citation": c.citation.model_dump(),
                "label": c.citation.label(), "text": c.text,
                "provenance": c.metadata.get("provenance"), "synthetic": True}

    @v1.get("/evaluations")
    def evaluations(p: Principal = as_user) -> list[dict[str, Any]]:
        """Logged evaluation runs from eval/results/ (the only source of reported numbers)."""
        from rootline.evaluation import list_results
        return list_results()

    @v1.get("/evaluations/suites")
    def evaluation_suites(p: Principal = as_user) -> list[dict[str, Any]]:
        """System-comparison runs written by `python -m eval.run` (eval/results/<timestamp>/)."""
        from rootline.benchmark.runner import list_suites
        return list_suites()

    @v1.get("/eval/runs", response_model=list[out.EvalRunSummary])
    def eval_runs(p: Principal = as_user) -> list[dict[str, Any]]:
        """Logged evaluation runs (eval/results/<suite>_<split>_<time>/), newest first."""
        from rootline.eval_results import list_runs
        return list_runs()

    @v1.get("/eval/runs/{name}", response_model=out.EvalRun)
    def eval_run(name: str, p: Principal = as_user) -> dict[str, Any]:
        """One logged run: its metrics.json as written by the evaluation (the UI computes no numbers)."""
        from rootline.eval_results import get_run
        try:
            return get_run(name)
        except KeyError:
            raise NotFoundError(f"evaluation run {name} not found") from None

    @v1.get("/runs", response_model=list[out.RunSummary])
    def runs(p: Principal = as_user, limit: int = Query(100, ge=1, le=500)) -> list[dict[str, Any]]:
        return svc().store.list_runs(limit=limit)

    @v1.get("/runs/{run_id}", response_model=out.RunDetail)
    def run(run_id: str, p: Principal = as_user) -> dict[str, Any]:
        return svc().store.get_run(run_id)

    @v1.get("/audit", response_model=list[out.AuditEntry])
    def audit(p: Principal = as_reviewer, entity_id: str | None = None,
              limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return svc().store.list_audit(entity_id=entity_id, limit=limit)

    @v1.post("/jobs", status_code=202)
    def create_job(body: JobRequest, p: Principal = as_reviewer) -> dict[str, Any]:
        """Queue an ingestion, indexing, training or evaluation job for the worker (reviewers only)."""
        from rootline import jobs

        job_id = (enqueue or jobs.enqueue)(body.kind, body.params, p.username, store=svc().store)
        return {"job_id": job_id, "kind": body.kind, "status": "queued"}

    @v1.get("/jobs/{job_id}")
    def get_job(job_id: str, p: Principal = as_reviewer) -> dict[str, Any]:
        from rootline import jobs

        try:
            return (job_status or jobs.job_status)(job_id)
        except KeyError:
            raise NotFoundError(f"job {job_id} not found") from None

    app.include_router(v1)
    return app


def __getattr__(name: str) -> Any:  # lazy `app` for `uvicorn rootline.api.app:app`
    if name == "app":
        configure_logging("api")
        return create_app()
    raise AttributeError(name)
