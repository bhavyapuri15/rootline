"""Execution trace: every node, tool call, retrieval, verification result, retry and latency.

Each `span` is also an OpenTelemetry span (`<kind>:<name>`, attributes from its scalar details; see
rootline/observability.py), so the same structure appears in Jaeger when tracing is enabled."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from rootline.observability import span_attributes, tracer


class TraceEvent(BaseModel):
    seq: int
    ts: str
    kind: str                     # node | tool | llm | verify | retry | decision
    name: str
    latency_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


# live progress (server-sent events): a callback that sees every event as it is recorded, in the
# context that runs the agent (LangGraph copies the context into its worker threads)
_LISTENER: ContextVar[Callable[[str, TraceEvent], None] | None] = ContextVar("rootline_trace_listener", default=None)


@contextmanager
def trace_listener(callback: Callable[[str, TraceEvent], None]) -> Iterator[None]:
    """Call `callback(run_id, event)` for every trace event recorded inside the block."""
    token = _LISTENER.set(callback)
    try:
        yield
    finally:
        _LISTENER.reset(token)


class Trace:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.events: list[TraceEvent] = []
        self._t0 = time.perf_counter()
        self._in_span = False

    def log(self, kind: str, name: str, latency_ms: float = 0.0, **data: Any) -> TraceEvent:
        ev = TraceEvent(seq=len(self.events) + 1, ts=datetime.now(UTC).isoformat(), kind=kind,
                        name=name, latency_ms=round(latency_ms, 3), data=data)
        self.events.append(ev)
        if not self._in_span:      # a point event: attach it to the current OpenTelemetry span
            trace.get_current_span().add_event(f"{kind}:{name}", span_attributes(data))
        listener = _LISTENER.get()
        if listener is not None:
            try:
                listener(self.run_id, ev)
            except Exception:      # progress reporting must never break a run
                pass
        return ev

    @contextmanager
    def span(self, kind: str, name: str, **data: Any) -> Iterator[dict[str, Any]]:
        """Time a block; the yielded dict can be filled with details recorded on exit."""
        details: dict[str, Any] = dict(data)
        start = time.perf_counter()
        with tracer().start_as_current_span(f"{kind}:{name}", attributes={"rootline.run_id": self.run_id,
                                                                          "rootline.kind": kind}) as otel:
            try:
                yield details
            except Exception as exc:
                details["error"] = f"{type(exc).__name__}: {exc}"[:300]
                otel.set_status(Status(StatusCode.ERROR, details["error"]))
                raise
            finally:
                otel.set_attributes(span_attributes(details))
                self._in_span = True
                try:
                    self.log(kind, name, (time.perf_counter() - start) * 1000, **details)
                finally:
                    self._in_span = False

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def of_kind(self, kind: str) -> list[TraceEvent]:
        return [e for e in self.events if e.kind == kind]

    def to_list(self) -> list[dict[str, Any]]:
        return [e.model_dump() for e in self.events]
