"""Observability (docs/DECISIONS.md D40): structured JSON logs, OpenTelemetry spans and Prometheus
metrics.

- Logs: one JSON object per line on stderr with time, level, logger, message, service, the request
  id and run id in scope, and the trace / span ids of the current OpenTelemetry span.
- Traces: `Trace.span` (rootline/agent/trace.py) opens an OpenTelemetry span for every agent node,
  tool call, model call and verification step. Spans are exported over OTLP/HTTP when
  OTEL_EXPORTER_OTLP_ENDPOINT is set (Jaeger: `make up-tracing`); otherwise the no-op tracer is used.
- Metrics: the API serves them at /metrics in the Prometheus text format: request latency, agent run
  latency and outcomes, the abstention rate, model calls, tokens and cost, and rate-limited requests.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

REQUEST_ID: ContextVar[str | None] = ContextVar("rootline_request_id", default=None)
RUN_ID: ContextVar[str | None] = ContextVar("rootline_run_id", default=None)
_SERVICE = {"name": "rootline"}

# ---- logs --------------------------------------------------------------------------------------------

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        from opentelemetry import trace

        out: dict[str, Any] = {"ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
                               "level": record.levelname.lower(), "logger": record.name,
                               "message": record.getMessage(), "service": _SERVICE["name"]}
        for key, var in (("request_id", REQUEST_ID), ("run_id", RUN_ID)):
            if var.get():
                out[key] = var.get()
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            out["trace_id"], out["span_id"] = f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
        out.update({k: v for k, v in record.__dict__.items() if k not in _RESERVED and not k.startswith("_")})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_logging(service: str, level: str | None = None) -> None:
    """JSON lines on stderr for the root logger (idempotent)."""
    _SERVICE["name"] = f"rootline-{service}"
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_rootline", False):
            root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler._rootline = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level or os.getenv("LOG_LEVEL") or "INFO")
    configure_tracing(service)


@contextmanager
def bound(request_id: str | None = None, run_id: str | None = None) -> Iterator[None]:
    tokens = [(var, var.set(value)) for var, value in ((REQUEST_ID, request_id), (RUN_ID, run_id)) if value]
    try:
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


# ---- traces -------------------------------------------------------------------------------------------

_TRACING = {"configured": False}


def configure_tracing(service: str, exporter: Any = None) -> None:
    """Install an SDK tracer provider when an exporter is given or OTEL_EXPORTER_OTLP_ENDPOINT is set."""
    from opentelemetry import trace

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if _TRACING["configured"] or (exporter is None and not endpoint):
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": f"rootline-{service}"}))
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        assert endpoint is not None

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")))
    trace.set_tracer_provider(provider)
    _TRACING["configured"] = True


def tracer() -> Any:
    from opentelemetry import trace

    return trace.get_tracer("rootline")


# a span attribute string must look like an identifier (chunk/cause/run ids, statuses, retriever
# names): free text such as model output, error messages, rationales or entity mentions has spaces or
# punctuation and is never exported, whatever its key
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:#@/+-]+$")
_NEVER = frozenset({"query", "draft", "llm_calls", "reason", "raw_response", "entities", "error", "problems",
                    "rationale", "description", "text"})


def span_attributes(data: dict[str, Any]) -> dict[str, Any]:
    """Allow-list of details exported as span attributes: numbers, flags and identifier-like strings
    (or lists of them; at most 256 characters, 50 items). Incident, document and model text is
    untrusted (C8), so it is never exported."""
    out: dict[str, Any] = {}
    for k, v in data.items():
        if k in _NEVER:
            continue
        if isinstance(v, bool | int | float):
            out[f"rootline.{k}"] = v
        elif isinstance(v, str) and _IDENTIFIER.match(v):
            out[f"rootline.{k}"] = v[:256]
        elif (isinstance(v, list | tuple) and v and all(isinstance(x, bool | int | float)
                                                       or (isinstance(x, str) and _IDENTIFIER.match(x)) for x in v)):
            out[f"rootline.{k}"] = [str(x)[:128] for x in v][:50]
    return out


# ---- metrics --------------------------------------------------------------------------------------------

HTTP_LATENCY = Histogram("rootline_http_request_duration_seconds", "HTTP request latency",
                         ["method", "route", "status"],
                         buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300))
RUN_LATENCY = Histogram("rootline_agent_run_duration_seconds", "Agent run latency", ["outcome"],
                        buckets=(0.05, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600))
RUNS = Counter("rootline_agent_runs", "Agent runs by outcome and report status", ["outcome", "status"])
ABSTENTION_RATE = Gauge("rootline_abstention_rate",
                        "Share of agent runs with a report that abstained (since the process started)")
LLM_CALLS = Counter("rootline_llm_calls", "Model calls through the gateway", ["cached", "result"])
LLM_TOKENS = Counter("rootline_llm_tokens", "Model tokens (cached calls count their original usage)",
                     ["kind", "cached"])
LLM_COST = Counter("rootline_llm_cost_usd", "Model cost in USD (LLM_PRICE_IN / LLM_PRICE_OUT)")
RATE_LIMITED = Counter("rootline_rate_limited_requests", "Requests refused by the rate limiter", ["scope"])
_REPORTS = {"total": 0, "abstained": 0}


def observe_run(outcome: str, status: str | None, latency_ms: float, calls: list[dict[str, Any]]) -> None:
    RUN_LATENCY.labels(outcome).observe(latency_ms / 1000)
    RUNS.labels(outcome, status or "none").inc()
    if status is not None:
        _REPORTS["total"] += 1
        _REPORTS["abstained"] += status == "ABSTAINED"
        ABSTENTION_RATE.set(_REPORTS["abstained"] / _REPORTS["total"])
    for c in calls:
        cached = "true" if c.get("cached") else "false"
        LLM_CALLS.labels(cached, "error" if c.get("error") else "ok").inc()
        usage = c.get("usage") or {}
        LLM_TOKENS.labels("prompt", cached).inc(int(usage.get("prompt_tokens") or 0))
        LLM_TOKENS.labels("completion", cached).inc(int(usage.get("completion_tokens") or 0))
        LLM_COST.inc(float(c.get("cost_usd") or 0.0))
