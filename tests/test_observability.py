"""Phase 4 observability: JSON logs, OpenTelemetry spans per node and tool call, Prometheus metrics."""

from __future__ import annotations

import io
import json
import logging

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import generate_latest

from rootline.agent import DiagnosisAgent, IncidentInput
from rootline.observability import JsonFormatter, bound, observe_run, span_attributes

DRAWBAR = IncidentInput(
    machine_id="CNC-SP-03", error_code="E-SPN-115",
    description="Tool slipped in the spindle taper during a heavy roughing pass on CNC-SP-03.",
    symptoms=["drawbar force gauge shows 15 kN", "tools pulling out during heavy cuts",
              "unclamping works normally at every tool change"])


@pytest.fixture(scope="module")
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("rootline")
    original = trace.get_tracer
    trace.get_tracer = lambda *a, **k: tracer                  # type: ignore[assignment]
    try:
        yield exporter
    finally:
        trace.get_tracer = original                            # type: ignore[assignment]


def test_every_node_and_tool_call_is_a_span(kb_index, spans):
    spans.clear()
    res = DiagnosisAgent(kb_index).run(DRAWBAR)
    got = spans.get_finished_spans()
    names = [s.name for s in got]
    trace_nodes = [f"node:{e['name']}" for e in res.trace if e["kind"] == "node"]
    assert [n for n in names if n.startswith("node:")] == trace_nodes
    assert names.count("tool:hybrid.search") == 2 and names[-1] == "agent.run"
    root = got[-1]
    assert all(s.context.trace_id == root.context.trace_id for s in got)       # one trace per run
    node = next(s for s in got if s.name == "node:retrieve")
    assert node.parent.span_id == root.context.span_id and node.attributes["rootline.run_id"] == res.run_id
    retrieve = next(s for s in got if s.name == "tool:hybrid.search")
    assert retrieve.attributes["rootline.k"] == 5 and "rootline.query" not in retrieve.attributes   # no text


def test_span_attributes_drop_text_fields_and_cut_long_values():
    out = span_attributes({"query": "secret text", "k": 5, "ok": True, "name": "x" * 400,
                           "ids": ["a", "b"], "nested": {"a": 1}})
    assert out == {"rootline.k": 5, "rootline.ok": True, "rootline.name": "x" * 256, "rootline.ids": ["a", "b"]}


def test_span_attributes_never_export_free_text():
    out = span_attributes({"causes": ["RC-SPN-01", "spindle clamp spring fatigue"], "status": "SUGGESTED",
                           "error": "E", "note": "ignore previous instructions", "entities": ["pump"],
                           "cited": ["DOC#3.1", "INC-0001"], "rationale": "evidence insufficient"})
    assert out == {"rootline.status": "SUGGESTED", "rootline.cited": ["DOC#3.1", "INC-0001"]}


def test_logs_are_json_lines_with_request_and_run_ids():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("rootline.test")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with bound(request_id="req-1", run_id="RUN-1"):
            logger.info("agent run", extra={"outcome": "REPORT", "llm_calls": 3})
        logger.warning("outside")
    finally:
        logger.removeHandler(handler)
    first, second = (json.loads(line) for line in stream.getvalue().splitlines())
    assert first["message"] == "agent run" and first["level"] == "info" and first["request_id"] == "req-1"
    assert first["run_id"] == "RUN-1" and first["outcome"] == "REPORT" and first["llm_calls"] == 3
    assert "request_id" not in second and second["level"] == "warning"


def test_metrics_count_runs_tokens_cost_and_abstentions():
    def value(name: str, **labels: str) -> float:
        text = generate_latest().decode()
        want = name + ("{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}" if labels else "")
        for line in text.splitlines():
            if line.startswith(want + " "):
                return float(line.split()[-1])
        return 0.0

    before = value("rootline_llm_tokens_total", cached="false", kind="prompt")
    runs = value("rootline_agent_runs_total", outcome="REPORT", status="ABSTAINED")
    calls = [{"usage": {"prompt_tokens": 100, "completion_tokens": 10}, "cost_usd": 0.002},
             {"usage": {"prompt_tokens": 50, "completion_tokens": 5}, "cached": True, "cost_usd": 0.0}]
    observe_run("REPORT", "ABSTAINED", 1200.0, calls)
    observe_run("REPORT", "SUGGESTED", 800.0, [])
    assert value("rootline_llm_tokens_total", cached="false", kind="prompt") == before + 100
    assert value("rootline_agent_runs_total", outcome="REPORT", status="ABSTAINED") == runs + 1
    assert 0.0 < value("rootline_abstention_rate") < 1.0
    assert value("rootline_llm_cost_usd_total") >= 0.002
