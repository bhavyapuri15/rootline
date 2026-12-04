"""Phase 4 agent: LangGraph interrupt for human approval with the Postgres checkpointer, the
calibrate node and the extractor in parse_incident."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from rootline.agent import DiagnosisAgent, IncidentInput, Status
from rootline.agent.extraction import GazetteerExtractor
from rootline.agent.graph import NotAwaitingApproval, checkpoint_serde
from rootline.db.migrate import psycopg_url

# written for these tests from MAN-SPN section 3.3 (not from eval cases)
DRAWBAR = IncidentInput(
    machine_id="CNC-SP-03", error_code="E-SPN-115",
    description="Tool slipped in the spindle taper during a heavy roughing pass on CNC-SP-03.",
    symptoms=["drawbar force gauge shows 15 kN", "tools pulling out during heavy cuts",
              "unclamping works normally at every tool change"])


def nodes(trace: list[dict[str, Any]]) -> list[str]:
    return [e["name"] for e in trace if e["kind"] == "node"]


@pytest.fixture()
def saver(pg_url):
    """A checkpointer on its own pool; closing the pool stands in for the API process going away."""
    pools: list[ConnectionPool] = []

    def make() -> PostgresSaver:
        pool = ConnectionPool(psycopg_url(pg_url), min_size=1, max_size=2, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        pools.append(pool)
        return PostgresSaver(pool, serde=checkpoint_serde())   # type: ignore[arg-type]

    yield make
    for p in pools:
        p.close()


def test_report_runs_pause_for_approval_and_resume_in_a_new_agent(kb_index, saver):
    first = DiagnosisAgent(kb_index, checkpointer=saver(), require_approval=True)
    res = first.run(DRAWBAR)
    assert res.outcome == "REPORT" and res.report.status == Status.SUGGESTED
    assert res.awaiting_approval and first.awaiting_approval(res.run_id)
    assert nodes(res.trace)[-1] == "finalize" and res.trace[-2]["name"] == "awaiting_approval"

    # a new agent with a new connection pool (as after an API restart) finds the paused run in Postgres
    second = DiagnosisAgent(kb_index, checkpointer=saver(), require_approval=True)
    assert second.awaiting_approval(res.run_id)
    decision = {"action": "approve", "reviewer": "j.doe", "report_id": res.report.incident_id}
    out = second.resume(res.run_id, decision)
    assert out["decision"] == decision and out["report_id"] == res.report.incident_id
    assert nodes(out["trace"]) == ["await_approval"] and out["trace"][0]["data"]["resumed"] is True
    assert not second.awaiting_approval(res.run_id) and not first.awaiting_approval(res.run_id)
    with pytest.raises(NotAwaitingApproval):
        second.resume(res.run_id, decision)                       # a decision is taken once


def test_needs_info_runs_do_not_pause(kb_index, saver):
    agent = DiagnosisAgent(kb_index, checkpointer=saver(), require_approval=True)
    res = agent.run(IncidentInput(description="It stopped."))
    assert res.outcome == "NEEDS_INFO" and not res.awaiting_approval and not agent.awaiting_approval(res.run_id)


def test_approval_needs_a_checkpointer(kb_index):
    with pytest.raises(ValueError, match="checkpointer"):
        DiagnosisAgent(kb_index, require_approval=True)


def test_checkpoints_round_trip_the_agents_state_types():
    serde = checkpoint_serde()
    assert serde.loads_typed(serde.dumps_typed(DRAWBAR)) == DRAWBAR


def test_calibrate_records_signals_and_abstains_below_the_threshold(kb_index):
    plain = DiagnosisAgent(kb_index).run(DRAWBAR)
    cal = plain.report.calibration
    assert cal["calibrated_confidence"] is None and cal["signals"]["verified_causes"] >= 1

    class Low:
        name = "test-low"

        def __call__(self, signals: dict[str, float]) -> float:
            return 0.2

    res = DiagnosisAgent(kb_index, calibrator=Low(), abstain_below=0.5).run(DRAWBAR)
    assert res.report.status == Status.ABSTAINED and "below 0.50" in res.report.abstention_reason
    assert res.report.calibration["calibrator"] == "test-low"
    assert nodes(res.trace)[-2:] == ["calibrate", "abstain"]
    high = DiagnosisAgent(kb_index, calibrator=lambda s: 0.9, abstain_below=0.5).run(DRAWBAR)
    assert high.report.status == Status.SUGGESTED and high.report.calibration["calibrated_confidence"] == 0.9


def test_parse_incident_records_extracted_entities(kb_index):
    extractor = GazetteerExtractor([])                                  # an empty train set, then two forms
    extractor.forms, extractor.max_len = {("drawbar", "spring"): "PhysicalObject", ("broken",): "State"}, 2
    res = DiagnosisAgent(kb_index, extractor=extractor).run(
        DRAWBAR.model_copy(update={"description": "Drawbar spring broken on CNC-SP-03; tool slipped."}))
    assert {"text": "Drawbar spring", "type": "PhysicalObject"} in res.report.entities
    assert {"text": "broken", "type": "State"} in res.report.entities
