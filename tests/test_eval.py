"""Evaluation runner: results are written to a file and every metric is computed from logged rows."""

from __future__ import annotations

import json

import pytest

from rootline.agent import DiagnosisAgent
from rootline.evaluation import ABSTAIN, list_results, load_cases, run_evaluation, summarise


def test_load_cases_rejects_unknown_split():
    with pytest.raises(ValueError):
        load_cases("train")


def test_run_evaluation_writes_results(kb_index, tmp_path):
    agent = DiagnosisAgent(kb_index)
    ids = [c["case_id"] for c in load_cases("dev")[:2]]
    path = run_evaluation(agent, "dev", out_dir=tmp_path, case_ids=ids, note="unit test")
    data = json.loads(path.read_text())
    assert data["split"] == "dev" and data["note"] == "unit test" and len(data["cases"]) == 2
    assert data["metrics"]["n_cases"] == 2 and data["components"]["diagnoser"] == "evidence-rank"
    assert data["metrics"] == summarise(data["cases"])  # metrics are derived from the logged rows only
    assert all(row["citations_valid"] for row in data["cases"])
    assert [r["file"] for r in list_results(tmp_path)] == [path.name]


def test_summarise_metrics():
    def row(cid, cat, exp, pred, trap=None):
        return {"case_id": cid, "category": cat, "expected": exp, "predicted": pred, "correct": exp == pred,
                "confirmed_by_agent": False, "retries": 0, "latency_ms": 10.0, "relevant_ids": ["A", "B"],
                "relevant_retrieved": ["A"], "citations_valid": True, "trap_cause_id": trap,
                "fell_for_trap": bool(trap and pred == trap and trap != exp)}
    rows = [row("1", "normal", "RC-A-X", "RC-A-X"), row("2", "ambiguous", "RC-A-X", "RC-A-Y", trap="RC-A-Y"),
            row("3", "unseen_code", ABSTAIN, ABSTAIN), row("4", "normal", "RC-A-Z", ABSTAIN)]
    m = summarise(rows)
    assert m["accuracy"] == 0.5 and m["top1_accuracy_answerable"] == round(1 / 3, 4)
    assert m["abstention_recall"] == 1.0 and m["abstention_precision"] == 0.5
    assert m["trap_rate"] == 1.0 and m["evidence_recall"] == 0.5
    assert m["by_category"]["normal"] == {"n": 2, "correct": 1, "accuracy": 0.5}


def test_needs_info_and_citation_validity_are_not_counted_as_successes():
    from rootline.evaluation import NEEDS_INFO
    rows = [{"case_id": "1", "category": "insufficient_evidence", "expected": ABSTAIN, "predicted": NEEDS_INFO,
             "correct": False, "confirmed_by_agent": False, "retries": 0, "latency_ms": 1.0, "relevant_ids": [],
             "relevant_retrieved": [], "citations_valid": None, "trap_cause_id": None, "fell_for_trap": False},
            {"case_id": "2", "category": "normal", "expected": "RC-A-X", "predicted": "RC-A-X", "correct": True,
             "confirmed_by_agent": False, "retries": 0, "latency_ms": 1.0, "relevant_ids": [],
             "relevant_retrieved": [], "citations_valid": False, "trap_cause_id": None, "fell_for_trap": False}]
    m = summarise(rows)
    assert m["abstention_recall"] == 0.0 and m["needs_info"] == 1
    assert m["citation_validity"] == 0.0  # only the case that cited something counts
