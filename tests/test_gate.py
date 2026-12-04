"""The CI eval gate: thresholds come from a logged dev run (C1, C3) and regressions fail the gate."""

from __future__ import annotations

import json

from eval.gate import THRESHOLDS, check, thresholds_from
from eval.suites.common import RESULTS_DIR


def test_thresholds_are_derived_from_a_logged_dev_gate_run():
    t = json.loads(THRESHOLDS.read_text())
    run = RESULTS_DIR / t["source_run"]
    config = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert config["suite"] == "gate" and config["split"] == "dev" == t["split"]
    assert thresholds_from(metrics["values"], run.name)["metrics"] == t["metrics"]      # nothing typed by hand


def test_regressions_and_missing_metrics_fail():
    t = {"metrics": {"d5.accuracy": {"min": 0.9}, "d5.unsupported_claim_rate": {"max": 0.1},
                     "d1.hybrid.recall@5": {"min": 0.95}}}
    ok = {"d5.accuracy": 0.9, "d5.unsupported_claim_rate": 0.1, "d1.hybrid.recall@5": 0.97}
    assert check(ok, t) == []
    assert check({**ok, "d5.accuracy": 0.8}, t) == ["d5.accuracy: 0.8000 < floor 0.9000"]
    assert check({**ok, "d5.unsupported_claim_rate": 0.2}, t) == ["d5.unsupported_claim_rate: 0.2000 > ceiling 0.1000"]
    assert check({**ok, "d1.hybrid.recall@5": None}, t) == ["d1.hybrid.recall@5: not measured"]
    assert check({k: v for k, v in ok.items() if k != "d5.accuracy"}, t) == ["d5.accuracy: not measured"]


def test_thresholds_apply_the_tolerance_in_the_safe_direction():
    out = thresholds_from({"d5.accuracy": 1.0, "d5.unsupported_claim_rate": 0.0, "d1.bm25.mrr@10": 0.9136}, "r")
    assert out["metrics"] == {"d5.accuracy": {"min": 0.9}, "d5.unsupported_claim_rate": {"max": 0.1},
                              "d1.bm25.mrr@10": {"min": 0.8936}}
