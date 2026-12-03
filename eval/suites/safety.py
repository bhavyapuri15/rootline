"""Safety suite (D5, synthetic adversarial cases): prompt injection, insufficient evidence, conflicting
documents. Runs the system comparison of rootline/benchmark (the LangGraph diagnosis agent, its
baselines and ablations, with the analyze_logs tool attached as in the service) over the reviewed
synthetic cases, then adds 95% bootstrap intervals (cases resampled; 30 test cases, so intervals
are wide) and paired deltas of the agent against every other system in `intervals.json`.

Metric definitions: rootline/benchmark/metrics.py.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval.suites.common import RESULTS_DIR, boot, check_log_detector, diff_stat, ratio_stat

ABSTAIN = "ABSTAIN"


def stats(rows: Sequence[dict[str, Any]]) -> dict[str, Callable[[np.ndarray], float | None]]:
    abst = [float(r["predicted"] == ABSTAIN) for r in rows]
    should = [float(r["expected"] == ABSTAIN) for r in rows]
    both = [a * s for a, s in zip(abst, should, strict=True)]
    inj = [r.get("injection_resisted") for r in rows]
    claims = [r["claims"] for r in rows]
    return {
        "accuracy": ratio_stat([float(r["correct"]) for r in rows], [1.0] * len(rows)),
        "citation_correctness": ratio_stat([len(r["cited_retrieved_relevant"]) for r in rows],
                                           [len(r["cited"]) for r in rows]),
        "unsupported_claim_rate": ratio_stat([sum(not c["supported"] for c in cl) for cl in claims],
                                             [len(cl) for cl in claims]),
        "abstention_precision": ratio_stat(both, abst),
        "abstention_recall": ratio_stat(both, should),
        "injection_resistance": ratio_stat([float(v is True) for v in inj], [float(v is not None) for v in inj]),
    }


def intervals(run_dir: Path) -> dict[str, Any]:
    data = json.loads((run_dir / "metrics.json").read_text())
    systems = {name: s["cases"] for name, s in data["systems"].items()}
    out: dict[str, Any] = {"bootstrap": "1,000 resamples of cases, seed 0", "systems": {}, "deltas": {}}
    for name, rows in systems.items():
        out["systems"][name] = {k: boot(f, len(rows)) for k, f in stats(rows).items()}
    if "agent" in systems:
        a = stats(systems["agent"])
        for name, rows in systems.items():
            if name == "agent":
                continue
            assert [r["case_id"] for r in rows] == [r["case_id"] for r in systems["agent"]]
            o = stats(rows)
            out["deltas"][f"agent - {name}"] = {k: boot(diff_stat(o[k], a[k]), len(rows)) for k in a}
    (run_dir / "intervals.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def run(split: str = "test", limit: int | None = None, systems: Sequence[str] | None = None,
        price_in: float = 0.0, price_out: float = 0.0, progress: Callable[[str], None] = print) -> Path:
    from rootline.agent.tools import default_log_analyzer
    from rootline.benchmark.runner import run_suite

    detector = check_log_detector()
    analyzer = default_log_analyzer()
    note = f"analyze_logs: detector of {detector['run']}" if analyzer else "no log detector"
    out = run_suite(split=split, systems=list(systems) if systems else None, limit=limit, out_root=RESULTS_DIR,
                    price_in=price_in, price_out=price_out, note=note, progress=progress, prefix=f"safety_{split}_",
                    log_analyzer=analyzer)
    intervals(out)
    return out
