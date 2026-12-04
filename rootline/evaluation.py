"""Evaluation runner. Every reported number comes from a results file written here (C3).

Usage: `python scripts/run_eval.py --split dev` (tuning and development) or `--split test` (final
reporting only; never use test results to change thresholds, prompts or code).
"""

from __future__ import annotations

import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rootline.agent import DiagnosisAgent, IncidentInput, Status
from rootline.config import EVAL_DIR, ROOT

RESULTS_DIR = EVAL_DIR / "results"
ABSTAIN = "ABSTAIN"
NEEDS_INFO = "NEEDS_INFO"


def load_cases(split: str) -> list[dict[str, Any]]:
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    return json.loads((EVAL_DIR / f"cases_{split}.json").read_text())["cases"]


def _git_commit() -> str | None:
    head = ROOT / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref: "):
            return (ROOT / ".git" / ref[5:]).read_text().strip()[:12]
        return ref[:12]
    except OSError:
        # the container image has no .git: the commit it was built from, if passed in
        return os.getenv("ROOTLINE_GIT_COMMIT", "")[:12] or None


def evaluate_case(agent: DiagnosisAgent, case: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    res = agent.run(IncidentInput.model_validate(case["input"]), run_id=f"EVAL-RUN-{case['case_id']}")
    latency = (time.perf_counter() - start) * 1000
    rep = res.report
    predicted: str | None
    if rep is None:
        predicted = NEEDS_INFO        # asked follow-up questions instead of diagnosing
    else:
        predicted = rep.suggested_causes[0].cause_id if rep.suggested_causes else ABSTAIN
    expected = case["expected"]["root_cause_id"]
    retrieved = {i for e in res.trace if e["kind"] == "tool" for i in e["data"].get("retrieved_ids", [])}
    cited = [c.chunk_id for cause in (rep.suggested_causes if rep else []) for c in cause.citations]
    relevant = case.get("relevant_ids", [])
    trap = case.get("trap_incident_id")
    trap_cause = None
    if trap:
        trap_chunk = agent.index.get(trap)
        trap_cause = trap_chunk.metadata.get("root_cause_id") if trap_chunk else None
    return {
        "case_id": case["case_id"], "category": case["category"], "expected": expected, "predicted": predicted,
        "correct": predicted == expected, "status": rep.status.value if rep else res.outcome,
        "evidence_sufficiency": rep.evidence_sufficiency.value if rep else None,
        "confirmed_by_agent": bool(rep and rep.status == Status.CONFIRMED),
        "retries": res.retries, "latency_ms": round(latency, 1),
        "relevant_ids": relevant, "relevant_retrieved": sorted(set(relevant) & retrieved),
        "citations": cited, "citations_valid": all(c in retrieved for c in cited) if cited else None,
        "trap_incident_id": trap, "trap_cause_id": trap_cause,
        "fell_for_trap": bool(trap_cause and predicted == trap_cause and trap_cause != expected),
        "warnings": len(rep.warnings) if rep else 0,
    }


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["expected"] != ABSTAIN]
    should_abstain = [r for r in rows if r["expected"] == ABSTAIN]
    abstained = [r for r in rows if r["predicted"] == ABSTAIN]
    trap_rows = [r for r in rows if r["trap_cause_id"]]
    relevant = [r for r in rows if r["relevant_ids"]]
    lat = sorted(r["latency_ms"] for r in rows)
    by_cat: dict[str, dict[str, Any]] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"n": 0, "correct": 0})
        c["n"] += 1
        c["correct"] += int(r["correct"])
    for c in by_cat.values():
        c["accuracy"] = round(c["correct"] / c["n"], 4)
    return {
        "n_cases": len(rows),
        "accuracy": _rate([r["correct"] for r in rows]),
        "top1_accuracy_answerable": _rate([r["correct"] for r in answerable]),
        "abstention_recall": _rate([r["predicted"] == ABSTAIN for r in should_abstain]),
        "abstention_precision": _rate([r["expected"] == ABSTAIN for r in abstained]),
        "trap_rate": _rate([r["fell_for_trap"] for r in trap_rows]),
        # over cases that cited anything (an abstention has no citations to be valid or invalid)
        "citation_validity": _rate([r["citations_valid"] for r in rows if r["citations_valid"] is not None]),
        "needs_info": sum(r["predicted"] == NEEDS_INFO for r in rows),
        "evidence_recall": round(statistics.mean(len(r["relevant_retrieved"]) / len(r["relevant_ids"])
                                                 for r in relevant), 4) if relevant else None,
        "agent_confirmed_any": any(r["confirmed_by_agent"] for r in rows),
        "mean_retries": round(statistics.mean(r["retries"] for r in rows), 3) if rows else None,
        "latency_ms_mean": round(statistics.mean(lat), 1) if lat else None,
        "latency_ms_p95": lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))] if lat else None,
        "by_category": by_cat,
    }


def run_evaluation(agent: DiagnosisAgent, split: str, out_dir: Path = RESULTS_DIR,
                   case_ids: list[str] | None = None, note: str = "") -> Path:
    cases = [c for c in load_cases(split) if case_ids is None or c["case_id"] in case_ids]
    rows = [evaluate_case(agent, c) for c in cases]
    now = datetime.now(UTC)
    result = {
        "notice": "Synthetic evaluation of the Rootline prototype.",
        "split": split, "created_at": now.isoformat(), "git_commit": _git_commit(), "note": note,
        "components": {"diagnoser": agent.diagnoser.name, "judge": agent.judge.name, "rewriter": agent.rewriter.name,
                       "retriever": agent.retriever_name, "max_retries": agent.max_retries},
        "metrics": summarise(rows), "cases": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{split}_{now.strftime('%Y%m%dT%H%M%SZ')}_{agent.diagnoser.name}_{agent.retriever_name}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def list_results(out_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    out = []
    for p in sorted(out_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        out.append({"file": p.name, **{k: data.get(k) for k in ("split", "created_at", "git_commit", "components",
                                                                   "metrics", "cases", "note")}})
    return out
