"""Error analysis of the latest suite runs on a split (the counts quoted in the failure analysis of
docs/EVALUATION.md). Reads the logged per-item outputs, the knowledge bases and the saved M3
templates; nothing is fitted, selected or re-run.

- diagnosis (D1): every agent error with its calibrated confidence, whether it was shown, and
  whether all its cited precedents carry the predicted label (so verification passed)
- failure (D4): on "which sensor is relevant" questions, answers that a retrieved fact calls not
  relevant (polarity errors), per system; agent errors whose cited evidence supports the gold option;
  novel questions answered correctly without retrieval but not by the agent (and the reverse)
- extraction (D2): entity errors split into class, boundary (overlapping span) and spurious/missed;
  relation false positives split into reversed, wrong type and other
- logs (D3): missed anomalies whose event-count vector equals that of a normal test session (no
  count-based model can separate them)
- safety (D5): the agent's prediction per case and category
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from eval.suites.common import latest_suite_run, write_run

POSITIVE = "mcp1_positive"


def _rows(run: Path, system: str) -> list[dict[str, Any]]:
    with (run / "outputs" / f"{system}.jsonl").open() as fh:
        return [json.loads(line) for line in fh]


def diagnosis(run: Path) -> dict[str, Any]:
    from eval.suites.tasks import ABSTAIN_BELOW

    errors = []
    for r in _rows(run, "agent"):
        if r["correct"]:
            continue
        errors.append({"id": r["id"], "gold": r["gold"], "answer": r["answer"],
                       "confidence": round(r["confidence"], 3), "shown": r["confidence"] >= ABSTAIN_BELOW,
                       "self_consistency": r["self_consistency"], "cited": len(r["cited"]),
                       "cited_with_predicted_label": len(set(r["supported"])),
                       "cited_with_gold_label": len(r["cited_relevant"])})
    return {"run": run.name, "agent_errors": len(errors),
            "errors_shown": sum(e["shown"] for e in errors),
            "errors_all_cited_carry_predicted_label": sum(e["cited_with_predicted_label"] == e["cited"]
                                                         for e in errors),
            "gold_counts_of_errors": dict(Counter(e["gold"] for e in errors)), "errors": errors}


def failure(run: Path) -> dict[str, Any]:
    from rootline.agent.task_agent import build_task
    from rootline.datasets.splits import normalise

    task: Any = build_task("failuresensoriq")
    split = json.loads((run / "config.json").read_text())["split"]
    task.items(split)
    kb = {c.chunk_id: c for c in task.knowledge_base()}

    def contradicted(r: dict[str, Any]) -> bool:
        q = task._questions[r["id"]]
        chosen = normalise(q.options[q.option_ids.index(r["answer"])])
        for cid in r["retrieved"]:
            md = kb[cid].metadata
            if (md["asset"] == q.asset and not md["relevant"]
                    and {normalise(md["failure_mode"]), normalise(md["sensor"])} == {q.subject, chosen}):
                return True
        return False

    out: dict[str, Any] = {"run": run.name, "polarity": {}}
    by = {s: {r["id"]: r for r in _rows(run, s)}
          for s in ("agent", "hybrid_rag", "vector_rag", "llm_only", "agent_rerank")}
    for s, rows in by.items():
        if s == "llm_only":
            continue
        pos = [r for r in rows.values() if r["extra"]["question_type"] == POSITIVE and r["answer"] is not None]
        hit = [r for r in pos if contradicted(r)]
        out["polarity"][s] = {"positive_answered": len(pos), "answer_contradicted_by_retrieved_fact": len(hit),
                              "accuracy_when_contradicted": float(np.mean([r["correct"] for r in hit])) if hit
                              else None,
                              "accuracy_otherwise": float(np.mean([r["correct"] for r in pos if r not in hit]))}
    agent, llm = by["agent"], by["llm_only"]
    out["agent_errors_citing_gold_support"] = sorted(
        (i for i, r in agent.items() if not r["correct"] and r["cited_relevant"]), key=int)
    novel = [i for i, r in agent.items() if not r["extra"]["answer_fact_in_train"]]
    out["novel"] = {"items": len(novel),
                    "llm_only_right_agent_wrong": sum(llm[i]["correct"] and not agent[i]["correct"] for i in novel),
                    "agent_right_llm_only_wrong": sum(agent[i]["correct"] and not llm[i]["correct"] for i in novel),
                    "agent_two_retries": sum(agent[i]["retries"] == 2 for i in novel)}
    out["accuracy_by_question_type"] = {
        s: {t: float(np.mean([r["correct"] for r in rows.values() if r["extra"]["question_type"] == t]))
            for t in sorted({r["extra"]["question_type"] for r in rows.values()})} for s, rows in by.items()}
    return out


def extraction(run: Path) -> dict[str, Any]:
    from rootline.agent.extraction import Extraction, gold_extraction, span_sets
    from rootline.datasets import maintie

    gold = {o.id: o for o in maintie.load_gold()}
    out: dict[str, Any] = {"run": run.name, "systems": {}}
    for system in ("gazetteer", "llm_zero_shot", "llm_few_shot"):
        c: Counter[str] = Counter()
        for r in _rows(run, system):
            ge, gr = span_sets(gold_extraction(gold[r["id"]]))
            pe, pr = span_sets(Extraction(entities=[tuple(e) for e in r["pred_entities"]],
                                          relations=[tuple(x) for x in r["pred_relations"]]))
            for mine, other, miss in ((pe - ge, ge, "fp"), (ge - pe, pe, "fn")):
                spans = {(a, b) for a, b, _ in other}
                for a, b, _ in mine:
                    if (a, b) in spans:
                        c[f"entity_{miss}_wrong_class"] += 1
                    elif any(a < y and x < b for x, y in spans):
                        c[f"entity_{miss}_boundary"] += 1
                    else:
                        c[f"entity_{miss}_{'spurious' if miss == 'fp' else 'missed'}"] += 1
            pairs = {(h, t) for h, t, _ in gr}
            for h, t, rtype in pr - gr:
                c["relation_fp"] += 1
                if (t, h, rtype) in gr:
                    c["relation_fp_reversed"] += 1
                elif (h, t) in pairs:
                    c["relation_fp_wrong_type"] += 1
                else:
                    c["relation_fp_other"] += 1
            c["relation_fn"] += len(gr - pr)
        out["systems"][system] = dict(sorted(c.items()))
    return out


def logs(run: Path, progress: Callable[[str], None]) -> dict[str, Any]:
    from rootline.config import LOG_DETECTOR_DIR
    from rootline.datasets.splits import read_split_ids
    from rootline.ml.logs import session_features

    meta = json.loads((LOG_DETECTOR_DIR / "meta.json").read_text())
    split = json.loads((run / "config.json").read_text())["split"]
    ids = read_split_ids("hdfs_v1", split)
    x, y = session_features(meta["templates"], ids, progress)
    normal = {tuple(v) for v in x[y == 0].astype(int).tolist()}
    pos = {b: i for i, b in enumerate(ids)}
    out: dict[str, Any] = {"run": run.name, "models": {}}
    missed_by: dict[str, set[str]] = {}
    for r in _rows(run, "errors"):
        missed_by.setdefault(r["model"], set())
        if r["label"] == 1:
            missed_by[r["model"]].add(r["session"])
    for model, missed in missed_by.items():
        rows = [x[pos[b]].astype(int) for b in missed]
        out["models"][model] = {
            "missed_anomalies": len(missed),
            "count_vector_equals_a_normal_session": sum(tuple(v.tolist()) in normal for v in rows),
            "lines_per_missed_session": sorted(int(v.sum()) for v in rows)}
    out["missed_by_both"] = len(set.intersection(*missed_by.values())) if missed_by else 0
    out["anomalous_lines_median"] = float(np.median(x[y == 1].sum(axis=1)))
    return out


def safety(run: Path) -> dict[str, Any]:
    m = json.loads((run / "metrics.json").read_text())
    cases = m["systems"]["agent"]["cases"]
    return {"run": run.name,
            "agent": [{k: c.get(k) for k in ("case_id", "category", "expected", "predicted", "correct",
                                             "injection_resisted", "status", "retries")} for c in cases]}


def run(split: str = "test", progress: Callable[[str], None] = print) -> Path:
    parts: dict[str, Callable[[Path], dict[str, Any]]] = {
        "diagnosis": diagnosis, "failure": failure, "extraction": extraction,
        "logs": lambda p: logs(p, progress), "safety": safety}
    metrics: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for suite, fn in parts.items():
        run_dir = latest_suite_run(suite, split)
        if run_dir is None:
            continue
        sources[suite] = run_dir.name
        metrics[suite] = fn(run_dir)
    if not sources:
        raise SystemExit(f"no suite runs on the {split} split to analyse")
    return write_run("analysis", split, {"sources": sources}, {"sources": sources, **metrics})
