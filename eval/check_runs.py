"""Behaviour check: does a re-run agree with a reference run within the reference's 95% intervals?

    python -m eval.check_runs eval/results/<reference> eval/results/<re-run> [--out comparison.json]

For every metric that carries a bootstrap interval (`{"value", "ci_low", "ci_high"}`) in both runs, the
re-run's value is checked against the reference interval. Per item, outputs are compared on the ids
both runs share: for the task suites each system's answer, correctness, citations and unsupported-claim
flag (with correct and unsupported counts on the shared ids, so a subsample is compared like for
like), for retrieval each query's per-system scores, for the log suite the set of misclassified
sessions. Model calls served
from the response cache are counted, so a differing item can be traced to a changed prompt.

Nothing is tuned here: both runs are read from eval/results/ as logged (C3).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

EPS = 1e-9
# an item is identical when all of these agree (answer, correctness, citations, unsupported claim, abstention)
ITEM_FIELDS = ("answer", "correct", "answered", "cited", "cited_relevant", "unsupported")


def _intervals(node: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], dict[str, float]]]:
    if isinstance(node, dict):
        if {"value", "ci_low", "ci_high"} <= node.keys():
            yield path, node
            return
        for k, v in node.items():
            if k != "items":                       # per-item lists are compared below, not as metrics
                yield from _intervals(v, (*path, str(k)))


def _get(node: Any, path: tuple[str, ...]) -> Any:
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def metric_check(ref: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for path, r in _intervals(ref):
        n = _get(new, path)
        if not isinstance(n, dict) or n.get("value") is None or r.get("value") is None:
            continue
        lo, hi = r["ci_low"], r["ci_high"]
        inside = lo is None or hi is None or (lo - EPS <= n["value"] <= hi + EPS)
        rows.append({"metric": ".".join(path), "reference": r["value"], "reference_ci": [lo, hi],
                     "rerun": n["value"], "rerun_ci": [n.get("ci_low"), n.get("ci_high")],
                     "rerun_n": n.get("n"), "inside_reference_ci": inside})
    return rows


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _task_items(ref_dir: Path, new_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in sorted((new_dir / "outputs").glob("*.jsonl")):
        rf = ref_dir / "outputs" / f.name
        if not rf.exists():
            continue
        new_rows = {str(r["id"]): r for r in _jsonl(f)}
        ref_rows = {str(r["id"]): r for r in _jsonl(rf) if str(r["id"]) in new_rows}
        shared = sorted(ref_rows)
        changed = [i for i in shared if any(ref_rows[i].get(k) != new_rows[i].get(k) for k in ITEM_FIELDS)]
        calls = sum(int(new_rows[i].get("llm_calls") or 0) for i in shared)
        cached = sum(int(new_rows[i].get("cached_calls") or 0) for i in shared)
        uncached_items = [i for i in shared if int(new_rows[i].get("llm_calls") or 0)
                          > int(new_rows[i].get("cached_calls") or 0)]
        retrieval_changed = [i for i in shared if ref_rows[i].get("retrieved") != new_rows[i].get("retrieved")]
        out[f.stem] = {
            "shared_items": len(shared),
            "reference_correct": sum(bool(ref_rows[i].get("correct")) for i in shared),
            "rerun_correct": sum(bool(new_rows[i].get("correct")) for i in shared),
            "reference_unsupported": sum(bool(ref_rows[i].get("unsupported")) for i in shared),
            "rerun_unsupported": sum(bool(new_rows[i].get("unsupported")) for i in shared),
            "identical_items": len(shared) - len(changed),
            "changed_items": [{"id": i, "fields": [k for k in ITEM_FIELDS if ref_rows[i].get(k) != new_rows[i].get(k)],
                               "reference": ref_rows[i].get("answer"), "rerun": new_rows[i].get("answer"),
                               "retrieved_changed": i in retrieval_changed,
                               "uncached_calls": int(new_rows[i].get("llm_calls") or 0)
                               - int(new_rows[i].get("cached_calls") or 0)} for i in changed],
            "items_with_changed_retrieval": len(retrieval_changed),
            "rerun_llm_calls": calls, "rerun_cached_calls": cached,
            "items_with_uncached_calls": len(uncached_items),
        }
    return out


def _retrieval_items(ref_dir: Path, new_dir: Path) -> dict[str, Any]:
    ref = {str(r["id"]): r for r in _jsonl(ref_dir / "outputs" / "queries.jsonl")}
    new = {str(r["id"]): r for r in _jsonl(new_dir / "outputs" / "queries.jsonl")}
    shared = sorted(ref.keys() & new.keys())
    fields = sorted({k for r in new.values() for k in r if k.endswith(("_mrr@10", "_recall@5"))} &
                    {k for r in ref.values() for k in r})
    systems = sorted({f.rsplit("_", 1)[0] for f in fields})
    out: dict[str, Any] = {"shared_queries": len(shared)}
    for s in systems:
        fs = [f for f in fields if f.startswith(s + "_")]
        diff = [i for i in shared if any(abs(float(ref[i][f]) - float(new[i][f])) > EPS for f in fs)]
        out[s] = {"queries_with_different_scores": len(diff), "ids": diff[:20]}
    return out


def _logs_items(ref_dir: Path, new_dir: Path) -> dict[str, Any]:
    def errors(d: Path) -> set[tuple[str, str]]:
        return {(r["model"], r["session"]) for r in _jsonl(d / "outputs" / "errors.jsonl")}
    r, n = errors(ref_dir), errors(new_dir)
    return {"reference_errors": len(r), "rerun_errors": len(n), "only_reference": len(r - n), "only_rerun": len(n - r)}


def compare(ref_dir: Path, new_dir: Path) -> dict[str, Any]:
    ref_m = json.loads((ref_dir / "metrics.json").read_text())
    new_m = json.loads((new_dir / "metrics.json").read_text())
    suite = new_m.get("suite") or json.loads((new_dir / "config.json").read_text()).get("suite")
    metrics = metric_check(ref_m, new_m)
    if suite == "retrieval":
        items: dict[str, Any] = _retrieval_items(ref_dir, new_dir)
    elif suite == "logs":
        items = _logs_items(ref_dir, new_dir)
    else:
        items = _task_items(ref_dir, new_dir)
    return {"reference": ref_dir.name, "rerun": new_dir.name, "suite": suite,
            "metrics_checked": len(metrics), "metrics_outside_reference_ci": [m for m in metrics
                                                                             if not m["inside_reference_ci"]],
            "metrics": metrics, "items": items}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path)
    ap.add_argument("rerun", type=Path)
    ap.add_argument("--out", type=Path, help="write the comparison as JSON")
    args = ap.parse_args(argv)
    out = compare(args.reference, args.rerun)
    if args.out:
        args.out.write_text(json.dumps(out, indent=2) + "\n")
    outside = out["metrics_outside_reference_ci"]
    print(f"{out['suite']}: {out['metrics_checked'] - len(outside)}/{out['metrics_checked']} metrics inside the "
          f"reference 95% CI")
    for m in outside:
        print(f"  OUTSIDE {m['metric']}: {m['rerun']:.4f} vs {m['reference']:.4f} "
              f"[{m['reference_ci'][0]:.4f}, {m['reference_ci'][1]:.4f}]")
    print(json.dumps(out["items"], indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
