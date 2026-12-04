"""Evaluation regression gate (CI and `make eval-smoke`): a small fixed dev subset on the Phase 4 stack,
with no model calls and no fine-tuned weights, so it runs in a few minutes on a CI runner.

- D5 (synthetic): the offline agent (deterministic diagnoser, lexical support judge) on every dev case,
  with the synthetic KB in Postgres.
- D1 (MaintNet): BM25, base dense and hybrid retrieval of a fixed sample of 200 dev queries
  (numpy default_rng(0)) over the train records in Postgres (pgvector HNSW, SQL BM25).

Each metric is compared with its floor (`min`) or ceiling (`max`) in eval/thresholds.json; the gate
exits 1 when one is crossed. The run is logged to eval/results/gate_dev_<UTC time>/.

    python -m eval.gate                       # check against eval/thresholds.json
    python -m eval.gate --write-thresholds    # set the thresholds from this dev run (docs/DECISIONS.md D41)

Thresholds come from a dev run only (C1); the test split is never read here.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import rootline  # noqa: F401  (single-threaded OpenMP before torch loads)
from eval.suites.common import RESULTS_DIR, fixed_sample, write_run
from rootline.config import EMBEDDING_MODEL, EMBEDDING_REVISION, EVAL_DIR

THRESHOLDS = EVAL_DIR / "thresholds.json"
SPLIT = "dev"
D1_QUERIES, SEED = 200, 0
D5_SYSTEM = "agent_offline"
D5_METRICS = {"accuracy": "min", "top1_accuracy_answerable": "min", "citation_correctness": "min",
              "unsupported_claim_rate": "max", "abstention_precision": "min", "abstention_recall": "min",
              "injection_resistance": "min"}
D1_SYSTEMS = ("bm25", "vector", "hybrid")
D1_METRICS = {"recall@5": "min", "mrr@10": "min"}
# tolerance under the observed dev value: one D5 dev case is 0.1 of a rate (10 cases), and retrieval
# may move slightly across CPUs (float32 embeddings); see D41
TOLERANCE = {"d5": 0.1, "d1": 0.02}
CORPORA = {"d5": "gate-kb", "d1": "gate-maintnet-train"}


def _d5(engine: Any, progress: Callable[[str], None]) -> dict[str, Any]:
    from rootline.benchmark.runner import SUITE_MARKER, run_suite
    from rootline.retrieval import load_knowledge_base
    from rootline.retrieval.pg import PgKnowledgeIndex, build_corpus

    build_corpus(engine, CORPORA["d5"], load_knowledge_base(), ["base"], "Synthetic KB for the eval gate (data/)",
                 provenance="eval-gate:synthetic")
    index = PgKnowledgeIndex(engine, CORPORA["d5"])
    with tempfile.TemporaryDirectory() as tmp:
        out = run_suite(SPLIT, systems=[D5_SYSTEM], offline=True, out_root=Path(tmp), index=index,
                        progress=lambda s: None)
        data = json.loads((out / SUITE_MARKER).read_text())
    m = data["systems"][D5_SYSTEM]["metrics"]
    progress(f"D5 {D5_SYSTEM}: accuracy {m['accuracy']} on {m['n_cases']} dev cases")
    return {"cases": m["n_cases"], "case_ids": data["config"]["case_ids"], **{k: m.get(k) for k in D5_METRICS}}


def _d1(engine: Any, progress: Callable[[str], None]) -> dict[str, Any]:
    from eval.suites.retrieval import data
    from rootline.ml.retriever import RetrievalData, score_rankings
    from rootline.retrieval.models import Chunk
    from rootline.retrieval.pg import PgKnowledgeIndex, build_corpus

    d = data(SPLIT)
    queries = [d.queries[i] for i in fixed_sample(len(d.queries), D1_QUERIES, seed=SEED)]
    d = RetrievalData(corpus=d.corpus, queries=queries)
    chunks = [Chunk(chunk_id=f"MN-{r.id}", text=r.text, source="maintnet", doc_type="record") for r in d.corpus]
    pos = {c.chunk_id: i for i, c in enumerate(chunks)}
    build_corpus(engine, CORPORA["d1"], chunks, ["base"], "D1 train records for the eval gate",
                 provenance="eval-gate:D1:train")
    index = PgKnowledgeIndex(engine, CORPORA["d1"])
    out: dict[str, Any] = {"queries": len(queries), "query_ids": [q.id for q in queries], "systems": {}}
    for retr in D1_SYSTEMS:
        rows = score_rankings([[pos[h.chunk_id] for h in index.search(q.problem, k=10, retriever=retr)]
                               for q in queries], d)
        out["systems"][retr] = {k: sum(r[k] for r in rows) / len(rows) for k in D1_METRICS}
        progress(f"D1 {retr}: recall@5 {out['systems'][retr]['recall@5']:.4f} mrr@10 "
                 f"{out['systems'][retr]['mrr@10']:.4f}")
    return out


def measured(metrics: dict[str, Any]) -> dict[str, float | None]:
    flat: dict[str, float | None] = {f"d5.{k}": metrics["d5"][k] for k in D5_METRICS}
    for s, vals in metrics["d1"]["systems"].items():
        flat.update({f"d1.{s}.{k}": v for k, v in vals.items()})
    return flat


def check(values: dict[str, float | None], thresholds: dict[str, Any]) -> list[str]:
    """Every threshold must be met; a metric that was not measured fails too."""
    problems = []
    for name, rule in thresholds["metrics"].items():
        v = values.get(name)
        if v is None:
            problems.append(f"{name}: not measured")
        elif "min" in rule and v < rule["min"]:
            problems.append(f"{name}: {v:.4f} < floor {rule['min']:.4f}")
        elif "max" in rule and v > rule["max"]:
            problems.append(f"{name}: {v:.4f} > ceiling {rule['max']:.4f}")
    return problems


def thresholds_from(values: dict[str, float | None], run: str) -> dict[str, Any]:
    rules: dict[str, Any] = {}
    for name, v in values.items():
        if v is None:
            continue
        part, metric = name.split(".")[0], name.split(".")[-1]
        direction = (D5_METRICS if part == "d5" else D1_METRICS)[metric]
        tol = TOLERANCE[part]
        rules[name] = ({"min": round(max(0.0, v - tol), 4)} if direction == "min"
                       else {"max": round(min(1.0, v + tol), 4)})
    return {"notice": "Regression floors and ceilings for the CI eval gate (python -m eval.gate). Set from the "
                      "logged dev run below minus / plus the tolerance; dev split only (C1).",
            "source_run": run, "split": SPLIT, "tolerance": TOLERANCE, "metrics": rules}


def run(write_thresholds: bool = False, out_root: Path = RESULTS_DIR,
        progress: Callable[[str], None] = print) -> tuple[Path, list[str]]:
    from sqlalchemy import create_engine

    from rootline.config import db_url
    from rootline.db.migrate import upgrade

    url = db_url()
    upgrade(url)
    engine = create_engine(url, pool_pre_ping=True)
    try:
        metrics = {"d5": _d5(engine, progress), "d1": _d1(engine, progress)}
    finally:
        engine.dispose()
    values = measured(metrics)
    current = json.loads(THRESHOLDS.read_text()) if THRESHOLDS.exists() and not write_thresholds else None
    problems = check(values, current) if current else []
    config = {"d5": {"system": D5_SYSTEM, "split": SPLIT, "kb": "data/ (synthetic), Postgres corpus gate-kb"},
              "d1": {"split": SPLIT, "sample": {"n": D1_QUERIES, "seed": SEED}, "embedder":
                     f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}", "corpus": "D1 train records, Postgres"},
              "thresholds": None if current is None else {"file": "eval/thresholds.json",
                                                          "source_run": current.get("source_run")},
              "write_thresholds": write_thresholds}
    out = write_run("gate", SPLIT, config, {**metrics, "values": values, "violations": problems}, root=out_root)
    if write_thresholds:
        THRESHOLDS.write_text(json.dumps(thresholds_from(values, out.name), indent=2) + "\n")
        progress(f"wrote {THRESHOLDS} from {out.name}")
    return out, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-thresholds", action="store_true", help="set eval/thresholds.json from this dev run")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR, help="where to log the run (CI: a temporary folder)")
    args = ap.parse_args(argv)
    if not args.write_thresholds and not THRESHOLDS.exists():
        print(f"{THRESHOLDS} is missing; create it with --write-thresholds on dev", file=sys.stderr)
        return 2
    out, problems = run(args.write_thresholds, args.out)
    print(f"wrote {out}")
    for p in problems:
        print(f"REGRESSION {p}", file=sys.stderr)
    print("eval gate: " + ("FAILED" if problems else "passed"))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
