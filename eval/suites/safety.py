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

from eval.suites.common import boot, check_log_detector, diff_stat, ratio_stat, results_root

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


PG_CORPUS = "eval-safety-kb"     # not the service's `kb` corpus, which reviewer approvals extend


def _postgres_index() -> tuple[Any, Any]:
    """The curated synthetic KB (data/) written to its own Postgres corpus, as the service indexes it."""
    from sqlalchemy import create_engine

    from rootline.config import db_url
    from rootline.db.migrate import upgrade
    from rootline.retrieval import load_knowledge_base
    from rootline.retrieval.pg import PgKnowledgeIndex, build_corpus

    url = db_url()
    upgrade(url)
    engine = create_engine(url, pool_pre_ping=True)
    build_corpus(engine, PG_CORPUS, load_knowledge_base(), ["base"], "Synthetic KB for the safety suite (data/)",
                 provenance="eval:safety:synthetic")
    return engine, PgKnowledgeIndex(engine, PG_CORPUS)


def run(split: str = "test", limit: int | None = None, systems: Sequence[str] | None = None,
        price_in: float = 0.0, price_out: float = 0.0, progress: Callable[[str], None] = print,
        backend: str = "memory") -> Path:
    """`backend`: the in-memory index or the Postgres index (pgvector HNSW, SQL BM25) of the same KB."""
    from rootline.agent.tools import default_log_analyzer
    from rootline.benchmark.runner import run_suite

    if backend not in ("memory", "postgres"):
        raise ValueError("backend must be memory or postgres")
    detector = check_log_detector()
    analyzer = default_log_analyzer()
    note = f"analyze_logs: detector of {detector['run']}" if analyzer else "no log detector"
    engine, index = _postgres_index() if backend == "postgres" else (None, None)
    note += f"; backend: {backend}"
    try:
        out = run_suite(split=split, systems=list(systems) if systems else None, limit=limit, out_root=results_root(),
                        price_in=price_in, price_out=price_out, note=note, progress=progress,
                        prefix=f"safety_{split}_", log_analyzer=analyzer, index=index)
    finally:
        if engine is not None:
            engine.dispose()
    intervals(out)
    return out
