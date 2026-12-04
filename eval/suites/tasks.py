"""Diagnosis (D1 issue type) and failure-reasoning (D4) suites: four systems and the agent ablations.

Systems (all use the same answer prompt and the same train-only knowledge base; temperature 0):
  llm_only     the model alone, no retrieval
  vector_rag   one pass: dense retrieval (k=5), one answer
  hybrid_rag   one pass: hybrid retrieval (BM25 + dense, RRF), one answer
  agent        hybrid retrieval -> answer -> deterministic verification -> up to 2 retries with wider
               retrieval -> 3 samples at temperature 0.7 -> calibrated confidence (M4, fitted on dev)
               -> abstain when the calibrated P(correct) is below 0.5

Ablations of the agent:
  M1   the other embedder (base instead of fine-tuned on D1; fine-tuned instead of base on D4)
  M2   the cross-encoder reranker after hybrid retrieval
  verification  without verification and retries the agent's answer is the hybrid_rag answer
               (identical request), so that system is the ablation
  M4   without calibration: the raw self-consistency share as confidence, no abstention
The M1/M2 ablations change retrieval only, so they are compared on answer-level metrics and run
without the sampling step (which happens after the answer and does not change it).

Per-item metrics: accuracy (answer == label; unparsable answers are wrong), citation correctness
(cited IDs that were retrieved and support the gold answer / all cited IDs), unsupported-claim
rate (answers none of whose cited IDs was retrieved and supports the answer / answers given).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from eval.suites.common import (
    boot,
    check_calibrator,
    check_retriever,
    cost_block,
    diff_stat,
    fixed_sample,
    llm_client,
    manifests,
    mean_stat,
    ratio_stat,
    stratified_sample,
    write_run,
)
from rootline.agent.task_agent import SAMPLE_TEMPERATURE, SAMPLES, Item, TaskAgent, build_task
from rootline.config import FINETUNED_RETRIEVER_DIR, RERANKER_MODEL, RERANKER_REVISION
from rootline.datasets.splits import digest
from rootline.ml.calibration import FEATURES, RETRIEVAL, Calibrator, confidence_report
from rootline.ml.metrics import ece, risk_coverage

ABSTAIN_BELOW = 0.5          # fixed in advance: abstain when the calibrated P(correct) < 0.5
SUITES = {"diagnosis": ("maintnet", 300), "failure": ("failuresensoriq", 500)}


@dataclass(frozen=True)
class Variant:
    name: str
    embedder: str             # base | finetuned
    retriever: str | None
    max_retries: int
    samples: int
    description: str


def variants(dataset: str) -> list[Variant]:
    emb = RETRIEVAL[dataset]["embedder"]
    other = "base" if emb == "finetuned" else "finetuned"
    return [
        Variant("llm_only", emb, None, 0, 0, "the model alone, no retrieval"),
        Variant("vector_rag", emb, "vector", 0, 0, "one pass, dense retrieval"),
        Variant("hybrid_rag", emb, "hybrid", 0, 0, "one pass, hybrid retrieval; = the agent without verification"),
        Variant("agent", emb, "hybrid", 2, SAMPLES, "full agent: verify, retry, sample, calibrate, abstain"),
        Variant(f"agent_{other}_retriever", other, "hybrid", 2, 0, f"ablation M1: {other} embedder"),
        Variant("agent_rerank", emb, "hybrid_rerank", 2, 0, "ablation M2: cross-encoder rerank of the hybrid top 20"),
    ]


def _index(task: Any, embedder: str, rerank: bool, engine: Any = None) -> Any:
    """In-memory index, or (engine given) the Postgres index of the same chunks (Phase 4 stack)."""
    from rootline.retrieval.rerank import CrossEncoderReranker
    from rootline.retrieval.retrievers import Embedder, KnowledgeIndex

    emb = Embedder(str(FINETUNED_RETRIEVER_DIR)) if embedder == "finetuned" else Embedder()
    reranker = CrossEncoderReranker() if rerank else None
    if engine is None:
        return KnowledgeIndex(task.knowledge_base(), embedder=emb, reranker=reranker)
    from rootline.retrieval.pg import PgKnowledgeIndex

    return PgKnowledgeIndex(engine, _pg_corpus(task), embedder=emb, embedder_name=embedder, reranker=reranker)


def _pg_corpus(task: Any) -> str:
    return f"eval-{task.name}-kb"


def _postgres(task: Any) -> Any:
    """The task's train-only knowledge base written to Postgres, in the order of the in-memory index."""
    from sqlalchemy import create_engine

    from rootline.config import db_url
    from rootline.db.migrate import upgrade
    from rootline.retrieval.pg import build_corpus

    url = db_url()
    upgrade(url)
    engine = create_engine(url, pool_pre_ping=True)
    build_corpus(engine, _pg_corpus(task), task.knowledge_base(), ["base", "finetuned"],
                 f"{task.name} train knowledge base for the {task.name} suite", provenance=f"eval:{task.name}:train")
    return engine


def score_row(task: Any, index: Any, item: Item, row: dict[str, Any]) -> dict[str, Any]:
    """Citation and support columns of one outcome row (IDs only; no record text)."""
    retrieved = set(row["retrieved"])
    cited = list(dict.fromkeys(row["cited"]))
    relevant = []
    for c in cited:
        chunk = index.get(c) if c in retrieved else None
        if chunk is not None and task.supports(item, chunk, item.gold):
            relevant.append(c)
    row.update(cited=cited, cited_relevant=relevant, cited_not_retrieved=[c for c in cited if c not in retrieved],
               answered=row["answer"] is not None,
               unsupported=row["answer"] is not None and not row["supported"])
    return row


def run_variant(task: Any, index: Any, llm: Any, v: Variant, items: Sequence[Item], workers: int,
                progress: Callable[[str], None], calibrator: Any = None) -> list[dict[str, Any]]:
    agent = TaskAgent(task, index, llm, retriever=v.retriever, max_retries=v.max_retries, samples=v.samples,
                      calibrator=calibrator if v.name == "agent" else None)
    done, lock = 0, threading.Lock()

    def one(item: Item) -> dict[str, Any]:
        nonlocal done
        row = score_row(task, index, item, agent.run(item).to_row())
        row["system"] = v.name
        row["group"] = digest(row["group"], 12)       # as in data/splits: no record text in the logs
        with lock:
            done += 1
            if done % 50 == 0:
                progress(f"  {v.name}: {done}/{len(items)}")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, items))


def answer_metrics(rows: Sequence[dict[str, Any]], dataset: str) -> dict[str, Any]:
    groups = [r["group"] for r in rows]
    n = len(rows)
    correct = [float(r["correct"]) for r in rows]
    cited = [len(r["cited"]) for r in rows]
    m: dict[str, Any] = {
        "items": n, "answered": sum(r["answered"] for r in rows),
        "accuracy": boot(mean_stat(correct), n, groups),
        "citation_correctness": boot(ratio_stat([len(r["cited_relevant"]) for r in rows], cited), n, groups),
        "cited_ids": sum(cited),
        "invented_citation_rate": boot(ratio_stat([len(r["cited_not_retrieved"]) for r in rows], cited), n, groups),
        "unsupported_claim_rate": boot(ratio_stat([float(r["unsupported"]) for r in rows],
                                                  [float(r["answered"]) for r in rows]), n, groups),
        "retries": {str(k): sum(r["retries"] == k for r in rows) for k in range(3)},
        "cost": cost_block(rows),
    }
    golds = sorted({r["gold"] for r in rows})
    if dataset == "maintnet":
        per = {g: float(np.mean([r["correct"] for r in rows if r["gold"] == g])) for g in golds}
        m["balanced_accuracy"] = float(np.mean(list(per.values())))
        m["accuracy_per_type"] = {g: {"n": sum(r["gold"] == g for r in rows), "accuracy": a} for g, a in per.items()}
    else:
        m["chance_accuracy"] = float(np.mean([1.0 / r["extra"]["n_options"] for r in rows]))
        for name, keep in (("seen_fact", True), ("novel", False)):
            idx = [i for i, r in enumerate(rows) if r["extra"]["answer_fact_in_train"] == keep]
            sub_groups = [groups[i] for i in idx]
            m[f"subset_{name}"] = {"items": len(idx),
                                   "accuracy": boot(mean_stat([correct[i] for i in idx]), len(idx), sub_groups),
                                   "chance_accuracy": float(np.mean([1.0 / rows[i]["extra"]["n_options"]
                                                                     for i in idx])) if idx else None}
    return m


def _acc_at(conf: np.ndarray, y: np.ndarray, coverage: float) -> Callable[[np.ndarray], float | None]:
    def f(i: np.ndarray) -> float | None:
        curve = risk_coverage(conf[i].tolist(), y[i].astype(int).tolist(), coverages=(coverage,))
        return float(curve[0]["accuracy"])
    return f


def _ece(conf: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], float | None]:
    return lambda i: ece(conf[i].tolist(), y[i].astype(int).tolist())


def calibration_metrics(rows: Sequence[dict[str, Any]], calibrator: Calibrator) -> dict[str, Any]:
    """Confidence of the agent's answers on this split: the dev-fitted calibrator vs the raw
    self-consistency share (the M4 ablation), and the abstention rule."""
    groups = [r["group"] for r in rows]
    n = len(rows)
    x = np.asarray([[r[f] for f in FEATURES] for r in rows], dtype=float)
    y = np.asarray([bool(r["correct"]) for r in rows], dtype=float)
    cal = calibrator.predict(x)
    raw = x[:, FEATURES.index("self_consistency")]
    for r, c in zip(rows, cal, strict=True):
        r["confidence"] = float(c)
    out: dict[str, Any] = {"abstain_below": ABSTAIN_BELOW}
    for name, conf in (("calibrated", cal), ("uncalibrated_self_consistency", raw)):
        rep = confidence_report(conf, y)
        out[name] = {"ece": boot(_ece(conf, y), n, groups), "brier": rep["brier"], "auroc": rep["auroc"],
                     "risk_coverage": rep["risk_coverage"],
                     **{f"accuracy_at_{int(c * 100)}": boot(_acc_at(conf, y, c), n, groups) for c in (0.8, 0.6)}}
    out["delta_calibrated_minus_uncalibrated"] = {
        "ece": boot(diff_stat(_ece(raw, y), _ece(cal, y)), n, groups),
        **{f"accuracy_at_{int(c * 100)}": boot(diff_stat(_acc_at(raw, y, c), _acc_at(cal, y, c)), n, groups)
           for c in (0.8, 0.6)}}
    shown = (cal >= ABSTAIN_BELOW).astype(float)
    out["abstention"] = {
        "coverage": boot(mean_stat(shown.tolist()), n, groups),
        "selective_accuracy": boot(ratio_stat((shown * y).tolist(), shown.tolist()), n, groups),
        "abstained": int(n - shown.sum()),
        "accuracy_of_abstained": float(y[shown == 0].mean()) if (shown == 0).any() else None,
        "unsupported_claim_rate_shown": boot(ratio_stat([float(r["unsupported"]) * s for r, s in zip(rows, shown,
                                                                                                    strict=True)],
                                                        [float(r["answered"]) * s for r, s in zip(rows, shown,
                                                                                                  strict=True)]),
                                             n, groups),
    }
    return out


def deltas(by: dict[str, list[dict[str, Any]]], base: str = "agent") -> dict[str, Any]:
    """Paired deltas, agent minus each other system, on the same resampled items."""
    a_rows = by[base]
    groups = [r["group"] for r in a_rows]
    n = len(a_rows)
    out: dict[str, Any] = {}
    for other, rows in by.items():
        if other == base:
            continue
        assert [r["id"] for r in rows] == [r["id"] for r in a_rows]
        stats = {
            "accuracy": (mean_stat([float(r["correct"]) for r in rows]),
                         mean_stat([float(r["correct"]) for r in a_rows])),
            "citation_correctness": (ratio_stat([len(r["cited_relevant"]) for r in rows],
                                                [len(r["cited"]) for r in rows]),
                                     ratio_stat([len(r["cited_relevant"]) for r in a_rows],
                                                [len(r["cited"]) for r in a_rows])),
            "unsupported_claim_rate": (ratio_stat([float(r["unsupported"]) for r in rows],
                                                  [float(r["answered"]) for r in rows]),
                                       ratio_stat([float(r["unsupported"]) for r in a_rows],
                                                  [float(r["answered"]) for r in a_rows])),
        }
        out[f"{base} - {other}"] = {k: boot(diff_stat(o, a), n, groups) for k, (o, a) in stats.items()}
    return out


def run(suite: str, split: str = "test", limit: int | None = None, systems: Sequence[str] | None = None,
        workers: int = 1, progress: Callable[[str], None] = print, backend: str = "memory",
        subsample: int | None = None) -> Any:
    """`subsample`: a stratified subsample (by gold label, seed 0) of the fixed sample (behaviour checks);
    `backend`: the in-memory index or the Postgres index (pgvector HNSW, SQL BM25) of the same chunks."""
    if backend not in ("memory", "postgres"):
        raise ValueError("backend must be memory or postgres")
    dataset, n_sample = SUITES[suite]
    task = build_task(dataset)
    all_items = task.items(split)
    items = [all_items[i] for i in fixed_sample(len(all_items), n_sample, seed=0)]
    if subsample:
        items = [items[i] for i in stratified_sample([it.gold for it in items], subsample, seed=0)]
    items = items[:limit]
    chosen = [v for v in variants(dataset) if systems is None or v.name in systems]
    artefacts = {"retriever": check_retriever(),     # fail before any model call if a file changed
                 "calibrator": check_calibrator(dataset) if any(v.name == "agent" for v in chosen) else None}
    llm, llm_cfg = llm_client()
    engine = _postgres(task) if backend == "postgres" else None
    calibrator = Calibrator.load(dataset) if any(v.name == "agent" for v in chosen) else None
    indexes: dict[tuple[str, bool], Any] = {}
    by: dict[str, list[dict[str, Any]]] = {}
    for v in chosen:
        key = (v.embedder, v.retriever == "hybrid_rerank")
        if key not in indexes:
            indexes[key] = _index(task, *key, engine=engine)
        t0 = time.perf_counter()
        by[v.name] = run_variant(task, indexes[key], llm, v, items, workers, progress, calibrator)
        progress(f"{suite} {v.name}: accuracy {np.mean([r['correct'] for r in by[v.name]]):.3f} "
                 f"in {time.perf_counter() - t0:.0f}s")
    metrics: dict[str, Any] = {"dataset": dataset, "items": len(items),
                               "systems": {name: answer_metrics(rows, dataset) for name, rows in by.items()}}
    if "agent" in by:
        metrics["agent_calibration"] = calibration_metrics(by["agent"], Calibrator.load(dataset))
        metrics["deltas"] = deltas(by)
    if engine is not None:
        engine.dispose()
    config = {"dataset": dataset, "sample": {"n": n_sample, "seed": 0, "limit": limit, "of": len(all_items),
                                             "stratified_subsample": subsample},
              "backend": backend,
              "item_ids": [it.id for it in items], "manifest_sha256": manifests(dataset),
              "systems": {v.name: v.__dict__ for v in chosen}, "llm": {**llm_cfg, "samples": SAMPLES,
                                                                       "sample_temperature": SAMPLE_TEMPERATURE,
                                                                       "sample_seeds": list(range(1, SAMPLES + 1))},
              "retrieval": RETRIEVAL[dataset], "reranker": f"{RERANKER_MODEL}@{RERANKER_REVISION}",
              "abstain_below": ABSTAIN_BELOW, "bootstrap": "1,000 resamples by split group, seed 0",
              "artefacts": artefacts}
    return write_run(suite, split, config, metrics, {name: rows for name, rows in by.items()})
