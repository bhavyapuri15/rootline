"""Extraction suite (D2, MaintIE gold): entities and relations from work-order text.

Systems: `gazetteer` (train surface forms -> class, no relations), `llm_zero_shot` (definitions
only) and `llm_few_shot` (definitions + the 5 most similar train gold work orders with their gold
annotation, found by hybrid retrieval over train gold texts). Temperature 0.

Matching is exact on token boundaries. Entity = (start, end, top-level class): PhysicalObject,
Activity, State, Process or Property (the fine-grained sub-classes are not scored). Relation =
(head span, tail span, relation type); the entity classes of head and tail are not part of the
match. Micro precision, recall and F1 over all work orders of the split; 95% intervals resample
split groups (normalised text), deltas are paired. Duplicate gold entities (same span and class)
count once.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from eval.suites.common import (
    boot,
    call_usage,
    cost_block,
    diff_stat,
    llm_client,
    manifests,
    stratified_sample,
    write_run,
)
from rootline.agent.extraction import (
    ENTITY_TYPES,
    K_EXAMPLES,
    Extraction,
    GazetteerExtractor,
    LLMExtractor,
    gold_extraction,
    span_sets,
)
from rootline.datasets import maintie
from rootline.datasets.leakage import assert_train_only
from rootline.datasets.splits import digest, normalise, read_split_ids
from rootline.llm.client import recording_llm_calls

SYSTEMS = ("gazetteer", "llm_zero_shot", "llm_few_shot")


def counts(pred: Extraction, gold: Extraction) -> dict[str, int]:
    pe, pr = span_sets(pred)
    ge, gr = span_sets(gold)
    pe_span, ge_span = {(s, e) for s, e, _ in pe}, {(s, e) for s, e, _ in ge}
    out = {"ent_tp": len(pe & ge), "ent_pred": len(pe), "ent_gold": len(ge),
           "span_tp": len(pe_span & ge_span), "span_pred": len(pe_span), "span_gold": len(ge_span),
           "rel_tp": len(pr & gr), "rel_pred": len(pr), "rel_gold": len(gr)}
    for t in ENTITY_TYPES:
        out[f"{t}_tp"] = sum(1 for x in pe & ge if x[2] == t)
        out[f"{t}_pred"] = sum(1 for x in pe if x[2] == t)
        out[f"{t}_gold"] = sum(1 for x in ge if x[2] == t)
    return out


def _prf(rows: Sequence[dict[str, Any]], prefix: str, key: str) -> Callable[[np.ndarray], float | None]:
    tp = np.asarray([r[f"{prefix}_tp"] for r in rows], dtype=float)
    pr = np.asarray([r[f"{prefix}_pred"] for r in rows], dtype=float)
    gd = np.asarray([r[f"{prefix}_gold"] for r in rows], dtype=float)

    def f(i: np.ndarray) -> float | None:
        t, p, g = tp[i].sum(), pr[i].sum(), gd[i].sum()
        prec = t / p if p else 0.0
        rec = t / g if g else 0.0
        return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}[key]
    return f


def system_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups = [r["group"] for r in rows]
    n = len(rows)
    m: dict[str, Any] = {"work_orders": n, "errors": sum(1 for r in rows if r["error"]),
                         "unmatched_entities": sum(r["unmatched_entities"] for r in rows), "cost": cost_block(rows)}
    for prefix, name in (("ent", "entities"), ("rel", "relations"), ("span", "entity_spans_any_class")):
        m[name] = {k: boot(_prf(rows, prefix, k), n, groups) for k in ("precision", "recall", "f1")}
        m[name]["predicted"] = sum(r[f"{prefix}_pred"] for r in rows)
        m[name]["gold"] = sum(r[f"{prefix}_gold"] for r in rows)
    m["entity_f1_per_class"] = {t: {"gold": sum(r[f"{t}_gold"] for r in rows),
                                    "f1": _prf(rows, t, "f1")(np.arange(n))} for t in ENTITY_TYPES}
    return m


def run_system(name: str, ex: Any, docs: Sequence[maintie.WorkOrder], workers: int,
               progress: Callable[[str], None]) -> list[dict[str, Any]]:
    done, lock = 0, threading.Lock()

    def one(o: maintie.WorkOrder) -> dict[str, Any]:
        nonlocal done
        start = time.perf_counter()
        with recording_llm_calls() as calls:
            pred = ex.extract(o.tokens) if name == "gazetteer" else ex.extract(o.id, o.tokens)
        row = {"id": o.id, "group": digest(normalise(o.text), 12), "system": name, "error": pred.error,
               "unmatched_entities": pred.unmatched_entities, "pred_entities": pred.entities,
               "pred_relations": pred.relations, "latency_ms": (time.perf_counter() - start) * 1000,
               **call_usage(calls), **counts(pred, gold_extraction(o))}
        with lock:
            done += 1
            if done % 50 == 0:
                progress(f"  {name}: {done}/{len(docs)}")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, docs))


def relation_bucket(order: maintie.WorkOrder) -> str:
    """Stratum of a work order for subsamples: its number of gold relations (0, 1, 2, 3+)."""
    n = len(gold_extraction(order).relations)
    return str(n) if n < 3 else "3+"


def run(split: str = "test", limit: int | None = None, systems: Sequence[str] | None = None, workers: int = 1,
        progress: Callable[[str], None] = print, subsample: int | None = None) -> Any:
    """`subsample`: a stratified subsample (by gold relation count, seed 0) of the split (behaviour checks)."""
    from rootline.retrieval.models import Chunk
    from rootline.retrieval.retrievers import KnowledgeIndex

    every = {o.id: o for o in [*maintie.load_gold(), *maintie.load_silver()]}
    train_ids = read_split_ids("maintie", "train")
    assert_train_only("maintie", train_ids)
    train = [every[i] for i in train_ids]
    train_gold = [o for o in train if o.corpus == "gold"]
    docs = [every[i] for i in read_split_ids("maintie", split)]
    if subsample:
        docs = [docs[i] for i in stratified_sample([relation_bucket(o) for o in docs], subsample, seed=0)]
    docs = docs[:limit]
    chosen = [s for s in SYSTEMS if systems is None or s in systems]
    llm, llm_cfg = llm_client() if any(s.startswith("llm") for s in chosen) else (None, None)

    by_id = {o.id: o for o in train_gold}
    index = KnowledgeIndex([Chunk(chunk_id=o.id, text=o.text, source="maintie-train", doc_type="record")
                            for o in train_gold])

    def examples(text: str) -> list[maintie.WorkOrder]:
        return [by_id[h.chunk_id] for h in index.search(text, k=K_EXAMPLES, retriever="hybrid")]

    extractors: dict[str, Any] = {"gazetteer": GazetteerExtractor(train)}
    if llm is not None:
        extractors["llm_zero_shot"] = LLMExtractor(llm, None, "llm_zero_shot")
        extractors["llm_few_shot"] = LLMExtractor(llm, examples, "llm_few_shot")
    by: dict[str, list[dict[str, Any]]] = {}
    for name in chosen:
        by[name] = run_system(name, extractors[name], docs, workers, progress)
        progress(f"extraction {name}: entity F1 {_prf(by[name], 'ent', 'f1')(np.arange(len(docs))):.3f}")
    metrics: dict[str, Any] = {"work_orders": len(docs), "systems": {s: system_metrics(r) for s, r in by.items()}}
    groups = [digest(normalise(o.text), 12) for o in docs]
    metrics["deltas"] = {}
    for a, b in (("llm_zero_shot", "llm_few_shot"), ("gazetteer", "llm_few_shot")):
        if a in by and b in by:
            metrics["deltas"][f"{b} - {a}"] = {
                f"{what}_f1": boot(diff_stat(_prf(by[a], prefix, "f1"), _prf(by[b], prefix, "f1")), len(docs), groups)
                for prefix, what in (("ent", "entity"), ("rel", "relation"))}
    config = {"dataset": "maintie", "corpus": "gold", "limit": limit, "manifest_sha256": manifests("maintie"),
              "stratified_subsample": subsample, "item_ids": [o.id for o in docs],
              "llm": llm_cfg, "few_shot_examples": K_EXAMPLES,
              "example_retrieval": "hybrid (BM25 + base embedder, RRF) over train gold work orders",
              "gazetteer": "train gold and silver entity surface forms, most frequent top-level class, longest match",
              "matching": "exact token span; entity class = top level; relation = head span, tail span, type",
              "bootstrap": "1,000 resamples by split group, seed 0"}
    return write_run("extraction", split, config, metrics, by)
