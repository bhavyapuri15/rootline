"""M1 - domain-adapted retriever, and the M2 reranker ablation, on D1 (MaintNet).

Task: given the problem text of a logbook record, retrieve past train records of the same issue
type. Corpus = all D1 train records ("Problem: ...\\nAction: ..."); queries = dev problem texts with
an issue type other than `other` (that bucket mixes unrelated faults, so "same type" is not a
meaningful relevance there). Metrics: rootline/ml/metrics.py.

Fine-tuning: all-MiniLM-L6-v2 with MultipleNegativesRankingLoss on (anchor problem, positive
record) train pairs, where the positive has the anchor's issue type but a different split group
(different normalised problem text), so a pair is never a copy. In-batch negatives are the other
pairs' positives; every batch holds one pair per issue type, so no in-batch negative shares the
anchor's type (no false negatives). Batches are class-balanced, which also stops `leak` (half of
train) dominating. Learning rate and epoch count are chosen by dev MRR@10; nothing reads the test
split. The selected model is saved to var/models/retriever-maintnet/.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rootline.config import (
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    FINETUNED_RETRIEVER_DIR,
    RERANKER_MODEL,
    RERANKER_REVISION,
)
from rootline.datasets.leakage import assert_train_only
from rootline.datasets.tasks import IssueRecord, maintnet_records
from rootline.ml.metrics import paired_bootstrap, retrieval_row, summarise_with_ci
from rootline.ml.runlog import file_hashes, log_run, manifest_sha

SEED = 0
LEARNING_RATES = (1e-5, 3e-5, 1e-4)
MAX_EPOCHS = 4
WARMUP = 0.1
WEIGHT_DECAY = 0.01
MAX_SEQ_LENGTH = 128
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "p@5")
SELECT_BY = "mrr@10"
EXCLUDED_QUERY_LABELS = ("other",)


@dataclass(frozen=True)
class RetrievalData:
    corpus: list[IssueRecord]
    queries: list[IssueRecord]

    @property
    def corpus_labels(self) -> list[str | None]:
        return [r.issue_type for r in self.corpus]


def load_data(query_split: str = "dev") -> RetrievalData:
    if query_split == "test":
        raise ValueError("model selection and Phase 2 reporting use dev only (C1)")
    corpus = maintnet_records("train")
    assert_train_only("maintnet", [r.id for r in corpus])
    queries = [r for r in maintnet_records(query_split)
               if r.issue_type is not None and r.issue_type not in EXCLUDED_QUERY_LABELS]
    return RetrievalData(corpus=corpus, queries=queries)


# --- training ------------------------------------------------------------------------------

def training_examples(train: Sequence[IssueRecord]) -> dict[str, list[IssueRecord]]:
    """Train records by issue type (records without a type, and `other`, are left out)."""
    assert_train_only("maintnet", [r.id for r in train])
    by_type: dict[str, list[IssueRecord]] = {}
    for r in train:
        if r.issue_type is not None and r.issue_type not in EXCLUDED_QUERY_LABELS:
            by_type.setdefault(r.issue_type, []).append(r)
    return {t: v for t, v in sorted(by_type.items()) if len({r.group for r in v}) >= 2}


def epoch_batches(by_type: dict[str, list[IssueRecord]], rng: random.Random) -> list[list[tuple[str, str]]]:
    """One epoch = ceil(n_train / n_types) batches, each with one (anchor, positive) pair per type.
    Anchors cycle through a shuffled order of each type's records; the positive is a random record
    of the same type from a different group."""
    types = list(by_type)
    if not types:
        raise ValueError("no issue type has train records in two different groups")
    n_batches = -(-sum(len(v) for v in by_type.values()) // len(types))
    orders = {t: rng.sample(v, len(v)) for t, v in by_type.items()}
    batches = []
    for b in range(n_batches):
        batch = []
        for t in types:
            anchor = orders[t][b % len(orders[t])]
            pool = by_type[t]
            while True:
                pos = pool[rng.randrange(len(pool))]
                if pos.group != anchor.group:
                    break
            batch.append((anchor.problem, pos.text))
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def load_base_model() -> Any:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")
    model.max_seq_length = MAX_SEQ_LENGTH
    return model


def train(lr: float, epochs: int, by_type: dict[str, list[IssueRecord]],
          on_epoch: Callable[[int, Any], None], seed: int = SEED) -> None:
    """Fine-tune a fresh copy of the base model; `on_epoch(epoch, model)` runs after every epoch."""
    import torch
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = load_base_model()
    loss_fn = MultipleNegativesRankingLoss(model)
    plan = [epoch_batches(by_type, rng) for _ in range(epochs)]
    steps = sum(len(p) for p in plan)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    for epoch, batches in enumerate(plan, start=1):
        model.train()
        for batch in batches:
            anchors, positives = zip(*batch, strict=True)
            feats = [model.preprocess(list(anchors)), model.preprocess(list(positives))]
            loss = loss_fn(feats, torch.empty(0))
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        model.train(False)   # inference mode (same as Module.eval)
        on_epoch(epoch, model)


# --- evaluation ----------------------------------------------------------------------------

def encode(model: Any, texts: Sequence[str]) -> np.ndarray:
    return np.asarray(model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=False), dtype="float32")


def dense_rankings(model: Any, data: RetrievalData, k: int = 10) -> list[list[int]]:
    corpus = encode(model, [r.text for r in data.corpus])
    queries = encode(model, [r.problem for r in data.queries])
    sims = queries @ corpus.T
    return [list(np.argsort(-row, kind="stable")[:k]) for row in sims]


def score_rankings(rankings: Sequence[Sequence[int]], data: RetrievalData) -> list[dict[str, float]]:
    labels = data.corpus_labels
    return [retrieval_row([labels[i] for i in ranked], q.issue_type or "")
            for ranked, q in zip(rankings, data.queries, strict=True)]


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def select(data: RetrievalData, progress: Callable[[str], None] = print) -> tuple[dict[str, Any], Any]:
    """Grid over learning rate x epochs on dev; returns the grid results and the best model."""
    by_type = training_examples(data.corpus)
    grid: list[dict[str, Any]] = []
    best: dict[str, Any] = {"score": -1.0}

    for lr in LEARNING_RATES:
        start = time.perf_counter()

        def on_epoch(epoch: int, model: Any, lr: float = lr, start: float = start) -> None:
            rows = score_rankings(dense_rankings(model, data), data)
            m = mean_metrics(rows)
            grid.append({"lr": lr, "epochs": epoch, **m, "macro": _macro(data, rows),
                         "train_seconds": round(time.perf_counter() - start, 1)})
            progress(f"lr={lr:g} epoch={epoch} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
            if m[SELECT_BY] > best["score"]:
                best.update(score=m[SELECT_BY], lr=lr, epochs=epoch, model=copy.deepcopy(model))

        train(lr, MAX_EPOCHS, by_type, on_epoch)
    summary = {"grid": grid, "selected": {"lr": best["lr"], "epochs": best["epochs"], "select_by": SELECT_BY},
               "pairs_per_epoch": sum(len(b) for b in epoch_batches(by_type, random.Random(SEED))),
               "types": {t: len(v) for t, v in by_type.items()}}
    return summary, best["model"]


def _rel(path: Path) -> str:
    from rootline.config import ROOT

    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _ids_sha(records: Sequence[IssueRecord]) -> str:
    return hashlib.sha256("\n".join(r.id for r in records).encode()).hexdigest()[:16]


def run_finetune(out_dir: Path = FINETUNED_RETRIEVER_DIR, progress: Callable[[str], None] = print) -> Path:
    data = load_data("dev")
    base = load_base_model()
    base_rows = score_rankings(dense_rankings(base, data), data)
    progress("base " + " ".join(f"{k}={v:.4f}" for k, v in mean_metrics(base_rows).items()))
    summary, model = select(data, progress)
    ft_rows = score_rankings(dense_rankings(model, data), data)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    meta = {"base_model": EMBEDDING_MODEL, "base_revision": EMBEDDING_REVISION, **summary["selected"],
            "train_ids_sha256": _ids_sha(data.corpus), "maintnet_manifest_sha256": manifest_sha("maintnet")}
    (out_dir / "rootline_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    clusters = [q.group for q in data.queries]
    metrics = {
        "split": "dev", "queries": len(data.queries), "corpus": len(data.corpus), "query_groups": len(set(clusters)),
        "base": summarise_with_ci(base_rows, METRICS, clusters),
        "finetuned": summarise_with_ci(ft_rows, METRICS, clusters),
        "delta_finetuned_minus_base": {k: paired_bootstrap([r[k] for r in base_rows], [r[k] for r in ft_rows],
                                                          clusters) for k in METRICS},
        "macro_over_types": {"base": _macro(data, base_rows), "finetuned": _macro(data, ft_rows)},
        "per_type_recall@5": _per_type(data, {"base": base_rows, "finetuned": ft_rows}),
        **summary,
    }
    config = {"dataset": "maintnet", "train_split": "train", "selection_split": "dev",
              "maintnet_manifest_sha256": manifest_sha("maintnet"), "base_model": EMBEDDING_MODEL,
              "base_revision": EMBEDDING_REVISION, "loss": "MultipleNegativesRankingLoss (scale 20, cosine)",
              "learning_rates": list(LEARNING_RATES), "max_epochs": MAX_EPOCHS, "warmup": WARMUP,
              "weight_decay": WEIGHT_DECAY, "max_seq_length": MAX_SEQ_LENGTH, "seed": SEED,
              "batch": "one (anchor, positive) pair per issue type",
              "excluded_query_labels": list(EXCLUDED_QUERY_LABELS),
              "saved_to": _rel(out_dir), "saved_files_sha256": file_hashes(out_dir)}
    rows = [{"id": q.id, "issue_type": q.issue_type, **{f"base_{k}": b[k] for k in METRICS},
             **{f"ft_{k}": f[k] for k in METRICS}} for q, b, f in zip(data.queries, base_rows, ft_rows, strict=True)]
    return log_run("m1_retriever", config, metrics, {"dev_queries": rows})


def _macro(data: RetrievalData, rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Each metric averaged per issue type, then over types (every type counts equally)."""
    types = sorted({q.issue_type or "" for q in data.queries})
    return {k: float(np.mean([np.mean([r[k] for r, q in zip(rows, data.queries, strict=True) if q.issue_type == t])
                              for t in types])) for k in METRICS}


def _per_type(data: RetrievalData, systems: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in sorted({q.issue_type or "" for q in data.queries}):
        idx = [i for i, q in enumerate(data.queries) if q.issue_type == t]
        out[t] = {"n": len(idx),
                  **{s: float(np.mean([rows[i]["recall@5"] for i in idx])) for s, rows in systems.items()}}
    return out


# --- M2: hybrid retrieval with and without the cross-encoder reranker --------------------------

def run_rerank_ablation(model_dir: Path = FINETUNED_RETRIEVER_DIR, rerank_top: int = 20,
                        progress: Callable[[str], None] = print) -> Path:
    from rootline.retrieval.models import Chunk
    from rootline.retrieval.rerank import CrossEncoderReranker
    from rootline.retrieval.retrievers import Embedder, KnowledgeIndex

    data = load_data("dev")
    chunks = [Chunk(chunk_id=f"MN-{r.id}", text=r.text, source="maintnet", doc_type="record") for r in data.corpus]
    pos = {c.chunk_id: i for i, c in enumerate(chunks)}
    reranker = CrossEncoderReranker(top_n=rerank_top)
    results: dict[str, list[dict[str, float]]] = {}
    timings: dict[str, float] = {}
    for emb_name, emb in (("base", Embedder()), ("finetuned", Embedder(str(model_dir)))):
        index = KnowledgeIndex(chunks, embedder=emb, reranker=reranker)
        systems = ["vector", "hybrid", "hybrid_rerank"] + (["bm25"] if emb_name == "base" else [])
        for retr in systems:
            name = retr if retr == "bm25" else f"{retr}_{emb_name}"
            index.search(data.queries[0].problem, k=10, retriever=retr)   # warm-up: load models before timing
            start = time.perf_counter()
            rankings = [[pos[h.chunk_id] for h in index.search(q.problem, k=10, retriever=retr)]
                        for q in data.queries]
            timings[name] = round((time.perf_counter() - start) * 1000 / len(data.queries), 2)
            results[name] = score_rankings(rankings, data)
            progress(f"{name}: " + " ".join(f"{k}={v:.4f}" for k, v in mean_metrics(results[name]).items()))
    clusters = [q.group for q in data.queries]
    metrics: dict[str, Any] = {
        "split": "dev", "queries": len(data.queries), "corpus": len(data.corpus),
        "systems": {n: summarise_with_ci(rows, METRICS, clusters) for n, rows in results.items()},
        "macro_over_types": {n: _macro(data, rows) for n, rows in results.items()},
        "mean_query_ms": timings,
        "deltas": {
            f"{a} -> {b}": {k: paired_bootstrap([r[k] for r in results[a]], [r[k] for r in results[b]], clusters)
                            for k in METRICS}
            for a, b in (("hybrid_base", "hybrid_rerank_base"), ("hybrid_finetuned", "hybrid_rerank_finetuned"),
                         ("vector_finetuned", "hybrid_finetuned"), ("hybrid_base", "hybrid_finetuned"))},
    }
    config = {"dataset": "maintnet", "split": "dev", "maintnet_manifest_sha256": manifest_sha("maintnet"),
              "embedders": {"base": f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}",
                            "finetuned": json.loads((model_dir / "rootline_meta.json").read_text())},
              "reranker": f"{RERANKER_MODEL}@{RERANKER_REVISION}", "rerank_top": rerank_top,
              "hybrid": "BM25 + vector, Reciprocal Rank Fusion k=60 over the top 50 of each"}
    rows = [{"id": q.id, "issue_type": q.issue_type, **{f"{n}_mrr@10": r[i]["mrr@10"] for n, r in results.items()}}
            for i, q in enumerate(data.queries)]
    return log_run("m2_rerank", config, metrics, {"dev_queries": rows})
