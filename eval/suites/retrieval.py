"""Retrieval suite (D1): rank the train logbook records for each held-out problem.

Corpus: all D1 train records. Queries: the problem text of every record of the split whose issue
type is labelled and not `other` (as in Phase 2). A record is relevant when it has the query's issue
type. Recall@k (any relevant record in the top k), MRR@10 and P@5 are defined in
rootline/ml/metrics.py; macro = averaged per issue type, then over types. 95% intervals resample
split groups; deltas are paired.

Backends: `memory` (the in-process index of Phases 2-3) or `postgres` (the Phase 4 store: the same
records are written to a dedicated corpus, in the same order, and searched with SQL BM25 or
Postgres full text, pgvector HNSW and the same fusion / reranking code). `lexical` picks the
lexical leg of the Postgres hybrid (bm25 or fts); its system rows are named after it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from eval.suites.common import boot, check_retriever, diff_stat, manifests, mean_stat, write_run
from rootline.config import (
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    FINETUNED_RETRIEVER_DIR,
    RERANKER_MODEL,
    RERANKER_REVISION,
)
from rootline.datasets.leakage import assert_train_only
from rootline.datasets.splits import digest
from rootline.datasets.tasks import maintnet_records
from rootline.ml.retriever import EXCLUDED_QUERY_LABELS, METRICS, RetrievalData, _macro, _per_type, score_rankings

SYSTEMS = ("bm25", "vector_base", "hybrid_base", "hybrid_rerank_base", "vector_finetuned", "hybrid_finetuned",
           "hybrid_rerank_finetuned")
DELTAS = (("vector_base", "vector_finetuned"), ("hybrid_base", "hybrid_finetuned"),
          ("hybrid_finetuned", "hybrid_rerank_finetuned"), ("hybrid_base", "hybrid_rerank_base"),
          ("vector_finetuned", "hybrid_finetuned"), ("bm25", "hybrid_finetuned"))


def data(split: str) -> RetrievalData:
    corpus = maintnet_records("train")
    assert_train_only("maintnet", [r.id for r in corpus])
    queries = [r for r in maintnet_records(split)
               if r.issue_type is not None and r.issue_type not in EXCLUDED_QUERY_LABELS]
    return RetrievalData(corpus=corpus, queries=queries)


EVAL_CORPUS = "eval-maintnet-train"
BACKENDS = ("memory", "postgres")


def _postgres_corpus(chunks: list[Any]) -> Any:
    from sqlalchemy import create_engine

    from rootline.config import db_url
    from rootline.db.migrate import upgrade
    from rootline.retrieval.pg import build_corpus

    url = db_url()
    upgrade(url)
    engine = create_engine(url, pool_pre_ping=True)
    build_corpus(engine, EVAL_CORPUS, chunks, ["base", "finetuned"],
                 "D1 train records for the retrieval suite (suite order)", provenance="eval:D1:train")
    return engine


def _hnsw_agreement(engine: Any, emb: Any, emb_name: str, d: RetrievalData, rankings: list[list[int]],
                    pos: dict[str, int]) -> dict[str, Any]:
    """How often the HNSW top 10 equals an exhaustive scan of the same stored vectors."""
    from rootline.retrieval.pg import EF_SEARCH, HNSW_EF_CONSTRUCTION, HNSW_M, PgKnowledgeIndex

    exact = PgKnowledgeIndex(engine, EVAL_CORPUS, embedder=emb, embedder_name=emb_name, exact_vector=True)
    ref = [[pos[h.chunk_id] for h in exact.search(q.problem, k=10, retriever="vector")] for q in d.queries]
    pairs = list(zip(rankings, ref, strict=True))
    return {"identical_top10": sum(a == b for a, b in pairs), "queries": len(ref),
            "recall@10": sum(len(set(a) & set(b)) / max(len(b), 1) for a, b in pairs) / len(ref),
            "hnsw": {"m": HNSW_M, "ef_construction": HNSW_EF_CONSTRUCTION, "ef_search": EF_SEARCH}}


def run(split: str = "test", limit: int | None = None, progress: Callable[[str], None] = print,
        backend: str = "memory", lexical: str = "bm25") -> Any:
    from rootline.retrieval.models import Chunk
    from rootline.retrieval.pg import LEXICAL_LEGS, PgKnowledgeIndex
    from rootline.retrieval.rerank import CrossEncoderReranker
    from rootline.retrieval.retrievers import Embedder, KnowledgeIndex

    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if lexical not in LEXICAL_LEGS or (backend == "memory" and lexical != "bm25"):
        raise ValueError("lexical must be bm25 or fts (fts needs the postgres backend)")
    systems = tuple(lexical if s == "bm25" else s for s in SYSTEMS)
    deltas = tuple(tuple(lexical if s == "bm25" else s for s in pair) for pair in DELTAS)
    retriever_artefact = check_retriever()
    d = data(split)
    if limit:
        d = RetrievalData(corpus=d.corpus, queries=d.queries[:limit])
    chunks = [Chunk(chunk_id=f"MN-{r.id}", text=r.text, source="maintnet", doc_type="record") for r in d.corpus]
    pos = {c.chunk_id: i for i, c in enumerate(chunks)}
    reranker = CrossEncoderReranker()
    engine = _postgres_corpus(chunks) if backend == "postgres" else None
    rows: dict[str, list[dict[str, float]]] = {}
    ms: dict[str, float] = {}
    ann: dict[str, dict[str, Any]] = {}
    for emb_name, emb in (("base", Embedder()), ("finetuned", Embedder(str(FINETUNED_RETRIEVER_DIR)))):
        index: Any = (KnowledgeIndex(chunks, embedder=emb, reranker=reranker) if engine is None else
                      PgKnowledgeIndex(engine, EVAL_CORPUS, embedder=emb, embedder_name=emb_name,
                                       reranker=reranker, lexical=lexical))
        for retr in (lexical, "vector", "hybrid", "hybrid_rerank"):
            name = retr if retr == lexical else f"{retr}_{emb_name}"
            if name not in systems or name in rows:
                continue
            index.search(d.queries[0].problem, k=10, retriever=retr)   # warm-up before timing
            start = time.perf_counter()
            rankings = [[pos[h.chunk_id] for h in index.search(q.problem, k=10, retriever=retr)] for q in d.queries]
            ms[name] = (time.perf_counter() - start) * 1000 / len(d.queries)
            rows[name] = score_rankings(rankings, d)
            progress(f"retrieval {name}: mrr@10 {sum(r['mrr@10'] for r in rows[name]) / len(d.queries):.4f}")
            if engine is not None and retr == "vector":
                ann[emb_name] = _hnsw_agreement(engine, emb, emb_name, d, rankings, pos)
    groups = [q.group for q in d.queries]
    n = len(d.queries)
    metrics: dict[str, Any] = {
        "queries": n, "corpus": len(d.corpus), "groups": len(set(groups)),
        "systems": {s: {k: boot(mean_stat([r[k] for r in rows[s]]), n, groups) for k in METRICS} for s in systems},
        "macro_over_types": {s: _macro(d, rows[s]) for s in systems},
        "recall@5_per_type": _per_type(d, rows),
        "mean_query_ms": ms,
        "hnsw_vs_exact_top10": ann or None,
        "deltas": {f"{b} - {a}": {k: boot(diff_stat(mean_stat([r[k] for r in rows[a]]),
                                                    mean_stat([r[k] for r in rows[b]])), n, groups)
                                  for k in METRICS} for a, b in deltas},
    }
    if engine is not None:
        engine.dispose()
    config = {"dataset": "maintnet", "manifest_sha256": manifests("maintnet"), "limit": limit,
              "backend": backend, "lexical": lexical,
              "postgres": ({"corpus": EVAL_CORPUS, "vector_index": "HNSW, parameters under metrics hnsw_vs_exact_top10",
                            "full_text": "to_tsvector('english'), ts_rank_cd normalisation 1, OR query"}
                           if backend == "postgres" else None),
              "embedders": {"base": f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}",
                            "finetuned": json.loads((FINETUNED_RETRIEVER_DIR / "rootline_meta.json").read_text())},
              "artefacts": {"retriever": retriever_artefact},
              "reranker": f"{RERANKER_MODEL}@{RERANKER_REVISION}, top 20 of hybrid",
              "hybrid": f"{lexical} + dense, Reciprocal Rank Fusion k=60 over the top 50 of each",
              "bootstrap": "1,000 resamples by split group, seed 0"}
    out_rows = [{"id": q.id, "group": digest(q.group, 12), "issue_type": q.issue_type,
                 **{f"{s}_{k}": rows[s][i][k] for s in systems for k in ("recall@5", "mrr@10")}}
                for i, q in enumerate(d.queries)]
    return write_run("retrieval", split, config, metrics, {"queries": out_rows})
