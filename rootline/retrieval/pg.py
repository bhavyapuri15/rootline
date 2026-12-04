"""Knowledge index stored in Postgres, behind the same interface as the in-memory `KnowledgeIndex`.

One corpus (the synthetic KB, D1 train records, D4 train facts, ...) per `PgKnowledgeIndex`. Legs:

- `bm25`   Okapi BM25 over an inverted index in Postgres (kb_terms, kb_term_idf), using the project
           tokenizer and the formula of rank_bm25 (k1 1.5, b 0.75, negative idf -> 0.25 x mean idf),
           so it ranks exactly like the in-memory BM25 leg it replaces (ties: insertion order)
- `fts`    Postgres full-text search: the generated `tsvector` column (GIN index) matched with an OR
           query of the tokens and ranked by `ts_rank_cd` (cover density; no IDF)
- `vector` pgvector cosine distance over the chosen embedder's vectors, HNSW index per
           (corpus, embedder) built with m 32 / ef_construction 200 (the default 16 / 64 missed
           true neighbours among MaintNet's duplicate records on dev; docs/DECISIONS.md D35),
           `hnsw.ef_search` 200 with iterative scans for filtered queries; k + 50
           candidates are re-sorted by (score, insertion order) so exact ties (duplicate records)
           are cut as the in-memory index cuts them
- `hybrid` Reciprocal Rank Fusion (k = 60) of the lexical leg and `vector`; `hybrid_rerank` adds
           the optional cross-encoder (M2). Both are the in-memory classes, unchanged.

Writes go through `add` (runtime: approved incidents) or `build` (seed loader); both recompute the
corpus BM25 statistics, as the in-memory index rebuilds BM25 on every add.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from rootline.config import FINETUNED_RETRIEVER_DIR, RRF_K
from rootline.retrieval.models import Chunk, RetrievedChunk
from rootline.retrieval.retrievers import Embedder, HybridRetriever, RerankedRetriever, Reranker, Retriever, tokenize

K1, B, EPSILON = 1.5, 0.75, 0.25        # rank_bm25.BM25Okapi defaults
EF_SEARCH = 200
HNSW_M, HNSW_EF_CONSTRUCTION = 32, 200
TIE_MARGIN = 50          # extra vector candidates, so ties (duplicate records) are cut by insertion order
_NAME = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,62}$")
LEXICAL_LEGS = ("bm25", "fts")


def embedder_for(name: str) -> Embedder:
    if name == "base":
        return Embedder()
    if name == "finetuned":
        return Embedder(str(FINETUNED_RETRIEVER_DIR))
    raise ValueError(f"unknown embedder {name!r} (base | finetuned)")


def _check_name(value: str, what: str) -> str:
    if not _NAME.fullmatch(value):
        raise ValueError(f"invalid {what} {value!r}")
    return value


def _vec(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.8g}" for x in v.tolist()) + "]"


def bm25_idf(df: dict[str, int], n_docs: int) -> dict[str, float]:
    """rank_bm25.BM25Okapi._calc_idf."""
    idf = {t: math.log(n_docs - d + 0.5) - math.log(d + 0.5) for t, d in df.items()}
    if not idf:
        return {}
    eps = EPSILON * (sum(idf.values()) / len(idf))
    return {t: (eps if v < 0 else v) for t, v in idf.items()}


def fts_query(query: str) -> str:
    """An OR tsquery of the project tokens (each token only holds [a-z0-9.-], so it is safe)."""
    return " | ".join(dict.fromkeys(tokenize(query)))


class _PgLeg(Retriever):
    min_score = None

    def __init__(self, index: PgKnowledgeIndex):  # noqa: D107 - no in-memory chunk list
        self.index = index

    @property  # the in-memory base keeps a list; a Postgres leg reads its corpus
    def chunks(self) -> list[Chunk]:  # type: ignore[override]
        return self.index.chunks

    def _scores(self, query: str) -> np.ndarray:  # pragma: no cover - search() is overridden
        raise NotImplementedError

    def add(self, chunks: Sequence[Chunk]) -> None:
        raise NotImplementedError("add chunks through PgKnowledgeIndex.add")

    def _hits(self, rows: Sequence[Any], k: int) -> list[RetrievedChunk]:
        ranked = sorted(rows, key=lambda r: (-float(r.score), r.id))[:k]
        return [RetrievedChunk(chunk=Chunk.model_validate(r.chunk), score=float(r.score), rank=i,
                               retriever=self.name) for i, r in enumerate(ranked, start=1)]

    @staticmethod
    def _type_filter(doc_types: Sequence[str] | None) -> tuple[str, dict[str, Any]]:
        return ("AND c.doc_type = ANY(:types)", {"types": list(doc_types)}) if doc_types else ("", {})


class PgBM25Retriever(_PgLeg):
    name = "bm25"

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None) -> list[RetrievedChunk]:
        terms = Counter(tokenize(query))
        if not terms or k <= 0:
            return []
        where, params = self._type_filter(doc_types)
        avgdl = self.index.stats()["avgdl"] or 1.0
        sql = text(f"""
            WITH q(term, qtf, pos) AS (
                SELECT * FROM unnest(CAST(:terms AS text[]), CAST(:qtf AS int[])) WITH ORDINALITY)
            -- the float sum runs in query-term order whatever plan is chosen, so equal documents get
            -- bit-identical scores and ties are cut by insertion order (docs/DECISIONS.md D35)
            SELECT c.id, c.chunk,
                   SUM(q.qtf * i.idf * (t.tf * (:k1 + 1.0))
                       / (t.tf + :k1 * (1.0 - :b + :b * c.n_tokens / :avgdl)) ORDER BY q.pos) AS score
            FROM q
            JOIN kb_terms t ON t.corpus = :corpus AND t.term = q.term
            JOIN kb_term_idf i ON i.corpus = :corpus AND i.term = q.term
            JOIN kb_chunks c ON c.id = t.chunk_pk
            WHERE TRUE {where}
            GROUP BY c.id, c.chunk
            HAVING SUM(q.qtf * i.idf * t.tf) > 0
            ORDER BY score DESC, c.id
            LIMIT :k""")
        with self.index.engine.connect() as conn:
            rows = conn.execute(sql, {"terms": list(terms), "qtf": list(terms.values()), "k1": K1, "b": B,
                                      "avgdl": avgdl, "corpus": self.index.corpus, "k": k, **params}).all()
        return self._hits(rows, k)


class PgFullTextRetriever(_PgLeg):
    name = "fts"

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None) -> list[RetrievedChunk]:
        tsq = fts_query(query)
        if not tsq or k <= 0:
            return []
        where, params = self._type_filter(doc_types)
        sql = text(f"""
            SELECT c.id, c.chunk, ts_rank_cd(c.tsv, q, 1) AS score
            FROM kb_chunks c, to_tsquery('english', :tsq) q
            WHERE c.corpus = :corpus AND c.tsv @@ q {where}
            ORDER BY score DESC, c.id
            LIMIT :k""")
        with self.index.engine.connect() as conn:
            rows = conn.execute(sql, {"tsq": tsq, "corpus": self.index.corpus, "k": k, **params}).all()
        return self._hits(rows, k)


class PgVectorRetriever(_PgLeg):
    name = "vector"

    @property
    def embedder(self) -> Embedder:
        return self.index.embedder

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None) -> list[RetrievedChunk]:
        if not query.strip() or k <= 0:
            return []
        q = _vec(self.index.embedder.encode([query])[0])
        where, params = self._type_filter(doc_types)
        # literal corpus / embedder (validated names) so the planner can use the partial HNSW index
        sql = text(f"""
            SELECT c.id, c.chunk, 1 - (e.embedding <=> CAST(:q AS vector)) AS score
            FROM kb_embeddings e JOIN kb_chunks c ON c.id = e.chunk_pk
            WHERE e.corpus = '{self.index.corpus}' AND e.embedder = '{self.index.embedder_name}' {where}
            ORDER BY e.embedding <=> CAST(:q AS vector)
            LIMIT :n""")
        with self.index.engine.begin() as conn:
            if self.index.exact_vector:     # exhaustive scan: the reference for the HNSW agreement check
                conn.execute(text("SET LOCAL enable_indexscan = off"))
            conn.execute(text(f"SET LOCAL hnsw.ef_search = {max(EF_SEARCH, k + TIE_MARGIN)}"))
            conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            rows = conn.execute(sql, {"q": q, "n": k + TIE_MARGIN, **params}).all()
        return self._hits(rows, k)


class PgKnowledgeIndex:
    """`KnowledgeIndex`-compatible index over one Postgres corpus."""

    def __init__(self, engine: Engine | str, corpus: str, embedder: Embedder | None = None,
                 embedder_name: str = "base", reranker: Reranker | None = None, lexical: str = "bm25",
                 rrf_k: int = RRF_K, exact_vector: bool = False):
        self.exact_vector = exact_vector
        self.engine = create_engine(engine, pool_pre_ping=True) if isinstance(engine, str) else engine
        self.corpus = _check_name(corpus, "corpus")
        self.embedder_name = _check_name(embedder_name, "embedder")
        self.embedder = embedder or embedder_for(embedder_name)
        if lexical not in LEXICAL_LEGS:
            raise ValueError(f"lexical leg must be one of {LEXICAL_LEGS}")
        self.lexical = lexical
        self._lock = threading.RLock()
        self._chunks: list[Chunk] | None = None
        self._by_id: dict[str, Chunk] = {}
        self._stats: dict[str, float] | None = None
        self._version: tuple[int, ...] = ()
        self.bm25 = PgBM25Retriever(self)
        self.fts = PgFullTextRetriever(self)
        self.vector = PgVectorRetriever(self)
        self.hybrid = HybridRetriever([self.bm25 if lexical == "bm25" else self.fts, self.vector], rrf_k=rrf_k)
        self.hybrid_rerank = RerankedRetriever(self.hybrid, reranker) if reranker is not None else None

    # ---- the KnowledgeIndex interface ---------------------------------------------------------------

    @property
    def chunks(self) -> list[Chunk]:
        """All chunks of the corpus in insertion order. Cached; the cache is refreshed when another
        process (worker, second API instance) has added chunks since it was loaded."""
        with self._lock:
            with self.engine.connect() as conn:
                version = tuple(conn.execute(text("SELECT count(*), coalesce(max(id), 0) FROM kb_chunks "
                                                  "WHERE corpus = :c"), {"c": self.corpus}).one())
                if self._chunks is None or version != self._version:
                    rows = conn.execute(text("SELECT chunk FROM kb_chunks WHERE corpus = :c ORDER BY id"),
                                        {"c": self.corpus}).all()
                    self._chunks = [Chunk.model_validate(r.chunk) for r in rows]
                    self._by_id = {c.chunk_id: c for c in self._chunks}
                    self._version, self._stats = version, None
            return self._chunks

    def retriever(self, name: str) -> Retriever:
        options: dict[str, Retriever] = {"bm25": self.bm25, "fts": self.fts, "vector": self.vector,
                                         "hybrid": self.hybrid}
        if self.hybrid_rerank is not None:
            options["hybrid_rerank"] = self.hybrid_rerank
        try:
            return options[name]
        except KeyError:
            raise ValueError(f"unknown retriever {name!r}") from None

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None,
               retriever: str = "hybrid") -> list[RetrievedChunk]:
        return self.retriever(retriever).search(query, k=k, doc_types=doc_types)

    def get(self, chunk_id: str) -> Chunk | None:
        self.chunks  # noqa: B018 - loads the id map
        return self._by_id.get(chunk_id)

    def stats(self) -> dict[str, float]:
        self.chunks  # noqa: B018 - refreshes the cache (and drops stale stats) if the corpus changed
        if self._stats is None:
            with self.engine.connect() as conn:
                row = conn.execute(text("SELECT n_docs, avgdl FROM kb_corpora WHERE corpus = :c"),
                                   {"c": self.corpus}).first()
            self._stats = {"n_docs": row.n_docs, "avgdl": row.avgdl} if row else {"n_docs": 0, "avgdl": 0.0}
        return self._stats

    def add(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Add new chunks (same rules as KnowledgeIndex.add): identical re-adds are no-ops, a known id
        with different text raises, and new chunks are checked against the eval cases (C2)."""
        from rootline.retrieval.guard import assert_no_eval_leakage

        with self._lock:
            have = {c.chunk_id: c for c in self.chunks}
            new: dict[str, Chunk] = {}
            for c in chunks:
                existing = have.get(c.chunk_id) or new.get(c.chunk_id)
                if existing is not None:
                    if existing.text != c.text:
                        raise ValueError(f"chunk id {c.chunk_id} already exists with different content")
                    continue
                new[c.chunk_id] = c
            added = list(new.values())
            if not added:
                return []
            assert_no_eval_leakage(added)
            embedders = self.corpus_embedders() or [self.embedder_name]
            vectors = {name: (self.embedder if name == self.embedder_name else embedder_for(name)).encode(
                [c.text for c in added]) for name in embedders}
            with self.engine.begin() as conn:
                insert_chunks(conn, self.corpus, added, vectors)
                for name in embedders:      # no-op when the corpus was built by build_corpus
                    ensure_hnsw(conn, self.corpus, name)
                refresh_bm25(conn, self.corpus)
            self._invalidate()
            return added

    # ---- helpers ---------------------------------------------------------------------------------------

    def corpus_embedders(self) -> list[str]:
        with self.engine.connect() as conn:
            return [r[0] for r in conn.execute(text("SELECT DISTINCT embedder FROM kb_embeddings WHERE corpus = :c "
                                                    "ORDER BY 1"), {"c": self.corpus})]

    def _invalidate(self) -> None:
        self._chunks, self._stats, self._by_id = None, None, {}


# ---- bulk writes (seed loader, indexing jobs) --------------------------------------------------------

def ensure_corpus(conn: Connection, corpus: str, description: str, provenance: str) -> None:
    conn.execute(text("""INSERT INTO kb_corpora (corpus, description, n_docs, avgdl, provenance, updated_at)
                         VALUES (:c, :d, 0, 0, :p, now())
                         ON CONFLICT (corpus) DO UPDATE SET description = :d, provenance = :p"""),
                 {"c": _check_name(corpus, "corpus"), "d": description, "p": provenance})


def hnsw_name(corpus: str, embedder: str) -> str:
    return f"ix_hnsw_{_check_name(corpus, 'corpus')}_{_check_name(embedder, 'embedder')}".replace("-", "_")


def ensure_hnsw(conn: Connection, corpus: str, embedder: str, rebuild: bool = False) -> None:
    name = hnsw_name(corpus, embedder)
    if rebuild:
        conn.execute(text(f"DROP INDEX IF EXISTS {name}"))
    conn.execute(text(f"""CREATE INDEX IF NOT EXISTS {name} ON kb_embeddings
                          USING hnsw (embedding vector_cosine_ops)
                          WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION})
                          WHERE corpus = '{corpus}' AND embedder = '{embedder}'"""))


def insert_chunks(conn: Connection, corpus: str, chunks: Sequence[Chunk], vectors: dict[str, np.ndarray]) -> None:
    """Insert chunks in order (their ids keep the order, which breaks score ties), their BM25 terms
    and one vector per embedder."""
    for name in vectors:
        _check_name(name, "embedder")
    for i, c in enumerate(chunks):
        toks = tokenize(c.text)
        pk = conn.execute(text("""INSERT INTO kb_chunks (corpus, chunk_id, doc_type, chunk, text, n_tokens, created_at)
                                  VALUES (:corpus, :cid, :dt, CAST(:chunk AS jsonb), :text, :n, now())
                                  RETURNING id"""),
                          {"corpus": corpus, "cid": c.chunk_id, "dt": c.doc_type,
                           "chunk": json.dumps(c.model_dump(mode="json")), "text": c.text, "n": len(toks)}).scalar_one()
        tf = Counter(toks)
        if tf:
            conn.execute(text("INSERT INTO kb_terms (chunk_pk, term, corpus, tf) VALUES (:pk, :t, :c, :tf)"),
                         [{"pk": pk, "t": t, "c": corpus, "tf": n} for t, n in tf.items()])
        for name, vecs in vectors.items():
            conn.execute(text("""INSERT INTO kb_embeddings (chunk_pk, embedder, corpus, embedding)
                                 VALUES (:pk, :e, :c, CAST(:v AS vector))"""),
                         {"pk": pk, "e": name, "c": corpus, "v": _vec(vecs[i])})


def refresh_bm25(conn: Connection, corpus: str) -> None:
    """Recompute the corpus document count, mean length and BM25 idf of every term."""
    n_docs, total = conn.execute(text("SELECT count(*), coalesce(sum(n_tokens), 0) FROM kb_chunks WHERE corpus = :c"),
                                 {"c": corpus}).one()
    df: dict[str, int] = dict(conn.execute(text("SELECT term, count(*) FROM kb_terms WHERE corpus = :c GROUP BY term"),
                           {"c": corpus}).all())
    idf = bm25_idf(df, n_docs)
    conn.execute(text("DELETE FROM kb_term_idf WHERE corpus = :c"), {"c": corpus})
    if idf:
        conn.execute(text("INSERT INTO kb_term_idf (corpus, term, idf) VALUES (:c, :t, :i)"),
                     [{"c": corpus, "t": t, "i": v} for t, v in idf.items()])
    conn.execute(text("UPDATE kb_corpora SET n_docs = :n, avgdl = :a, updated_at = now() WHERE corpus = :c"),
                 {"n": n_docs, "a": (total / n_docs) if n_docs else 0.0, "c": corpus})


def build_corpus(engine: Engine, corpus: str, chunks: Sequence[Chunk], embedders: Sequence[str], description: str,
                 provenance: str, batch: int = 256) -> int:
    """Replace a corpus with `chunks` (idempotent seed). Returns the number of chunks written."""
    vectors = {name: embedder_for(name).encode([c.text for c in chunks]) for name in embedders}
    with engine.begin() as conn:
        ensure_corpus(conn, corpus, description, provenance)
        conn.execute(text("DELETE FROM kb_chunks WHERE corpus = :c"), {"c": corpus})
        for start in range(0, len(chunks), batch):
            insert_chunks(conn, corpus, chunks[start:start + batch],
                          {n: v[start:start + batch] for n, v in vectors.items()})
        for name in embedders:          # built once over the whole corpus, with the current parameters
            ensure_hnsw(conn, corpus, name, rebuild=True)
        refresh_bm25(conn, corpus)
    return len(chunks)
