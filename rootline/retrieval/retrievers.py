"""BM25, dense vector (FAISS) and hybrid (Reciprocal Rank Fusion) retrievers.

All retrievers implement the same `Retriever` interface: `search(query, k, doc_types)` returns
ranked `RetrievedChunk`s, each carrying a citation back to its source chunk.
"""

from __future__ import annotations

import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np

from rootline.config import EMBEDDING_MODEL, EMBEDDING_REVISION, RRF_K
from rootline.retrieval.models import Chunk, RetrievedChunk

_STOP = frozenset(
    "a an and are as at be but by for from has have in into is it its of on or that the then this to "
    "was were when while with without not no after before".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens. Compound tokens such as error codes are kept whole and also split."""
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        if "-" in tok or "." in tok:
            out.extend(p for p in re.split(r"[.\-]", tok) if p and p not in _STOP)
    return out


class Retriever(ABC):
    name: str = "base"
    min_score: float | None = None   # hits scoring at or below this are not returned

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks: list[Chunk] = list(chunks)

    @abstractmethod
    def _scores(self, query: str) -> np.ndarray:
        """One relevance score per chunk (higher is better)."""

    def add(self, chunks: Sequence[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._rebuild()

    def _rebuild(self) -> None:  # noqa: B027  # pragma: no cover - optional hook, overridden where an index exists
        pass

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None) -> list[RetrievedChunk]:
        if not self.chunks or not query.strip() or k <= 0:
            return []
        scores = self._scores(query)
        order = np.argsort(-scores, kind="stable")
        results: list[RetrievedChunk] = []
        for idx in order:
            if self.min_score is not None and scores[idx] <= self.min_score:
                break  # scores are sorted, everything after is weaker
            chunk = self.chunks[int(idx)]
            if doc_types and chunk.doc_type not in doc_types:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=float(scores[idx]), rank=len(results) + 1,
                                          retriever=self.name))
            if len(results) >= k:
                break
        return results


class BM25Retriever(Retriever):
    name = "bm25"
    min_score = 0.0  # a BM25 score of 0 means no query term matched: not a hit

    def __init__(self, chunks: Sequence[Chunk]):
        super().__init__(chunks)
        self._rebuild()

    def _rebuild(self) -> None:
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks]) if self.chunks else None

    def _scores(self, query: str) -> np.ndarray:
        assert self._bm25 is not None
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=float)


class Embedder:
    """Sentence-transformers model on CPU, returning L2-normalised vectors.

    Texts longer than the model window (256 word pieces for MiniLM) are embedded as overlapping
    windows of words and mean-pooled, so the end of a long manual section is not silently dropped.
    """

    _lock = threading.Lock()
    window_words = 150
    overlap_words = 30

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """`model_name` is a hub id (the pinned base model) or the directory of a fine-tuned model."""
        self.model_name = model_name

    @staticmethod
    @lru_cache(maxsize=2)
    def _model(name: str):
        from sentence_transformers import SentenceTransformer

        revision = EMBEDDING_REVISION if name == EMBEDDING_MODEL else None
        try:  # use the local cache without contacting the hub when the model is already present
            return SentenceTransformer(name, device="cpu", revision=revision, local_files_only=True)
        except OSError:
            return SentenceTransformer(name, device="cpu", revision=revision)

    def _windows(self, text: str) -> list[str]:
        words = text.split()
        if len(words) <= self.window_words:
            return [text]
        step = self.window_words - self.overlap_words
        return [" ".join(words[i:i + self.window_words]) for i in range(0, len(words) - self.overlap_words, step)]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        pieces: list[str] = []
        owners: list[int] = []
        for i, t in enumerate(texts):
            for w in self._windows(t):
                pieces.append(w)
                owners.append(i)
        with self._lock:
            vecs = self._model(self.model_name).encode(pieces, batch_size=32, normalize_embeddings=True,
                                                       show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        out = np.zeros((len(texts), vecs.shape[1]), dtype="float32")
        np.add.at(out, np.asarray(owners), vecs)
        out /= np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-12)
        return out


class VectorRetriever(Retriever):
    name = "vector"

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None):
        super().__init__(chunks)
        self.embedder = embedder or Embedder()
        self._rebuild()

    def _rebuild(self) -> None:
        import faiss

        self._index = None
        if not self.chunks:
            return
        vecs = self.embedder.encode([c.text for c in self.chunks])
        self._index = faiss.IndexFlatIP(vecs.shape[1])
        self._index.add(vecs)

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray | None = None) -> None:
        if not chunks:
            return
        if self._index is None:
            super().add(chunks)
            return
        vecs = vectors if vectors is not None else self.embedder.encode([c.text for c in chunks])
        self._index.add(vecs)
        self.chunks.extend(chunks)

    def _scores(self, query: str) -> np.ndarray:
        assert self._index is not None
        q = self.embedder.encode([query])
        sims, idx = self._index.search(q, len(self.chunks))
        scores = np.full(len(self.chunks), -np.inf)
        scores[idx[0]] = sims[0]
        return scores


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)), rank starting at 1."""

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = RRF_K, candidates: int = 50):
        if not retrievers:
            raise ValueError("hybrid retriever needs at least one retriever")
        super().__init__(retrievers[0].chunks)
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.candidates = candidates

    def add(self, chunks: Sequence[Chunk]) -> None:
        raise NotImplementedError("add chunks through KnowledgeIndex.add so all retrievers stay in sync")

    def _scores(self, query: str) -> np.ndarray:  # pragma: no cover - search() is overridden
        raise NotImplementedError

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None) -> list[RetrievedChunk]:
        if not query.strip() or k <= 0:
            return []
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        n = max(self.candidates, k)
        for r in self.retrievers:
            for hit in r.search(query, k=n, doc_types=doc_types):
                fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + hit.rank)
                by_id[hit.chunk_id] = hit.chunk
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [RetrievedChunk(chunk=by_id[cid], score=s, rank=i, retriever=self.name)
                for i, (cid, s) in enumerate(ranked, start=1)]


class Reranker(Protocol):
    name: str
    top_n: int

    def scores(self, query: str, texts: Sequence[str]) -> np.ndarray:
        """One relevance score per text (higher is better)."""
        ...


class RerankedRetriever(Retriever):
    """Takes the base retriever's top `reranker.top_n` hits and re-orders them by reranker score
    (ties keep the base order). Hits below the reranked top keep their base order after it, with
    scores continuing below the lowest reranked score."""

    name = "hybrid_rerank"

    def __init__(self, base: Retriever, reranker: Reranker):
        super().__init__(base.chunks)
        self.base = base
        self.reranker = reranker

    def add(self, chunks: Sequence[Chunk]) -> None:
        raise NotImplementedError("add chunks through KnowledgeIndex.add so all retrievers stay in sync")

    def _scores(self, query: str) -> np.ndarray:  # pragma: no cover - search() is overridden
        raise NotImplementedError

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None) -> list[RetrievedChunk]:
        if not query.strip() or k <= 0:
            return []
        hits = self.base.search(query, k=max(k, self.reranker.top_n), doc_types=doc_types)
        head, tail = hits[: self.reranker.top_n], hits[self.reranker.top_n:]
        if not head:
            return []
        s = np.asarray(self.reranker.scores(query, [h.chunk.text for h in head]), dtype=float)
        order = np.argsort(-s, kind="stable")
        ranked = [(head[int(i)].chunk, float(s[int(i)])) for i in order]
        floor = float(s.min())
        ranked += [(h.chunk, floor - j) for j, h in enumerate(tail, start=1)]
        return [RetrievedChunk(chunk=c, score=sc, rank=r, retriever=self.name)
                for r, (c, sc) in enumerate(ranked[:k], start=1)]


class SearchIndex(Protocol):
    """What the agent and the service need from a knowledge index: `KnowledgeIndex` (in memory) and
    `rootline.retrieval.pg.PgKnowledgeIndex` (Postgres) both provide it."""

    @property
    def chunks(self) -> list[Chunk]: ...

    def retriever(self, name: str) -> Retriever: ...

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None,
               retriever: str = "hybrid") -> list[RetrievedChunk]: ...

    def get(self, chunk_id: str) -> Chunk | None: ...

    def add(self, chunks: Sequence[Chunk]) -> list[Chunk]: ...

    @property
    def embedder(self) -> Embedder: ...      # the embedder of the vector leg


class KnowledgeIndex:
    """Holds the KB chunks and the three retrievers built over them.

    `add` and `search` share one lock, so a runtime add (e.g. an approved incident) is atomic with
    respect to searches: embeddings are computed first, then both indexes are updated together.
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None, reranker: Reranker | None = None):
        self._lock = threading.RLock()
        self.bm25 = BM25Retriever(chunks)
        self.vector = VectorRetriever(chunks, embedder=embedder)
        self.hybrid = HybridRetriever([self.bm25, self.vector])
        # optional M2 stage: "hybrid_rerank" re-scores the hybrid top candidates with a cross-encoder
        self.hybrid_rerank = RerankedRetriever(self.hybrid, reranker) if reranker is not None else None
        self._by_id = {c.chunk_id: c for c in chunks}

    @property
    def chunks(self) -> list[Chunk]:
        return self.bm25.chunks

    @property
    def embedder(self) -> Embedder:
        return self.vector.embedder

    def retriever(self, name: str) -> Retriever:
        options: dict[str, Retriever] = {"bm25": self.bm25, "vector": self.vector, "hybrid": self.hybrid}
        if self.hybrid_rerank is not None:
            options["hybrid_rerank"] = self.hybrid_rerank
        try:
            return options[name]
        except KeyError:
            raise ValueError(f"unknown retriever {name!r}") from None

    def search(self, query: str, k: int = 5, doc_types: Sequence[str] | None = None,
               retriever: str = "hybrid") -> list[RetrievedChunk]:
        with self._lock:
            return self.retriever(retriever).search(query, k=k, doc_types=doc_types)

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def add(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Add new chunks; returns the ones actually added. Re-adding identical content is a no-op,
        re-using an existing id with different content raises (ids are immutable citations)."""
        from rootline.retrieval.guard import assert_no_eval_leakage

        with self._lock:
            new: dict[str, Chunk] = {}
            for c in chunks:
                existing = self._by_id.get(c.chunk_id) or new.get(c.chunk_id)
                if existing is not None:
                    if existing.text != c.text:
                        raise ValueError(f"chunk id {c.chunk_id} already exists with different content")
                    continue
                new[c.chunk_id] = c
            added = list(new.values())
            if not added:
                return []
            assert_no_eval_leakage(added)
            vectors = self.vector.embedder.encode([c.text for c in added])  # may fail: nothing changed yet
            self.vector.add(added, vectors=vectors)
            self.bm25.add(added)
            self._by_id.update(new)
            return added
