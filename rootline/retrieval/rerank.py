"""M2 - optional cross-encoder reranking after hybrid retrieval.

The pretrained `cross-encoder/ms-marco-MiniLM-L6-v2` (pinned revision, not fine-tuned) scores each
(query, candidate text) pair jointly; `KnowledgeIndex(..., reranker=CrossEncoderReranker())` adds the
"hybrid_rerank" retriever, which re-orders the hybrid top `top_n`.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from rootline.config import RERANKER_MODEL, RERANKER_REVISION


@lru_cache(maxsize=1)
def _cross_encoder(name: str, revision: str) -> Any:
    from sentence_transformers import CrossEncoder

    try:  # the local cache first, without contacting the hub
        return CrossEncoder(name, revision=revision, device="cpu", local_files_only=True)
    except OSError:
        return CrossEncoder(name, revision=revision, device="cpu")


class CrossEncoderReranker:
    name = "ms-marco-MiniLM-L6-v2"
    _lock = threading.Lock()

    def __init__(self, top_n: int = 20, model_name: str = RERANKER_MODEL, revision: str = RERANKER_REVISION,
                 max_chars: int = 2000):
        self.top_n = top_n
        self.model_name, self.revision = model_name, revision
        self.max_chars = max_chars

    def scores(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        pairs = [(query[: self.max_chars], t[: self.max_chars]) for t in texts]
        with self._lock:
            out = _cross_encoder(self.model_name, self.revision).predict(pairs, batch_size=32, show_progress_bar=False)
        return np.asarray(out, dtype=float)
