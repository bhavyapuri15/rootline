"""Runtime guard that keeps evaluation cases out of the knowledge base (constraint C2).

Chunks added at runtime (e.g. human-approved incidents) are checked against the eval case IDs and
text: any shared 10-word sequence or eval ID blocks the write.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache

from rootline.config import EVAL_DIR
from rootline.retrieval.models import Chunk

SHINGLE = 10
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


class EvalLeakageError(ValueError):
    pass


def _shingles(text: str, n: int = SHINGLE) -> set[tuple[str, ...]]:
    toks = _TOKEN.findall(text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


@lru_cache(maxsize=1)
def _eval_fingerprint() -> tuple[frozenset[str], frozenset[tuple[str, ...]]]:
    ids: set[str] = set()
    shingles: set[tuple[str, ...]] = set()
    for path in sorted(EVAL_DIR.glob("cases_*.json")):
        for case in json.loads(path.read_text()).get("cases", []):
            ids.add(case["case_id"])
            inp = case.get("input", {})
            texts = [inp.get("description", ""), inp.get("log_excerpt", ""), " ; ".join(inp.get("symptoms", [])),
                     *(a.get("content", "") for a in inp.get("attachments", []))]
            for t in texts:
                shingles |= _shingles(t)
    return frozenset(ids), frozenset(shingles)


def leakage_problems(texts: Iterable[str]) -> list[str]:
    ids, shingles = _eval_fingerprint()
    problems = []
    for text in texts:
        if "EVAL-" in text or any(i in text for i in ids):
            problems.append("contains an evaluation case id")
        elif _shingles(text) & shingles:
            problems.append("shares text with an evaluation case")
    return problems


def assert_no_eval_leakage(chunks: Iterable[Chunk]) -> None:
    for chunk in chunks:
        problems = leakage_problems([chunk.text])
        if problems:
            raise EvalLeakageError(f"refusing to add {chunk.chunk_id} to the knowledge base: {problems[0]}")
