"""Runtime guard that keeps evaluation cases out of the knowledge base (constraint C2).

Chunks added at runtime (e.g. human-approved incidents) are checked against the eval case IDs and
text. A write is blocked if it contains an eval ID, shares a 10-word sequence with an eval case, or
contains any single eval field verbatim after normalisation (a description, symptom, log line or
attachment line of at least FIELD_MIN_CHARS characters and FIELD_MIN_TOKENS words). The field check catches short cases whose
fields are too short, or too far apart once formatted, to form a 10-word sequence.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache

from rootline.config import EVAL_DIR
from rootline.retrieval.models import Chunk

SHINGLE = 10
FIELD_MIN_CHARS = 20
FIELD_MIN_TOKENS = 4      # shorter fields are generic phrases ("cooling capacity normal")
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


_TIMESTAMP = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*")


def _norm(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower()))


def _log_lines(log: str) -> list[str]:
    """Log lines without their leading timestamp (so a re-dated copy still matches)."""
    return [_TIMESTAMP.sub("", ln) for ln in str(log).splitlines() if ln.strip()]


@lru_cache(maxsize=1)
def _eval_incidents() -> tuple[tuple[str, str, frozenset[str], frozenset[str]], ...]:
    """(machine_id, error_code, normalised symptoms, normalised log lines) per eval case."""
    out = []
    for path in sorted(EVAL_DIR.glob("cases_*.json")):
        for case in json.loads(path.read_text()).get("cases", []):
            inp = case.get("input", {})
            out.append((str(inp.get("machine_id") or "").upper(), str(inp.get("error_code") or "").upper(),
                        frozenset(n for n in (_norm(s) for s in inp.get("symptoms", [])) if n),
                        frozenset(n for n in (_norm(ln) for ln in _log_lines(inp.get("log_excerpt", ""))) if n)))
    return tuple(out)


def incident_leakage_problems(record: dict) -> list[str]:
    """Extra check for a new incident record: same machine and error code as an eval case plus any
    shared symptom or log line (whatever its length, timestamps ignored) means it is that case."""
    machine = str(record.get("machine_id") or "").upper()
    code = str(record.get("error_code") or "").upper()
    symptoms = {_norm(s) for s in record.get("symptoms") or []} - {""}
    logs = {_norm(ln) for ln in _log_lines(record.get("log_excerpt", ""))} - {""}
    for m, c, ev_symptoms, ev_logs in _eval_incidents():
        if (m, c) == (machine, code) and (symptoms & ev_symptoms or logs & ev_logs):
            return ["matches an evaluation case (same machine and code, shared symptom or log line)"]
    return []


@lru_cache(maxsize=1)
def _eval_fields() -> frozenset[str]:
    fields: set[str] = set()
    for path in sorted(EVAL_DIR.glob("cases_*.json")):
        for case in json.loads(path.read_text()).get("cases", []):
            inp = case.get("input", {})
            parts = [inp.get("description", ""), *inp.get("symptoms", []),
                     *str(inp.get("log_excerpt", "")).splitlines()]
            for a in inp.get("attachments", []):
                parts += str(a.get("content", "")).splitlines()
            fields |= {n for n in (_norm(p) for p in parts)
                       if len(n) >= FIELD_MIN_CHARS and len(n.split()) >= FIELD_MIN_TOKENS}
    return frozenset(fields)


def leakage_problems(texts: Iterable[str]) -> list[str]:
    ids, shingles = _eval_fingerprint()
    fields = _eval_fields()
    problems = []
    for text in texts:
        norm = f" {_norm(text)} "
        if "EVAL-" in text or any(i in text for i in ids):
            problems.append("contains an evaluation case id")
        elif _shingles(text) & shingles:
            problems.append("shares text with an evaluation case")
        elif any(f" {f} " in norm for f in fields):
            problems.append("contains a field of an evaluation case verbatim")
    return problems


def assert_no_eval_leakage(chunks: Iterable[Chunk]) -> None:
    for chunk in chunks:
        problems = leakage_problems([chunk.text])
        if problems:
            raise EvalLeakageError(f"refusing to add {chunk.chunk_id} to the knowledge base: {problems[0]}")
