"""Leakage checks and guards for the real-world datasets (C2).

- split_problems(key): checks on the committed split files only (no raw data needed): ids,
  groups and content fingerprints are disjoint across splits, and every file matches the SHA-256
  in its manifest.
- text_problems(key): checks that need the raw data. Every field of every dev and test record
  (MaintNet problem and action, MaintIE text, FailureSensorIQ question) that does not also occur in
  a train record is looked for in the knowledge-base sources under data/: as a whole line, JSON
  string or table cell (>= 3 words), as a phrase inside the text (>= 4 words), and through shared
  8-word sequences. Also: no normalised text in more than one
  split, and (HDFS) no line of a train or dev session is logged at or after the next split starts.
- assert_train_only(key, ids): the guard that training and indexing code must call. Only train
  ids may enter a model, an index or the knowledge base; dev and test ids raise.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

from rootline.config import DATA_DIR
from rootline.datasets.splits import SPLITS, SPLITS_DIR, load_manifest, normalise, read_split_ids, read_split_rows

LINE_MIN_WORDS = 3       # a KB line equal to a held-out field
PHRASE_MIN_WORDS = 4     # a held-out field found inside the KB text
SHINGLE = 8              # shared word sequences for longer fields


class DatasetLeakageError(ValueError):
    pass


def _ids(key: str, split: str) -> frozenset[str]:
    return frozenset(read_split_ids(key, split))


def held_out_ids(key: str) -> frozenset[str]:
    """Ids of the dev and test splits."""
    return _ids(key, "dev") | _ids(key, "test")


def assert_train_only(key: str, ids: Iterable[str]) -> None:
    """Raise if any id is not in the train split (unknown ids raise too)."""
    train = _ids(key, "train")
    bad = sorted(i for i in ids if i not in train)
    if bad:
        held = held_out_ids(key)
        kind = "dev/test" if any(b in held for b in bad) else "unknown"
        raise DatasetLeakageError(f"{len(bad)} {kind} id(s) from {key} outside train, e.g. {bad[:3]}")


def split_problems(key: str, root: Path = SPLITS_DIR) -> list[str]:
    manifest = load_manifest(key, root)
    problems = []
    for name, sha in manifest["files"].items():
        path = root / key / name
        if not path.exists():
            problems.append(f"{key}: {name} missing (run `python -m rootline.datasets check {key}`)")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            problems.append(f"{key}: {name} does not match its manifest hash")
    if problems:
        return problems
    has_rows = all(f"{s}.csv" in manifest["files"] for s in SPLITS)
    cols = ("id", "group", "fingerprint") if has_rows else ("id",)
    seen: dict[str, dict[str, str]] = {c: {} for c in cols}
    for split in SPLITS:
        rows = read_split_rows(key, split, root) if has_rows else [{"id": i} for i in read_split_ids(key, split, root)]
        if len(rows) != manifest["splits"][split]["records"]:
            problems.append(f"{key}/{split}: {len(rows)} rows, manifest says {manifest['splits'][split]['records']}")
        ids_here = [r["id"] for r in rows]
        if len(set(ids_here)) != len(ids_here):
            problems.append(f"{key}/{split}: duplicate ids")
        for c in cols:
            for v in {r[c] for r in rows}:
                other = seen[c].setdefault(v, split)
                if other != split:
                    problems.append(f"{key}: {c} {v} in both {other} and {split}")
    return problems


# --- raw-data checks -------------------------------------------------------------------------

def _kb_files(data_dir: Path) -> list[Path]:
    """Every file the KB ingestion could read: supported suffixes, no dotfiles, no split files."""
    from rootline.retrieval.ingest import SUPPORTED_SUFFIXES

    splits_dir = data_dir / SPLITS_DIR.name
    return [p for p in sorted(data_dir.rglob("*"))
            if p.is_file() and splits_dir not in p.parents and p.suffix.lower() in SUPPORTED_SUFFIXES
            and not any(part.startswith(".") for part in p.relative_to(data_dir).parts)]


def _kb_texts(data_dir: Path) -> list[str]:
    out = []
    for p in _kb_files(data_dir):
        if p.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            out.append("\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages))
        else:
            out.append(p.read_text(encoding="utf-8"))
    return out


class _KBIndex:
    """Normalised view of every knowledge-base source file under data/ (split files excluded)."""

    def __init__(self, data_dir: Path):
        raw = _kb_texts(data_dir)
        # JSON strings and table cells count as their own lines: split on quotes and pipes too
        pieces = [seg for text in raw for line in text.splitlines() for seg in re.split(r'["|]', line)]
        self.lines = {n for n in (normalise(x) for x in pieces) if n}
        self.text = " " + " ".join(normalise(t) for t in raw) + " "
        toks = self.text.split()
        self.shingles = {tuple(toks[i:i + SHINGLE]) for i in range(len(toks) - SHINGLE + 1)}

    def contains(self, field: str) -> bool:
        n = normalise(field)
        words = n.split()
        if len(words) >= LINE_MIN_WORDS and n in self.lines:
            return True
        if len(words) >= PHRASE_MIN_WORDS and f" {n} " in self.text:
            return True
        return any(tuple(words[i:i + SHINGLE]) in self.shingles for i in range(len(words) - SHINGLE + 1))


def _fields(key: str) -> dict[str, list[str]]:
    """id -> the text fields of every record that appears in a split."""
    from rootline.datasets import failuresensoriq, maintie, maintnet

    if key == "maintnet":
        return {r.ident: [r.problem, r.action] for r in maintnet.load()}
    if key == "maintie":
        return {o.id: [o.text] for o in maintie.load_gold() + maintie.load_silver()}
    if key == "failuresensoriq":
        return {q.id: [q.question] for q in failuresensoriq.load()}
    raise KeyError(key)


def text_problems(key: str, data_dir: Path | None = None) -> list[str]:
    data_dir = data_dir or DATA_DIR
    if key == "hdfs_v1":
        return _hdfs_problems(data_dir)
    fields = _fields(key)
    split_of = {i: s for s in SPLITS for i in read_split_ids(key, s)}
    kb = _KBIndex(data_dir)
    problems = []
    # a held-out field identical to a train field (e.g. the action "REMOVED & REPLACED GASKET.") may
    # legitimately be in the KB through the train record, so only fields unique to dev/test count
    train_fields = {normalise(f) for i, s in split_of.items() if s == "train" for f in fields[i]}

    def leaked(i: str) -> bool:
        return any(normalise(f) not in train_fields and kb.contains(f) for f in fields[i])

    hits = [(i, s) for i, s in split_of.items() if s != "train" and leaked(i)]
    for s in ("dev", "test"):
        ids = [i for i, sp in hits if sp == s]
        if ids:
            problems.append(f"{key}: {len(ids)} {s} record(s) found in the knowledge base under data/, e.g. {ids[:3]}")
    by_text: dict[str, set[str]] = {}
    for i, s in split_of.items():
        by_text.setdefault(normalise(" ".join(fields[i])), set()).add(s)
    shared = [t for t, ss in by_text.items() if len(ss) > 1]
    if shared:
        problems.append(f"{key}: {len(shared)} normalised texts appear in more than one split, e.g. {shared[0][:60]!r}")
    return problems


def _hdfs_problems(data_dir: Path) -> list[str]:
    from rootline.datasets import hdfs

    by_id = {s.block_id: s for s in hdfs.load()}
    split_ids = {s: read_split_ids("hdfs_v1", s) for s in SPLITS}
    purged = (SPLITS_DIR / "hdfs_v1" / "purged.txt").read_text().split()
    problems = []
    covered = [i for ids in split_ids.values() for i in ids] + purged
    if len(covered) != len(set(covered)) or set(covered) != set(by_id):
        problems.append("hdfs_v1: splits plus purged ids do not cover each labelled session exactly once")
    start = {s: min(by_id[i].first_seen_dt for i in ids) for s, ids in split_ids.items()}
    last = {s: max(by_id[i].last_seen_dt for i in ids) for s, ids in split_ids.items()}
    if not (last["train"] < start["dev"] and last["dev"] < start["test"]):
        problems.append("hdfs_v1: a train or dev session has a line logged at or after the next split starts")
    kb_blocks = {m for text in _kb_texts(data_dir) for m in re.findall(r"blk_-?\d+", text)}
    leaked = kb_blocks & (set(split_ids["dev"]) | set(split_ids["test"]))
    if leaked:
        problems.append(f"hdfs_v1: {len(leaked)} dev/test block id(s) found in the knowledge base under data/")
    return problems
