"""Deterministic train/dev/test splits and the committed split files under data/splits/.

Layout per dataset (data/splits/<key>/):
- manifest.json : how the split was made (method, seed, ratios, source pins), per-split counts and
                  label distributions, and the SHA-256 of every split file
- <split>.csv   : one row per record: id, group, fingerprint (committed)
- <split>.txt   : ids only, for datasets too large to commit row files (HDFS); git-ignored, rebuilt
                  by `python -m rootline.datasets split`, and checked against the manifest hashes

`group` is a hash of the key that ties records together (repeated text, the same question):
records in one group always land in the same split. `fingerprint` is a hash of the record's
normalised content, so leakage between splits can be tested without the raw text.
Only ids and hashes are written here - no dataset text, so nothing in data/splits/ is ingestible.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rootline.config import DATA_DIR

SPLITS_DIR = DATA_DIR / "splits"
SPLITS = ("train", "dev", "test")
SEED = 0


@dataclass(frozen=True)
class Record:
    """A dataset record reduced to what splitting and leakage checks need."""

    id: str
    group_key: str                      # records with the same key share a split
    content: str                        # normalised content used for the fingerprint
    label: str | None = None            # label used for distribution reporting only
    order_key: Any = None               # time-based splits sort by this
    similarity_text: str | None = None  # text compared for near-duplicates (default: group_key)
    extra: dict[str, Any] = field(default_factory=dict)


def normalise(text: str) -> str:
    """Lower-case, map every digit run to 0, drop punctuation, collapse whitespace.

    Mapping digits makes "#2 intake is leaking" and "#3 intake is leaking" the same group, so
    near-identical records cannot sit on both sides of a split.
    """
    text = re.sub(r"\d+", "0", text.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def digest(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def group_split(records: Sequence[Record], ratios: tuple[float, float, float], seed: int = SEED) -> dict[str, str]:
    """Assign whole groups to train/dev/test.

    Groups are sorted, shuffled with `random.Random(seed)` (stable across Python versions), then
    filled into test, then dev, then train until each reaches its target share of records. Filling
    the small splits first keeps them close to their target size.
    """
    assert abs(sum(ratios) - 1.0) < 1e-9
    sizes = Counter(r.group_key for r in records)
    groups = sorted(sizes)
    random.Random(seed).shuffle(groups)
    total = len(records)
    targets = {"test": ratios[2] * total, "dev": ratios[1] * total}
    assigned: dict[str, str] = {}
    filled = Counter[str]()
    for g in groups:
        split = "train"
        for s in ("test", "dev"):
            if filled[s] + sizes[g] / 2 <= targets[s]:
                split = s
                break
        assigned[g] = split
        filled[split] += sizes[g]
    return {r.id: assigned[r.group_key] for r in records}


def time_split(records: Sequence[Record], ratios: tuple[float, float, float]) -> dict[str, str]:
    """Chronological split: the earliest records train, the latest test. Ties break on id."""
    ordered = sorted(records, key=lambda r: (r.order_key, r.id))
    n = len(ordered)
    n_train = round(ratios[0] * n)
    n_dev = round(ratios[1] * n)
    out = {}
    for i, r in enumerate(ordered):
        out[r.id] = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return out


NEAR_DUP_JACCARD = 0.8


def _token_set(key: str) -> frozenset[str]:
    return frozenset(t for t in key.split() if t != "0")


def near_duplicate_stats(records: Sequence[Record], assignment: dict[str, str],
                         threshold: float = NEAR_DUP_JACCARD) -> dict[str, Any]:
    """How many dev/test records have a train record whose text (similarity_text, else the group
    key) is a near-duplicate
    (token-set Jaccard >= threshold; digits ignored). Exact repeats are already grouped; this
    measures the remaining template-level similarity, which is reported, not removed."""
    def text(r: Record) -> str:
        return r.similarity_text if r.similarity_text is not None else r.group_key

    train = {_token_set(text(r)) for r in records if assignment[r.id] == "train"}
    train.discard(frozenset())
    out: dict[str, Any] = {"threshold": threshold}
    for split in ("dev", "test"):
        rows = [r for r in records if assignment[r.id] == split]
        hits = 0
        for r in rows:
            t = _token_set(text(r))
            if t and any(len(t & u) / len(t | u) >= threshold for u in train):
                hits += 1
        out[split] = {"records": len(rows), "with_train_near_duplicate": hits}
    return out


# --- writing and reading split files ---------------------------------------------------------

def _csv_bytes(rows: Iterable[Record]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "group", "fingerprint"])
    for r in rows:
        w.writerow([r.id, digest(r.group_key, 12), digest(r.content)])
    return buf.getvalue().encode("utf-8")


def _txt_bytes(rows: Iterable[Record]) -> bytes:
    return "".join(f"{r.id}\n" for r in rows).encode("utf-8")


def build_split_files(records: Sequence[Record], assignment: dict[str, str], *, ids_only: bool = False
                      ) -> dict[str, bytes]:
    """Split file name -> content. Rows keep the dataset's own record order."""
    ext = "txt" if ids_only else "csv"
    render = _txt_bytes if ids_only else _csv_bytes
    return {f"{s}.{ext}": render(r for r in records if assignment[r.id] == s) for s in SPLITS}


def build_manifest(source_key: str, records: Sequence[Record], assignment: dict[str, str],
                   files: dict[str, bytes], *, method: str, ratios: tuple[float, float, float],
                   notes: Sequence[str] = (), extra: dict[str, Any] | None = None) -> dict[str, Any]:
    from rootline.datasets.registry import SOURCES

    src = SOURCES[source_key]
    per_split: dict[str, Any] = {}
    for s in SPLITS:
        rows = [r for r in records if assignment[r.id] == s]
        labels = Counter(r.label if r.label is not None else "<unlabelled>" for r in rows)
        per_split[s] = {"records": len(rows), "groups": len({r.group_key for r in rows}),
                        "labels": dict(sorted(labels.items(), key=lambda kv: (-kv[1], kv[0])))}
    return {
        "dataset": src.dataset, "key": src.key, "title": src.title, "source_version": src.version,
        "source_files": {f.name: f.sha256 for f in src.files},
        "method": method, "seed": SEED, "ratios": dict(zip(SPLITS, ratios, strict=True)),
        "records": len(records), "splits": per_split,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
        "notes": list(notes), **(extra or {}),
    }


def write_split(key: str, files: dict[str, bytes], manifest: dict[str, Any], root: Path = SPLITS_DIR) -> Path:
    out = root / key
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return out


def load_manifest(key: str, root: Path = SPLITS_DIR) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((root / key / "manifest.json").read_text())
    return data


def read_split_rows(key: str, split: str, root: Path = SPLITS_DIR) -> list[dict[str, str]]:
    """Rows of a committed split CSV (id, group, fingerprint)."""
    with (root / key / f"{split}.csv").open(newline="") as fh:
        return list(csv.DictReader(fh))


def read_split_ids(key: str, split: str, root: Path = SPLITS_DIR) -> list[str]:
    d = root / key
    if (d / f"{split}.csv").exists():
        return [r["id"] for r in read_split_rows(key, split, root)]
    path = d / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m rootline.datasets split {key}`")
    return path.read_text().split()
