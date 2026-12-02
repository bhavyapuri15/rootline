"""D3 - Loghub HDFS_v1: block sessions labelled Normal / Anomaly.

A session is every log line that mentions one block id. Sessions are split by time on their first
timestamp, then purged: a train (dev) session with any line at or after the first dev (test)
session start is dropped, so no line from a later period reaches an earlier split.

Scanning the 11.2M-line log takes a few seconds; the per-block summary is cached under var/ and
tied to the SHA-256 of the pinned zip. The zip's preprocessed/HDFS.log_templates.csv was mined
from the whole log, test period included, so it is not extracted and must not be used; templates
are learned from train sessions only.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from rootline.datasets.registry import HDFS, RAW_DIR
from rootline.datasets.splits import Record

EXTRACT_DIR = HDFS.raw_dir / "extracted"
LOG_FILE = EXTRACT_DIR / "HDFS.log"
LABEL_FILE = EXTRACT_DIR / "preprocessed" / "anomaly_label.csv"
PROCESSED_DIR = RAW_DIR.parent / "processed"
SESSIONS_CACHE = PROCESSED_DIR / "hdfs_v1_sessions.csv"
SUMMARY_CACHE = PROCESSED_DIR / "hdfs_v1_summary.json"
_MARKER = EXTRACT_DIR / ".source_sha256"
_BLOCK = re.compile(rb"blk_-?\d+")
_FMT = "%y%m%d %H%M%S"


@dataclass(frozen=True)
class Session:
    block_id: str
    first_seen: str          # "081109 203518" as in the log (yyMMdd HHmmss)
    last_seen: str
    lines: int
    label: str               # Normal | Anomaly

    @property
    def first_seen_dt(self) -> datetime:
        return datetime.strptime(self.first_seen, _FMT)

    @property
    def last_seen_dt(self) -> datetime:
        return datetime.strptime(self.last_seen, _FMT)


def _source_sha() -> str:
    return HDFS.files[0].sha256


def extract() -> None:
    if LOG_FILE.exists() and LABEL_FILE.exists() and _MARKER.exists() and _MARKER.read_text() == _source_sha():
        return
    members = ("HDFS.log", "preprocessed/anomaly_label.csv")
    with zipfile.ZipFile(HDFS.raw_dir / HDFS.files[0].name) as z:
        for member in members:
            z.extract(member, EXTRACT_DIR)
    # anything else under extracted/ (e.g. whole-log templates from an earlier full unzip) is removed
    keep = {EXTRACT_DIR / m for m in members}
    for p in sorted(EXTRACT_DIR.rglob("*"), reverse=True):
        if p.is_file() and p not in keep:
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    _MARKER.write_text(_source_sha())


def _scan_log() -> tuple[dict[str, list[Any]], dict[str, Any]]:
    seen: dict[str, list[Any]] = {}
    n_lines = 0
    first_ts = last_ts = ""
    with LOG_FILE.open("rb") as fh:
        for line in fh:
            ts = line[:13].decode("ascii")
            n_lines += 1
            first_ts = first_ts or ts
            last_ts = ts
            for b in set(_BLOCK.findall(line)):
                entry = seen.get(b.decode("ascii"))
                if entry is None:
                    seen[b.decode("ascii")] = [ts, ts, 1]
                else:
                    entry[1] = ts
                    entry[2] += 1
    summary = {"log_lines": n_lines, "log_bytes": LOG_FILE.stat().st_size, "first_timestamp": first_ts,
               "last_timestamp": last_ts}
    return seen, summary


def _cache_valid() -> bool:
    if not (SESSIONS_CACHE.exists() and SUMMARY_CACHE.exists()):
        return False
    return bool(json.loads(SUMMARY_CACHE.read_text()).get("source_sha256") == _source_sha())


def load() -> list[Session]:
    """All labelled sessions, in the order of anomaly_label.csv."""
    if _cache_valid():
        with SESSIONS_CACHE.open(newline="") as fh:
            return [Session(r["block_id"], r["first_seen"], r["last_seen"], int(r["lines"]), r["label"])
                    for r in csv.DictReader(fh)]
    extract()
    seen, summary = _scan_log()
    with LABEL_FILE.open(newline="", encoding="utf-8") as fh:
        labels = [(r["BlockId"], r["Label"]) for r in csv.DictReader(fh)]
    missing = [b for b, _ in labels if b not in seen]
    if missing:
        raise ValueError(f"{len(missing)} labelled blocks never appear in HDFS.log (e.g. {missing[0]})")
    sessions = [Session(b, seen[b][0], seen[b][1], seen[b][2], lab) for b, lab in labels]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with SESSIONS_CACHE.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["block_id", "first_seen", "last_seen", "lines", "label"])
        w.writerows((s.block_id, s.first_seen, s.last_seen, s.lines, s.label) for s in sessions)
    SUMMARY_CACHE.write_text(json.dumps({**summary, "source_sha256": _source_sha()}))
    return sessions


def log_summary() -> dict[str, Any]:
    """Line count, size and first/last timestamp of HDFS.log (computed by the same scan)."""
    load()
    data: dict[str, Any] = json.loads(SUMMARY_CACHE.read_text())
    data.pop("source_sha256", None)
    return data


def split_records(sessions: list[Session]) -> list[Record]:
    """Each block is its own group; ordering is by first-seen time (ties broken by block id)."""
    return [Record(id=s.block_id, group_key=s.block_id, content=s.block_id, label=s.label,
                   order_key=s.first_seen_dt) for s in sessions]
