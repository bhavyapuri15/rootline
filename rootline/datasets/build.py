"""Download, verify and split D1-D4. Used by `python -m rootline.datasets`."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rootline.datasets import failuresensoriq, hdfs, maintie, maintnet
from rootline.datasets.registry import SOURCES, RawFile, Source
from rootline.datasets.splits import (
    SPLITS,
    SPLITS_DIR,
    Record,
    build_manifest,
    build_split_files,
    group_split,
    near_duplicate_stats,
    time_split,
)

USER_AGENT = "rootline-dataset-fetch/1.0"


class ChecksumError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_file(src: Source, f: RawFile) -> None:
    path = src.raw_dir / f.name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m rootline.datasets download {src.key}`")
    if path.stat().st_size != f.size or sha256_file(path) != f.sha256:
        raise ChecksumError(f"{path} does not match the pinned SHA-256 {f.sha256}")


def download(src: Source) -> list[Path]:
    """Fetch every file of a source; an existing file must already match its pin."""
    src.raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for f in src.files:
        path = src.raw_dir / f.name
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            req = urllib.request.Request(f.url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
            tmp.rename(path)
        try:
            verify_file(src, f)
        except ChecksumError:
            path.rename(path.with_suffix(path.suffix + ".rejected"))
            raise
        out.append(path)
    return out


# --- split builders: each returns (file name -> bytes, manifest) ----------------------------

Built = tuple[dict[str, bytes], dict[str, Any]]


def _standard(key: str, records: list[Record], assignment: dict[str, str], method: str,
              ratios: tuple[float, float, float], notes: list[str], ids_only: bool = False,
              extra: dict[str, Any] | None = None) -> Built:
    files = build_split_files(records, assignment, ids_only=ids_only)
    if not ids_only:
        extra = {**(extra or {}), "near_duplicates": near_duplicate_stats(records, assignment)}
    return files, build_manifest(key, records, assignment, files, method=method, ratios=ratios, notes=notes,
                                 extra=extra)


def build_maintnet() -> Built:
    ratios = (0.7, 0.1, 0.2)
    loaded = maintnet.load()
    records = maintnet.split_records(loaded)
    return _standard("maintnet", records, group_split(records, ratios), "group split by normalised problem text",
                     ratios, ["no timestamps in the source, so no time-based split is possible",
                              "label = issue type mapped from the annotated problem-type tag (ISSUE_RULES); "
                              "the rules were written from the tags of all records, test included, and define "
                              "ground truth only"],
                     extra={"source_stats": maintnet.stats(loaded)})


def build_maintie() -> Built:
    ratios = (0.6, 0.2, 0.2)
    gold_orders, silver_orders = maintie.load_gold(), maintie.load_silver()
    gold = maintie.split_records(gold_orders)
    assignment = group_split(gold, ratios)
    held_out = {r.group_key for r in gold if assignment[r.id] != "train"}
    silver_all = maintie.split_records(silver_orders)
    silver = [r for r in silver_all if r.group_key not in held_out]
    excluded = [r.id for r in silver_all if r.group_key in held_out]
    assignment.update({r.id: "train" for r in silver})
    records = gold + silver
    return _standard("maintie", records, assignment, "group split of gold by normalised text; silver is train only",
                     ratios, ["ratios apply to gold; silver adds to train",
                              "silver texts equal to a gold dev/test text are excluded (excluded_silver)",
                              "label column in the manifest = dominant top-level entity class (gold) or 'silver'"],
                     extra={"gold_records": len(gold), "silver_records": len(silver), "excluded_silver": excluded,
                            "source_stats": maintie.stats(gold_orders, silver_orders)})


def build_hdfs() -> Built:
    ratios = (0.7, 0.1, 0.2)
    sessions = hdfs.load()
    by_id = {s.block_id: s for s in sessions}
    all_records = hdfs.split_records(sessions)
    assignment = time_split(all_records, ratios)
    start = {sp: min(by_id[r.id].first_seen_dt for r in all_records if assignment[r.id] == sp) for sp in SPLITS}
    # purge: an earlier split must not contain a line logged at or after the next split starts
    nxt = {"train": start["dev"], "dev": start["test"]}
    purged = [r for r in all_records if assignment[r.id] in nxt and by_id[r.id].last_seen_dt >= nxt[assignment[r.id]]]
    purged_ids = {r.id for r in purged}
    records = [r for r in all_records if r.id not in purged_ids]
    kept = {r.id: assignment[r.id] for r in records}
    files = build_split_files(records, kept, ids_only=True)
    files["purged.txt"] = "".join(f"{r.id}\n" for r in purged).encode("utf-8")
    ranges = {sp: [min(by_id[i].first_seen for i, s in kept.items() if s == sp),
                   max(by_id[i].last_seen for i, s in kept.items() if s == sp)] for sp in SPLITS}
    purge_stats = {sp: {"sessions": sum(assignment[r.id] == sp for r in purged),
                        "anomalies": sum(assignment[r.id] == sp and r.label == "Anomaly" for r in purged)}
                   for sp in ("train", "dev")}
    manifest = build_manifest(
        "hdfs_v1", records, kept, files, method="time split by first timestamp of each block session, then purge",
        ratios=ratios,
        notes=["one record per block session; labels from preprocessed/anomaly_label.csv",
               "ratios apply before the purge: train/dev sessions with a line at or after the next split's first "
               "session start are dropped (purged.txt)",
               "split files list block ids only and are git-ignored (575k ids); the manifest pins their SHA-256",
               "preprocessed/HDFS.log_templates.csv was mined from the whole log and is not used"],
        extra={"labelled_sessions": len(all_records), "purged": purge_stats,
               "split_starts": {sp: start[sp].strftime("%y%m%d %H%M%S") for sp in SPLITS},
               "kept_time_range": ranges, "source_stats": {**hdfs.log_summary(),
                                                           "anomalies": sum(s.label == "Anomaly" for s in sessions)}})
    return files, manifest


def build_failuresensoriq() -> Built:
    ratios = (0.6, 0.2, 0.2)
    questions = failuresensoriq.load()
    records = failuresensoriq.split_records(questions)
    assignment = group_split(records, ratios)
    return _standard("failuresensoriq", records, assignment,
                     "group split by (asset, subject failure mode or sensor)", ratios,
                     ["single-correct subset (failuresensoriq_standard/all.jsonl)",
                      "every paraphrase of a question about one asset's failure mode or sensor shares a split",
                      "cross_direction_overlap: held-out questions whose answer fact is also a train answer, asked "
                      "from the other direction; reported, not removed",
                      "label column in the manifest = asset name"],
                     extra={"cross_direction_overlap": failuresensoriq.cross_direction_overlap(questions, assignment),
                            "source_stats": failuresensoriq.stats(questions)})


BUILDERS: dict[str, Callable[[], Built]] = {
    "maintnet": build_maintnet, "maintie": build_maintie, "hdfs_v1": build_hdfs,
    "failuresensoriq": build_failuresensoriq,
}


def check_split(key: str, built: Built, root: Path = SPLITS_DIR) -> list[str]:
    """Differences between a freshly built split and the files on disk (empty = reproducible).

    Git-ignored id lists (HDFS) that are missing are written from the fresh build, but only when
    the fresh manifest equals the committed one, so they always match the pinned hashes.
    """
    files, manifest = built
    problems = []
    manifest_path = root / key / "manifest.json"
    if not manifest_path.exists():
        return [f"{key}: manifest.json missing (run `python -m rootline.datasets split {key}`)"]
    on_disk = json.loads(manifest_path.read_text())
    if on_disk != json.loads(json.dumps(manifest)):
        return [f"{key}: manifest.json differs from a fresh build"]
    for name, data in files.items():
        path = root / key / name
        if name.endswith(".txt") and not path.exists():
            path.write_bytes(data)
    for name, data in files.items():
        path = root / key / name
        if not path.exists():
            problems.append(f"{key}: {name} missing")
        elif path.read_bytes() != data:
            problems.append(f"{key}: {name} differs from a fresh build")
    return problems


__all__ = ["BUILDERS", "SOURCES", "ChecksumError", "check_split", "download", "verify_file"]
