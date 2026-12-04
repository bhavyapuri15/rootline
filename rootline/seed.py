"""One-command seed loader: `python -m rootline.seed` (or `make seed`).

Applies the migrations, then loads every corpus into the Postgres knowledge index and the review
store. Only train data enters an index (C2); each dataset corpus is checked against its split ids:

| corpus                | source                                                         | embedders          |
|-----------------------|----------------------------------------------------------------|--------------------|
| kb                    | D5 synthetic KB: manuals and seed incidents under data/         | base               |
| maintnet-train        | D1 MaintNet train records with their issue type                  | base, finetuned    |
| maintie-train         | D2 MaintIE train gold work orders (few-shot extraction examples) | base               |
| hdfs-templates        | D3 HDFS log templates mined from train lines by M3               | base               |
| failuresensoriq-train | D4 facts stated by FailureSensorIQ train answers                 | base, finetuned    |

Demo users are created when ROOTLINE_SEED_ENGINEER_PASSWORD / ROOTLINE_SEED_REVIEWER_PASSWORD are
set. Re-running replaces each corpus (idempotent).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import rootline  # noqa: F401  (single-threaded OpenMP before torch loads)
from rootline.config import INCIDENTS_FILE, LOG_DETECTOR_DIR, MANUALS_DIR, db_url
from rootline.retrieval.models import Chunk


@dataclass(frozen=True)
class CorpusSpec:
    corpus: str
    dataset: str
    description: str
    embedders: tuple[str, ...]
    load: Callable[[], list[Chunk]]


def _kb() -> list[Chunk]:
    from rootline.retrieval import load_knowledge_base

    return load_knowledge_base()      # data/ only; eval cases are never under data/ (test_no_leakage)


def _maintnet() -> list[Chunk]:
    from rootline.agent.task_agent import IssueTypeTask

    return IssueTypeTask().knowledge_base()          # asserts train-only ids


def _failuresensoriq() -> list[Chunk]:
    from rootline.agent.task_agent import FailureReasoningTask

    return FailureReasoningTask().knowledge_base()   # facts of train answers (asserts train-only ids)


def _maintie() -> list[Chunk]:
    from rootline.datasets import maintie
    from rootline.datasets.leakage import assert_train_only
    from rootline.datasets.splits import read_split_ids

    train_ids = set(read_split_ids("maintie", "train"))
    gold = [o for o in maintie.load_gold() if o.id in train_ids]
    assert_train_only("maintie", [o.id for o in gold])
    return [Chunk(chunk_id=o.id, text=o.text, source="maintie-train", doc_type="record") for o in gold]


def _hdfs_templates() -> list[Chunk]:
    meta = json.loads((LOG_DETECTOR_DIR / "meta.json").read_text())
    return [Chunk(chunk_id=f"HDFS-T{i:03d}", text=t, source="hdfs_v1-train-templates", doc_type="log_template",
                  metadata={"template_index": i}) for i, t in enumerate(meta["templates"])]


CORPORA: dict[str, CorpusSpec] = {s.corpus: s for s in (
    CorpusSpec("kb", "D5", "Synthetic KB: manuals and seed incidents (data/)", ("base",), _kb),
    CorpusSpec("maintnet-train", "D1", "MaintNet train records with issue type", ("base", "finetuned"), _maintnet),
    CorpusSpec("maintie-train", "D2", "MaintIE train gold work orders", ("base",), _maintie),
    CorpusSpec("hdfs-templates", "D3", "HDFS log templates mined from train lines (M3)", ("base",), _hdfs_templates),
    CorpusSpec("failuresensoriq-train", "D4", "FailureSensorIQ facts from train answers", ("base", "finetuned"),
               _failuresensoriq),
)}


def seed(url: str, corpora: list[str] | None = None, progress: Callable[[str], None] = print) -> dict[str, int]:
    from sqlalchemy import create_engine

    from rootline.db.store import Store
    from rootline.retrieval.pg import build_corpus

    store = Store(url)                                   # applies the migrations
    engine = create_engine(url, pool_pre_ping=True)
    counts: dict[str, int] = {}
    for name in corpora or list(CORPORA):
        spec = CORPORA[name]
        start = time.perf_counter()
        chunks = spec.load()
        prov = "seed:synthetic" if spec.dataset == "D5" else f"seed:{spec.dataset}:train"
        counts[name] = build_corpus(engine, spec.corpus, chunks, spec.embedders, spec.description, provenance=prov)
        store.audit("system", "seed_corpus", "corpus", name, f"seed:{spec.dataset}", chunks=counts[name],
                    embedders=list(spec.embedders))
        progress(f"{name}: {counts[name]} chunks in {time.perf_counter() - start:.0f}s")
        if name == "kb":
            store.seed(INCIDENTS_FILE, MANUALS_DIR, chunks)
    from rootline.auth import create_user

    for role in ("engineer", "reviewer"):
        password = os.getenv(f"ROOTLINE_SEED_{role.upper()}_PASSWORD")
        if password:
            create_user(store, role, role, password, replace=True)
            progress(f"user {role!r} ({role})")
    engine.dispose()
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpora", nargs="*", help=f"default: all of {', '.join(CORPORA)}")
    args = ap.parse_args(argv)
    unknown = [c for c in args.corpora if c not in CORPORA]
    if unknown:
        ap.error(f"unknown corpus {unknown[0]!r}")
    seed(db_url(), args.corpora or None)


if __name__ == "__main__":
    main()
