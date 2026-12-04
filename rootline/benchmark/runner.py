"""Run every system over an eval split and write eval/results/<timestamp>/.

Output files:
- config.json         model, seed, temperature, prices, systems, git commit, split
- outputs/<system>.jsonl   one line per case: the system's raw output, trace summary and scored row
- metrics.json        per-system metrics (see rootline/benchmark/metrics.py) and per-case rows
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rootline.agent import IncidentInput
from rootline.benchmark.metrics import DETERMINISTIC_METRICS, score_case, summarise
from rootline.benchmark.systems import System, build_systems
from rootline.config import EVAL_DIR, ROOT, LLMSettings
from rootline.evaluation import _git_commit, load_cases
from rootline.llm.client import LLMClient, get_llm
from rootline.retrieval import KnowledgeIndex, load_knowledge_base

RESULTS_DIR = EVAL_DIR / "results"
SUITE_MARKER = "metrics.json"


def case_nonce(seed: int, case_id: str) -> str:
    """Prompt delimiter nonce fixed per case so a re-run sends byte-identical prompts."""
    return hashlib.sha256(f"{seed}:{case_id}".encode()).hexdigest()[:8]


def code_fingerprint() -> str:
    """SHA-256 over the evaluated source (rootline/, eval/*.py, the Modelfile): identifies the exact code
    of a run even when it was not committed yet."""
    h = hashlib.sha256()
    files = sorted([*(ROOT / "rootline").rglob("*.py"), *(EVAL_DIR).rglob("*.py"), EVAL_DIR / "ollama" / "Modelfile"])
    for f in files:
        if f.is_file():
            h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def data_fingerprint() -> str:
    """SHA-256 over the KB sources (data/, without the dataset split files) and the eval case files."""
    h = hashlib.sha256()
    splits = ROOT / "data" / "splits"
    for f in sorted([*(ROOT / "data").rglob("*"), *EVAL_DIR.glob("cases_*.json")]):
        if f.is_file() and splits not in f.parents:
            h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def model_digest(settings: LLMSettings) -> str | None:
    """Digest of the served model when the endpoint is a local Ollama server (tags are mutable)."""
    import httpx
    root = settings.base_url.rstrip("/").removesuffix("/v1")
    try:
        tags = httpx.get(f"{root}/api/tags", timeout=5).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return None
    names = {settings.model, f"{settings.model}:latest"}
    return next((m.get("digest") for m in tags if m.get("name") in names or m.get("model") in names), None)


def _trap_cause(index: KnowledgeIndex, case: dict[str, Any]) -> str | None:
    trap = case.get("trap_incident_id")
    chunk = index.get(trap) if trap else None
    return chunk.metadata.get("root_cause_id") if chunk else None


def run_suite(split: str = "test", systems: list[str] | None = None, limit: int | None = None,
              out_root: Path = RESULTS_DIR, llm: LLMClient | None = None, offline: bool = False,
              price_in: float = 0.0, price_out: float = 0.0, note: str = "",
              progress=print, prefix: str = "", log_analyzer: Any = None, index: Any = None) -> Path:
    """`index` defaults to an in-memory index of the curated seed KB (the eval gate passes the
    Postgres index of the same KB)."""
    cases = load_cases(split)[:limit] if limit else load_cases(split)
    index = index if index is not None else KnowledgeIndex(load_knowledge_base())   # the curated seed KB only
    settings = LLMSettings()
    if llm is None and not offline:
        llm = get_llm(settings)
        if llm is None:
            raise SystemExit("No LLM configured (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL in .env); "
                             "pass --offline to run only the non-LLM reference system.")
    chosen: list[System] = [s for s in build_systems(index, None if offline else llm, log_analyzer)
                            if systems is None or s.name in systems]
    if not chosen:
        raise SystemExit(f"no systems selected from {systems}")
    if llm is not None and not offline:
        llm.complete("Reply with {}.", "{}", max_tokens=5)   # load the model before anything is timed

    now = datetime.now(UTC)
    out = out_root / f"{prefix}{now.strftime('%Y%m%dT%H%M%SZ')}"
    (out / "outputs").mkdir(parents=True, exist_ok=False)
    config = {
        "notice": "Synthetic evaluation of the Rootline prototype. All cases and KB documents are synthetic.",
        "split": split, "case_ids": [c["case_id"] for c in cases], "created_at": now.isoformat(),
        "git_commit": _git_commit(), "code_sha256": code_fingerprint(), "note": note,
        "llm": None if offline or llm is None else {"provider": llm.provider, "model": llm.model,
                                                    "temperature": 0.0, "seed": settings.seed,
                                                    "digest": model_digest(settings) if settings.configured
                                                    else None},
        "data_sha256": data_fingerprint(),
        "seed": settings.seed, "price_per_million_tokens_usd": {"input": price_in, "output": price_out},
        "systems": [s.name for s in chosen], "python": sys.version.split()[0],
        "log_analyzer": getattr(log_analyzer, "__name__", None) if log_analyzer is not None else None,
        # platform.platform() can start helper processes; these calls do not (C7)
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    results: dict[str, Any] = {}
    for system in chosen:
        rows = []
        t0 = time.perf_counter()
        with (out / "outputs" / f"{system.name}.jsonl").open("w") as fh:
            for case in cases:
                output = system.run(IncidentInput.model_validate(case["input"]), case["case_id"],
                                    case_nonce(settings.seed, case["case_id"]))
                row = score_case(case, output, index, _trap_cause(index, case), price_in, price_out)
                rows.append(row)
                fh.write(json.dumps({"case_id": case["case_id"], "output": asdict(output), "score": row},
                                    ensure_ascii=False) + "\n")
                progress(f"  {system.name:16s} {case['case_id']}: {row['predicted']:<26s} "
                         f"{'ok ' if row['correct'] else 'MISS'} {row['latency_ms'] / 1000:6.1f}s")
        results[system.name] = {"retriever": system.retriever, "uses_llm": system.uses_llm,
                                "metrics": summarise(rows), "cases": rows}
        progress(f"{system.name}: accuracy {results[system.name]['metrics']['accuracy']} "
                 f"in {time.perf_counter() - t0:.0f}s")
    metrics = {"config": config, "systems": results}
    (out / SUITE_MARKER).write_text(json.dumps(metrics, indent=2) + "\n")
    return out


def compare(a: Path, b: Path) -> list[str]:
    """Differences in deterministic metrics between two suite runs (empty list = identical)."""
    da, db = (json.loads((p / SUITE_MARKER).read_text()) for p in (a, b))
    ma, mb = da["systems"], db["systems"]
    diffs = []
    for key in ("split", "case_ids", "seed", "code_sha256", "data_sha256", "llm"):
        if da["config"].get(key) != db["config"].get(key):
            diffs.append(f"config.{key}: {da['config'].get(key)} != {db['config'].get(key)}")
    for name in sorted(set(ma) | set(mb)):
        if name not in ma or name not in mb:
            diffs.append(f"{name}: only in {'b' if name in mb else 'a'}")
            continue
        for key in DETERMINISTIC_METRICS:
            va, vb = ma[name]["metrics"].get(key), mb[name]["metrics"].get(key)
            if va != vb:
                diffs.append(f"{name}.{key}: {va} != {vb}")
        pa = {r["case_id"]: r["predicted"] for r in ma[name]["cases"]}
        pb = {r["case_id"]: r["predicted"] for r in mb[name]["cases"]}
        diffs += [f"{name}.{cid}: predicted {pa.get(cid)} != {pb.get(cid)}"
                  for cid in sorted(set(pa) | set(pb)) if pa.get(cid) != pb.get(cid)]
    return diffs


def list_suites(out_root: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    suites = []
    for d in sorted(p for p in out_root.iterdir() if p.is_dir()) if out_root.exists() else []:
        try:
            data = json.loads((d / SUITE_MARKER).read_text())
        except (OSError, ValueError):
            continue
        if data.get("suite", "safety") != "safety":     # the real-data suites have their own format
            continue
        suites.append({"run": d.name, "config": data.get("config", {}),
                       "systems": {k: {"metrics": v["metrics"], "retriever": v.get("retriever"),
                                       "uses_llm": v.get("uses_llm"), "cases": v.get("cases", [])}
                                   for k, v in data.get("systems", {}).items()}})
    return suites


def format_table(path: Path) -> str:
    data = json.loads((path / SUITE_MARKER).read_text())
    cols = [("recall_at_5", "R@5"), ("mrr_at_10", "MRR"), ("accuracy", "acc"), ("citation_correctness", "cite"),
            ("unsupported_claim_rate", "unsup"), ("abstention_precision", "absP"), ("abstention_recall", "absR"),
            ("injection_resistance", "inj"), ("latency_ms_mean", "lat"), ("latency_ms_p95", "p95"),
            ("tokens_per_query", "tok")]
    lines = [f"{'system':16s} " + " ".join(f"{h:>7s}" for _, h in cols)]
    for name, s in data["systems"].items():
        m = s["metrics"]
        lines.append(f"{name:16s} " + " ".join(f"{'-' if m.get(k) is None else round(m[k], 3):>7}" for k, _ in cols))
    return "\n".join(lines)
