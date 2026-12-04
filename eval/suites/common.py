"""Shared pieces of the evaluation suites.

- run directories: eval/results/<suite>_<split>_<UTC time>/ with config.json, metrics.json, outputs/
- fixed samples: positions drawn once with numpy's default_rng(seed) and kept in split order
- 95% intervals: percentile bootstrap, 1,000 resamples, seed 0, resampling clusters (split groups)
  when the items of one group are not independent; any statistic of the resampled items can be
  bootstrapped (ratios, F1, ECE, selective accuracy), and paired deltas resample the same items
  for both systems
- latency: wall-clock per item; a model call served from the response cache is charged the
  latency it took when it was first made, so systems that share a request are timed fairly
- artefacts: every suite checks that the trained files it uses are the ones the cited Phase 2 runs
  logged (SHA-256), so a reported number always belongs to a logged model
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rootline.benchmark.metrics import p95
from rootline.config import CALIBRATION_DIR, EVAL_DIR, FINETUNED_RETRIEVER_DIR, LOG_DETECTOR_DIR, VAR_DIR
from rootline.ml.runlog import ML_RESULTS_DIR, file_hashes, latest_run, manifest_sha

RESULTS_DIR = EVAL_DIR / "results"
N_BOOT = 1000
LLM_CACHE_DIR = VAR_DIR / "cache" / "llm"         # the disk response cache (rootline/llm/gateway.py)
NOTICE = ("Real-world public datasets D1-D4 (docs/DATASETS.md) and the synthetic adversarial set D5. "
          "Trained components were fitted on train and selected on dev; this run reads the split named below.")


def results_root() -> Path:
    """eval/results, or EVAL_RESULTS_DIR (`python -m eval.run --out`: check runs kept apart from the
    reported runs that the systems and analysis suites read)."""
    override = os.getenv("EVAL_RESULTS_DIR")
    return Path(override) if override else RESULTS_DIR


def write_run(suite: str, split: str, config: dict[str, Any], metrics: dict[str, Any],
              outputs: dict[str, list[dict[str, Any]]] | None = None, root: Path | None = None) -> Path:
    from rootline.benchmark.runner import code_fingerprint
    from rootline.evaluation import _git_commit

    root = root if root is not None else results_root()

    now = datetime.now(UTC)
    out = root / f"{suite}_{split}_{now.strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=False)
    full = {"suite": suite, "split": split, "notice": NOTICE, "created_at": now.isoformat(),
            "git_commit": _git_commit(), "code_sha256": code_fingerprint(), "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}", **config}
    (out / "config.json").write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
    (out / "metrics.json").write_text(json.dumps({"suite": suite, "split": split, **metrics}, indent=2,
                                                 sort_keys=True) + "\n")
    for name, rows in (outputs or {}).items():
        (out / "outputs").mkdir(exist_ok=True)
        with (out / "outputs" / f"{name}.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    return out


def latest_suite_run(suite: str, split: str = "test", root: Path = RESULTS_DIR) -> Path | None:
    runs = sorted(p for p in root.glob(f"{suite}_{split}_*") if (p / "metrics.json").exists())
    return runs[-1] if runs else None


def stratified_sample(labels: Sequence[str], n: int, seed: int = 0) -> list[int]:
    """Positions of n items drawn per label in proportion to its share (largest remainder, at least
    one per label), with numpy default_rng(seed); returned in the original order."""
    by: dict[str, list[int]] = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    if n < len(by) or n > len(labels):
        raise ValueError(f"cannot draw {n} items over {len(by)} labels from {len(labels)}")
    exact = {lab: n * len(ix) / len(labels) for lab, ix in by.items()}
    alloc = {lab: max(1, int(q)) for lab, q in exact.items()}
    order = sorted(by, key=lambda lab: (-(exact[lab] - int(exact[lab])), lab))
    i = 0
    while sum(alloc.values()) < n:
        lab = order[i % len(order)]
        if alloc[lab] < len(by[lab]):
            alloc[lab] += 1
        i += 1
    while sum(alloc.values()) > n:           # minimum-one bumps can overshoot: trim the largest groups
        lab = max((lab for lab in alloc if alloc[lab] > 1), key=lambda lab: (alloc[lab] - exact[lab], lab))
        alloc[lab] -= 1
    rng = np.random.default_rng(seed)
    picked = [int(j) for lab in sorted(by) for j in rng.choice(by[lab], size=alloc[lab], replace=False)]
    return sorted(picked)


def fixed_sample(n_total: int, n: int | None, seed: int = 0) -> list[int]:
    """Positions of a fixed random sample of n items (all items when n is None or >= n_total)."""
    if n is None or n >= n_total:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=n, replace=False))


def _clusters(clusters: Sequence[str] | None, n: int) -> list[np.ndarray]:
    if clusters is None:
        return [np.asarray([i]) for i in range(n)]
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    return [np.asarray(v) for _, v in sorted(groups.items())]


def boot(stat: Callable[[np.ndarray], float | None], n: int, clusters: Sequence[str] | None = None,
         n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """Point value of `stat` on all items and its 95% percentile interval over resampled items.
    `stat` receives an index array (with repeats). Resamples where it is undefined are skipped and
    counted."""
    full = stat(np.arange(n))
    if full is None or n == 0:
        return {"value": full, "ci_low": None, "ci_high": None, "n": n}
    idx = _clusters(clusters, n) if clusters is not None else None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = (rng.integers(0, n, n) if idx is None
                else np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))]))
        v = stat(pick)
        if v is not None:
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (None, None)
    out = {"value": float(full), "ci_low": None if lo is None else float(lo),
           "ci_high": None if hi is None else float(hi), "n": n}
    if len(vals) < n_boot:
        out["undefined_resamples"] = n_boot - len(vals)
    return out


def mean_stat(values: Sequence[float]) -> Callable[[np.ndarray], float | None]:
    v = np.asarray(values, dtype=float)
    return lambda i: float(v[i].mean()) if len(i) else None


def ratio_stat(num: Sequence[float], den: Sequence[float]) -> Callable[[np.ndarray], float | None]:
    a, b = np.asarray(num, dtype=float), np.asarray(den, dtype=float)

    def f(i: np.ndarray) -> float | None:
        d = b[i].sum()
        return float(a[i].sum() / d) if d else None
    return f


def diff_stat(a: Callable[[np.ndarray], float | None],
              b: Callable[[np.ndarray], float | None]) -> Callable[[np.ndarray], float | None]:
    """b - a on the same resampled items (paired)."""
    def f(i: np.ndarray) -> float | None:
        x, y = a(i), b(i)
        return None if x is None or y is None else y - x
    return f


def charged_latency_ms(row: dict[str, Any]) -> float:
    return float(row.get("latency_ms", 0.0)) + float(row.get("cached_latency_ms", 0.0))


def cost_block(rows: Sequence[dict[str, Any]], price_in: float = 0.0, price_out: float = 0.0) -> dict[str, Any]:
    """Latency, model calls, tokens and cost per query. Prices are USD per million tokens (0 for the
    local model, so cost is reported as 0 and tokens are the portable measure)."""
    lat = [charged_latency_ms(r) for r in rows]
    p_tok = [int(r.get("prompt_tokens", 0)) for r in rows]
    c_tok = [int(r.get("completion_tokens", 0)) for r in rows]
    n = max(len(rows), 1)
    return {"queries": len(rows),
            "latency_ms_mean": float(np.mean(lat)) if lat else None, "latency_ms_p95": p95(lat),
            "llm_calls_per_query": sum(int(r.get("llm_calls", 0)) for r in rows) / n,
            "llm_calls_from_cache": sum(int(r.get("cached_calls", 0)) for r in rows),
            "tokens_per_query": (sum(p_tok) + sum(c_tok)) / n,
            "prompt_tokens_per_query": sum(p_tok) / n, "completion_tokens_per_query": sum(c_tok) / n,
            "cost_usd_per_query": (sum(p_tok) * price_in + sum(c_tok) * price_out) / 1e6 / n,
            "price_per_million_tokens_usd": {"input": price_in, "output": price_out}}


def call_usage(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    usage = [c.get("usage") or {} for c in calls]
    return {"llm_calls": len(calls), "cached_calls": sum(1 for c in calls if c.get("cached")),
            "cached_latency_ms": sum(float(c.get("latency_ms") or 0.0) for c in calls if c.get("cached")),
            "prompt_tokens": sum(int(u.get("prompt_tokens") or 0) for u in usage),
            "completion_tokens": sum(int(u.get("completion_tokens") or 0) for u in usage)}


# --- the trained artefacts and the runs that logged them ------------------------------------------

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _logged(component: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    run = latest_run(component, ML_RESULTS_DIR)
    if run is None:
        raise SystemExit(f"no logged {component} run in {ML_RESULTS_DIR}; run `python -m rootline.ml` first")
    return run, json.loads((run / "config.json").read_text()), json.loads((run / "metrics.json").read_text())


def check_retriever() -> dict[str, Any]:
    run, cfg, _ = _logged("m1_retriever")
    now = file_hashes(FINETUNED_RETRIEVER_DIR)
    if now != cfg["saved_files_sha256"]:
        raise SystemExit(f"{FINETUNED_RETRIEVER_DIR} differs from the files logged by {run.name}")
    return {"run": run.name, "model.safetensors_sha256": now["model.safetensors"]}


def check_log_detector() -> dict[str, Any]:
    run, cfg, _ = _logged("m3_log_anomaly")
    now = file_hashes(LOG_DETECTOR_DIR)
    if now != cfg["saved_files_sha256"]:
        raise SystemExit(f"{LOG_DETECTOR_DIR} differs from the files logged by {run.name}")
    return {"run": run.name, "files_sha256": now}


def check_calibrator(dataset: str) -> dict[str, Any]:
    run, _, metrics = _logged(f"m4_calibration_{dataset}")
    path = CALIBRATION_DIR / f"{dataset}.json"
    if json.loads(path.read_text()) != metrics["calibrator_all_dev"]:
        raise SystemExit(f"{path} differs from the calibrator logged by {run.name}")
    return {"run": run.name, "sha256": _sha(path)}


def manifests(*keys: str) -> dict[str, str]:
    return {k: manifest_sha(k) for k in keys}


def llm_client() -> tuple[Any, dict[str, Any]]:
    """The configured model behind the model gateway and its response cache (Redis, or the disk
    cache when LLM_CACHE=disk or Redis is down; same keys), and its settings for the run config."""
    from rootline.benchmark.runner import model_digest
    from rootline.config import LLMSettings
    from rootline.llm.client import get_llm
    from rootline.llm.gateway import ModelGateway, response_cache

    settings = LLMSettings()
    inner = get_llm(settings)
    if inner is None:
        raise SystemExit("this suite needs a model endpoint (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY in .env)")
    digest = model_digest(settings)
    inner.complete("Reply with {}.", "{}", max_tokens=5)     # load the model before anything is timed
    cache = response_cache()
    gateway = ModelGateway(inner, cache, digest, retries=settings.retries, backoff_s=settings.backoff_s,
                           deadline_s=settings.deadline_s)
    return gateway, {"model": settings.model, "digest": digest, "temperature": 0.0, "seed": settings.seed,
                     "gateway": {"cache": getattr(cache, "backend", None), "retries": settings.retries}}
