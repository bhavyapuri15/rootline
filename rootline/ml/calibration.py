"""M4 - calibrated abstention on D1 (issue type) and D4 (failure reasoning), dev split only.

The task agent (rootline/agent/task_agent.py) answers every dev item and records three signals:
verification pass rate, retrieval score margin and self-consistency over 3 samples. A logistic
regression on the three standardised signals maps them to P(answer correct).

Reported numbers are cross-fitted: dev is cut into 5 folds by split group (all items of one group
in one fold), stratified by correctness so the rare errors spread over the folds, and each fold is
scored by a calibrator fitted on the other four. Per-fold AUROC is reported next to the pooled
numbers, because out-of-fold confidences from different calibrators share one scale only roughly. ECE (10 equal-width
bins) and the risk-coverage curve (accuracy when answering only the most confident 100/80/60% ...)
are computed on these out-of-fold confidences. The calibrator stored for later use is fitted on
all of dev. The uncalibrated reference is the self-consistency share used directly as confidence.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from rootline.config import CALIBRATION_DIR, FINETUNED_RETRIEVER_DIR, VAR_DIR, LLMSettings
from rootline.datasets.splits import digest
from rootline.ml.metrics import bootstrap_ci, ece, risk_coverage
from rootline.ml.runlog import log_run, manifest_sha

FEATURES = ("verification_pass_rate", "retrieval_margin", "self_consistency")
FOLDS = 5
C = 1.0
HEADLINE_COVERAGE = (1.0, 0.8, 0.6)
LLM_CACHE_DIR = VAR_DIR / "cache" / "llm"
CROSS_FITTING = f"{FOLDS} folds of whole split groups, stratified by correctness (StratifiedGroupKFold, seed 0)"

# Retrieval per dataset, chosen on D1 dev in the M1/M2 runs (eval/results/ml/m1_*, m2_*). D4 facts are
# a different domain than the MaintNet fine-tuning data, so D4 uses the base embedder.
RETRIEVAL = {
    "maintnet": {"embedder": "finetuned", "retriever": "hybrid"},
    "failuresensoriq": {"embedder": "base", "retriever": "hybrid"},
}


class Calibrator:
    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, c: float = C) -> Calibrator:
        from sklearn.linear_model import LogisticRegression

        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale == 0, 1.0, scale)
        if len(set(y.tolist())) < 2:   # a single class: the constant rate is the calibrated answer
            p = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
            return cls(mean, scale, np.zeros(x.shape[1]), float(np.log(p / (1 - p))))
        clf = LogisticRegression(C=c, max_iter=1000).fit((x - mean) / scale, y)
        return cls(mean, scale, clf.coef_[0], float(clf.intercept_[0]))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(((x - self.mean) / self.scale) @ self.coef + self.intercept)))

    def to_json(self) -> dict[str, Any]:
        return {"features": list(FEATURES), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Calibrator:
        return cls(np.asarray(d["mean"]), np.asarray(d["scale"]), np.asarray(d["coef"]), float(d["intercept"]))

    @classmethod
    def load(cls, dataset: str, root: Path = CALIBRATION_DIR) -> Calibrator:
        return cls.from_json(json.loads((root / f"{dataset}.json").read_text()))


def group_folds(groups: Sequence[str], y: np.ndarray, k: int = FOLDS) -> np.ndarray:
    """Fold of each item: whole groups per fold, stratified by y (StratifiedGroupKFold, seed 0)."""
    from sklearn.model_selection import StratifiedGroupKFold

    folds = np.zeros(len(groups), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    for f, (_, test) in enumerate(splitter.split(np.zeros(len(groups)), y.astype(int), list(groups))):
        folds[test] = f
    return folds


def cross_fitted(x: np.ndarray, y: np.ndarray, groups: Sequence[str], k: int = FOLDS,
                 folds: np.ndarray | None = None) -> np.ndarray:
    folds = group_folds(groups, y, k) if folds is None else folds
    out = np.zeros(len(y))
    for f in range(k):
        test = folds == f
        if test.any():
            out[test] = Calibrator.fit(x[~test], y[~test]).predict(x[test])
    return out


def _auroc(conf: np.ndarray, y: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, conf)) if 0 < y.sum() < len(y) else None


def confidence_report(conf: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    curve = risk_coverage(conf.tolist(), y.astype(int).tolist())
    return {"ece": ece(conf.tolist(), y.astype(int).tolist()), "brier": float(np.mean((conf - y) ** 2)),
            "auroc": _auroc(conf, y), "risk_coverage": curve,
            "accuracy_at": {f"{int(c * 100)}%": next(p["accuracy"] for p in curve if p["coverage"] == c)
                            for c in HEADLINE_COVERAGE}}


def analyse(rows: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], Calibrator]:
    x = np.asarray([[r[f] for f in FEATURES] for r in rows], dtype=float)
    y = np.asarray([bool(r["correct"]) for r in rows], dtype=float)
    groups = [r["group"] for r in rows]
    folds = group_folds(groups, y)
    oof = cross_fitted(x, y, groups, folds=folds)
    final = Calibrator.fit(x, y)
    per_fold = [_auroc(oof[folds == f], y[folds == f]) for f in range(FOLDS)]
    acc, lo, hi = bootstrap_ci(y.tolist(), groups)
    metrics: dict[str, Any] = {
        "items": len(rows), "groups": len(set(groups)),
        "accuracy": {"mean": acc, "ci_low": lo, "ci_high": hi},
        "unparsable_answers": sum(r["answer"] is None for r in rows),
        "retries": {str(n): sum(r["retries"] == n for r in rows) for n in range(3)},
        "signal_auroc": {f: _auroc(x[:, i], y) for i, f in enumerate(FEATURES)},
        "uncalibrated_self_consistency": confidence_report(x[:, FEATURES.index("self_consistency")], y),
        "calibrated_cross_fitted": confidence_report(oof, y),
        "cross_fitted_auroc_per_fold": per_fold,
        "errors_per_fold": [int((y[folds == f] == 0).sum()) for f in range(FOLDS)],
        "calibrator_all_dev": final.to_json(),
        "auroc_all_dev_calibrator_in_sample": _auroc(final.predict(x), y),
        "mean_tokens_per_item": float(np.mean([r["tokens"] for r in rows])),
        "llm_calls": int(sum(r.get("llm_calls", 0) for r in rows)),
        "llm_calls_served_from_cache": int(sum(r.get("cached_calls", 0) for r in rows)),
        "mean_latency_ms_per_item": float(np.mean([r["latency_ms"] for r in rows])),
    }
    chance = [1.0 / r["extra"]["n_options"] if "n_options" in r.get("extra", {}) else None for r in rows]
    if all(c is not None for c in chance):
        metrics["chance_accuracy"] = float(np.mean(np.asarray(chance, dtype=float)))
    if rows and "answer_fact_in_train" in rows[0].get("extra", {}):
        for name, keep in (("seen_fact", True), ("novel", False)):
            idx = [i for i, r in enumerate(rows) if r["extra"]["answer_fact_in_train"] == keep]
            if idx:
                sub = np.asarray(idx)
                metrics[f"subset_{name}"] = {"items": len(idx), "accuracy": float(y[sub].mean()),
                                             "calibrated_cross_fitted": confidence_report(oof[sub], y[sub])}
                if "chance_accuracy" in metrics:
                    metrics[f"subset_{name}"]["chance_accuracy"] = float(np.mean([chance[i] for i in idx]))
    for r, p in zip(rows, oof, strict=True):
        r["confidence_cross_fitted"] = float(p)
    return metrics, final


def _llm() -> Any:
    from rootline.benchmark.runner import model_digest
    from rootline.llm.client import CachedLLM, get_llm

    settings = LLMSettings()
    inner = get_llm(settings)
    if inner is None:
        raise SystemExit("M4 needs a model endpoint (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY; see docs/EVALUATION.md)")
    return CachedLLM(inner, LLM_CACHE_DIR, model_digest(settings)), settings


def run_calibration(dataset: str, limit: int | None = None, workers: int = 1,
                    progress: Callable[[str], None] = print) -> Path:
    from rootline.agent.task_agent import SAMPLE_TEMPERATURE, SAMPLES, TaskAgent, build_task
    from rootline.benchmark.runner import model_digest
    from rootline.retrieval.retrievers import Embedder, KnowledgeIndex

    task = build_task(dataset)
    items = task.items("dev")[:limit]
    cfg = RETRIEVAL[dataset]
    embedder = Embedder(str(FINETUNED_RETRIEVER_DIR)) if cfg["embedder"] == "finetuned" else Embedder()
    index = KnowledgeIndex(task.knowledge_base(), embedder=embedder)
    llm, settings = _llm()
    agent = TaskAgent(task, index, llm, retriever=cfg["retriever"])
    done = 0
    lock = threading.Lock()

    def one(item: Any) -> dict[str, Any]:
        nonlocal done
        row = agent.run(item).to_row()
        row["group"] = digest(row["group"], 12)   # as in data/splits: no record text in the logs
        with lock:
            done += 1
            if done % 25 == 0:
                progress(f"  {dataset}: {done}/{len(items)}")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, items))
    metrics, final = analyse(rows)
    metrics["split"] = "dev"
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    (CALIBRATION_DIR / f"{dataset}.json").write_text(json.dumps(final.to_json(), indent=2) + "\n")
    config = {"dataset": dataset, "split": "dev", "limit": limit, "items": len(items),
              f"{dataset}_manifest_sha256": manifest_sha(dataset), "retrieval": cfg,
              "llm": {"model": settings.model, "digest": model_digest(settings), "temperature_answer": 0.0,
                      "seed_answer": settings.seed, "samples": SAMPLES, "temperature_samples": SAMPLE_TEMPERATURE,
                      "sample_seeds": list(range(1, SAMPLES + 1))},
              "features": list(FEATURES), "calibrator": f"logistic regression, C={C}, standardised features",
              "cross_fitting": CROSS_FITTING, "ece_bins": 10}
    return log_run(f"m4_calibration_{dataset}", config, metrics, {"dev_items": rows})


def reanalyse(run_dir: Path) -> Path:
    """Recompute the metrics of a logged M4 run from its per-item outputs (no model calls) and log
    them as a new run that names its source; for metric-code fixes after an expensive run."""
    config = json.loads((run_dir / "config.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "outputs" / "dev_items.jsonl").read_text().splitlines()]
    n_options: dict[str, int] = {}
    if config["dataset"] == "failuresensoriq":   # runs logged before n_options was recorded
        from rootline.datasets.tasks import fsiq_questions

        n_options = {q.id: len(q.options) for q in fsiq_questions(config["split"])}
    for r in rows:
        r.pop("confidence_cross_fitted", None)
        if not re.fullmatch(r"[0-9a-f]{12}", r["group"]):
            r["group"] = digest(r["group"], 12)
        if r["id"] in n_options:
            r["extra"].setdefault("n_options", n_options[r["id"]])
    metrics, final = analyse(rows)
    metrics["split"] = config["split"]
    dataset = config["dataset"]
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    (CALIBRATION_DIR / f"{dataset}.json").write_text(json.dumps(final.to_json(), indent=2) + "\n")
    keep = {k: v for k, v in config.items() if k not in ("component", "notice", "created_at", "git_commit",
                                                         "code_sha256", "python", "platform", "post_run_note")}
    keep["cross_fitting"] = CROSS_FITTING
    keep["reanalysed_from"] = {"run": run_dir.name, "git_commit": config.get("git_commit"),
                               "code_sha256": config.get("code_sha256")}
    return log_run(f"m4_calibration_{dataset}", keep, metrics, {"dev_items": rows})

