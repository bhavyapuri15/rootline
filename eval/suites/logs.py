"""Logs suite (D3, HDFS_v1): score held-out sessions with the saved M3 detector.

The templates, model parameters and decision thresholds are the files written by the logged M3 run
(trained on train, thresholds chosen on dev); nothing is refitted here. A session is predicted
anomalous when its score is at or above the model's threshold. Precision, recall and F1 of the
anomaly class; average precision is threshold-free. 95% intervals resample sessions (the time-based
split keeps them in one contiguous period; sessions are treated as independent). The dev numbers
are recomputed as a check that the saved files reproduce the logged M3 run.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from eval.suites.common import boot, check_log_detector, diff_stat, manifests, write_run
from rootline.config import LOG_DETECTOR_DIR
from rootline.datasets.splits import read_split_ids
from rootline.ml.logs import LGBMModel, LRModel, _ap, session_features
from rootline.ml.metrics import binary_prf

FAMILIES = ("logistic_regression", "lightgbm")


def _prf_stat(y: np.ndarray, pred: np.ndarray, key: str) -> Callable[[np.ndarray], float | None]:
    def f(i: np.ndarray) -> float | None:
        t, p = y[i].astype(bool), pred[i].astype(bool)
        tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": prec, "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}[key]
    return f


def run(split: str = "test", progress: Callable[[str], None] = print) -> Any:
    artefact = check_log_detector()
    meta = json.loads((LOG_DETECTOR_DIR / "meta.json").read_text())
    def load(name: str) -> Any:
        return json.loads((LOG_DETECTOR_DIR / name).read_text())

    models: dict[str, LRModel | LGBMModel] = {
        "logistic_regression": LRModel.from_json(load("logistic_regression.json")),
        "lightgbm": LGBMModel.from_json(load("lightgbm.json"))}
    metrics: dict[str, Any] = {"primary": meta["primary"], "models": {}, "dev_check": {}}
    preds: dict[str, np.ndarray] = {}
    outputs: list[dict[str, Any]] = []
    for name in dict.fromkeys(["dev", split]):
        ids = read_split_ids("hdfs_v1", name)
        x, y = session_features(meta["templates"], ids, progress)
        for fam in FAMILIES:
            thr = float(meta["thresholds"][fam])
            start = time.perf_counter()
            s = models[fam].predict(x)
            ms_per_1k = (time.perf_counter() - start) * 1000 / len(ids) * 1000
            pred = (s >= thr).astype(int)
            prf = binary_prf(y.tolist(), pred.tolist())
            if name == "dev":
                metrics["dev_check"][fam] = {"f1": prf["f1"], "average_precision": _ap(y, s)}
            if name != split:
                continue
            preds[fam] = pred
            n = len(ids)
            metrics["models"][fam] = {
                "threshold": thr, "average_precision": _ap(y, s),
                **{k: boot(_prf_stat(y, pred, k), n) for k in ("precision", "recall", "f1")},
                "confusion": {k: prf[k] for k in ("tp", "fp", "fn", "tn")},
                "scoring_ms_per_1000_sessions": ms_per_1k}
            outputs += [{"session": ids[i], "model": fam, "score": round(float(s[i]), 6), "label": int(y[i])}
                        for i in np.flatnonzero(pred != y)]
        if name == split:
            metrics.update(sessions=len(ids), anomalies=int(y.sum()),
                           unmatched_line_share=float(x[:, -1].sum() / max(x.sum(), 1.0)))
            metrics["delta_f1_lightgbm_minus_logistic_regression"] = boot(
                diff_stat(_prf_stat(y, preds["logistic_regression"], "f1"), _prf_stat(y, preds["lightgbm"], "f1")),
                len(ids))
    config = {"dataset": "hdfs_v1", "manifest_sha256": manifests("hdfs_v1"), "artefacts": {"log_detector": artefact},
              "thresholds": meta["thresholds"], "params": meta["params"], "templates": len(meta["templates"]),
              "bootstrap": "1,000 resamples of sessions, seed 0"}
    return write_run("logs", split, config, metrics, {"errors": outputs})
