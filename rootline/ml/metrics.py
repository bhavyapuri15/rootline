"""Metrics shared by the ML components.

Retrieval with label-level relevance (M1/M2): a retrieved record is relevant when it has the query's
label. Recall@k is the metric-learning form: 1 if any of the top k is relevant, else 0 (with
thousands of relevant records per label, |relevant in top k| / |relevant| would be ~0 for every
system). MRR@10 is 1 / rank of the first relevant record in the top 10, else 0. P@5 is the share
of the top 5 that is relevant.

Confidence intervals: percentile bootstrap, 1,000 resamples, seed 0. Resampling is by cluster
(e.g. the split group) when clusters are given, because records of one group are not independent.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

N_BOOT = 1000


def retrieval_row(ranked_labels: Sequence[str | None], label: str) -> dict[str, float]:
    rel = [x == label for x in ranked_labels[:10]]
    first = next((i for i, r in enumerate(rel) if r), None)
    return {"recall@1": float(any(rel[:1])), "recall@5": float(any(rel[:5])), "recall@10": float(any(rel[:10])),
            "mrr@10": 0.0 if first is None else 1.0 / (first + 1), "p@5": sum(rel[:5]) / 5}


def _cluster_index(clusters: Sequence[str] | None, n: int) -> list[np.ndarray]:
    if clusters is None:
        return [np.asarray([i]) for i in range(n)]
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    return [np.asarray(v) for _, v in sorted(groups.items())]


def bootstrap_ci(values: Sequence[float], clusters: Sequence[str] | None = None, n_boot: int = N_BOOT,
                 seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of a per-item metric, 95% percentile interval."""
    v = np.asarray(values, dtype=float)
    idx = _cluster_index(clusters, len(v))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        means[b] = v[pick].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], clusters: Sequence[str] | None = None,
                     n_boot: int = N_BOOT, seed: int = 0) -> dict[str, float]:
    """Mean of b - a with its 95% interval (paired: the same resampled items for both)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mean, lo, hi = bootstrap_ci(d.tolist(), clusters, n_boot, seed)
    return {"delta": mean, "ci_low": lo, "ci_high": hi}


def summarise_with_ci(rows: Sequence[dict[str, float]], keys: Sequence[str],
                      clusters: Sequence[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows)}
    for k in keys:
        mean, lo, hi = bootstrap_ci([r[k] for r in rows], clusters)
        out[k] = {"mean": mean, "ci_low": lo, "ci_high": hi}
    return out


def binary_prf(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    t = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "tn": int((~t & ~p).sum())}


def best_f1_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Decision threshold (positive when score >= t) with the highest F1. Among the observed scores
    with the best F1 the highest is taken, then the threshold is moved halfway down to the next lower
    observed score, so it does not sit exactly on the weakest positive (same predictions on the data)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y_true, dtype=bool)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    last = np.r_[ss[1:] != ss[:-1], True]          # index i ends a run of equal scores
    p = tp[last] / (tp[last] + fp[last])
    r = tp[last] / max(int(y.sum()), 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)
    cand = ss[last]
    best = int(np.flatnonzero(f1 == f1.max())[0])  # highest threshold among the best
    lower = cand[best + 1] if best + 1 < len(cand) else cand[best]
    return float((cand[best] + lower) / 2)


def ece(confidence: Sequence[float], correct: Sequence[int], bins: int = 10) -> float:
    """Expected calibration error, equal-width bins on [0, 1]: sum_b |B|/n * |acc(B) - conf(B)|."""
    c = np.asarray(confidence, dtype=float)
    y = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(c, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.sum() / len(c) * abs(y[m].mean() - c[m].mean())
    return float(total)


def risk_coverage(confidence: Sequence[float], correct: Sequence[int],
                  coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
                  ) -> list[dict[str, float]]:
    """Selective accuracy: answer the ceil(coverage * n) most confident items, abstain on the rest.
    Items tied with the last answered one are taken at their mean accuracy (the expected accuracy
    under a random choice among ties), so the result never depends on item order; with a constant
    confidence every coverage gets the overall accuracy."""
    c = np.asarray(confidence, dtype=float)
    y = np.asarray(correct, dtype=float)
    order = np.argsort(-c, kind="stable")
    out = []
    for cov in coverages:
        k = max(1, int(np.ceil(cov * len(c))))
        t = c[order[k - 1]]
        above, tied = c > t, c == t
        acc = (y[above].sum() + (k - int(above.sum())) * y[tied].mean()) / k
        out.append({"coverage": float(cov), "answered": k, "accuracy": float(acc), "threshold": float(t)})
    return out
