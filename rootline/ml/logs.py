"""M3 - log-anomaly detector on D3 (Loghub HDFS_v1).

1. One pass over HDFS.log: each line's content ("component: message") is masked (block ids, IP
   addresses, numbers) and every block id on the line gets one event. Cached under
   var/datasets/processed/, tied to the SHA-256 of the pinned zip.
2. Drain3 (depth 4, similarity 0.5, the Loghub benchmark setting for HDFS) mines templates from the
   masked contents of train-session lines only, fed in order of first appearance in a train line.
   Contents seen only in dev or test lines never reach the miner (C1/C2); at prediction time they
   either match a learned template or count as "unmatched".
3. Event-count vector per session: one column per template plus the unmatched count.
4. Logistic regression (log1p counts, standardised) and LightGBM (raw counts) trained on train;
   hyper-parameters chosen by dev average precision, then the decision threshold that maximises dev
   F1. Test rows are never read here.

The fitted detector is stored as JSON under var/models/log-anomaly-hdfs/ (no pickles); LightGBM
trees are scored in numpy (see TreeEnsemble). `LogAnomalyDetector.analyze` scores raw log text for the
agent tool `analyze_logs`.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from rootline.config import LOG_DETECTOR_DIR
from rootline.datasets import hdfs
from rootline.datasets.leakage import assert_train_only
from rootline.datasets.splits import read_split_ids
from rootline.ml.metrics import best_f1_threshold, binary_prf
from rootline.ml.runlog import file_hashes, log_run, manifest_sha

MASK_VERSION = 1
MASKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"), "<IP>"),
    (re.compile(r"\d+"), "<NUM>"),
)
HEADER = re.compile(r"^\d{6} \d{6} \d+ [A-Z]+ ([^:\s]+): (.*)$")
BLOCK = re.compile(r"blk_-?\d+")
DRAIN_DEPTH = 4
DRAIN_SIM = 0.5
SEED = 0
EVENTS_CACHE = hdfs.PROCESSED_DIR / "hdfs_v1_events.npz"
CONTENTS_CACHE = hdfs.PROCESSED_DIR / "hdfs_v1_contents.json"

LR_GRID = [{"C": c, "class_weight": w} for c in (0.01, 0.1, 1.0, 10.0) for w in (None, "balanced")]
LGBM_GRID = [{"n_estimators": n, "num_leaves": leaves} for n in (100, 300) for leaves in (15, 63)]


def mask(content: str) -> str:
    for rx, token in MASKS:
        content = rx.sub(token, content)
    return " ".join(content.split())


def line_content(line: str) -> str:
    """'component: message' for an HDFS-format line; the whole stripped line otherwise."""
    m = HEADER.match(line.strip())
    return f"{m.group(1)}: {m.group(2)}" if m else line.strip()


# --- 1. events ---------------------------------------------------------------------------------

@dataclass
class Events:
    block_ids: list[str]          # row order: hdfs.load() order (anomaly_label.csv)
    contents: list[str]           # masked contents, first-occurrence order in the log
    pair_block: np.ndarray        # one entry per (line, block on the line)
    pair_content: np.ndarray


def _cache_key() -> dict[str, Any]:
    return {"source_sha256": hdfs.HDFS.files[0].sha256, "mask_version": MASK_VERSION}


def load_events(progress: Callable[[str], None] = print) -> Events:
    sessions = hdfs.load()
    block_ids = [s.block_id for s in sessions]
    if EVENTS_CACHE.exists() and CONTENTS_CACHE.exists():
        meta = json.loads(CONTENTS_CACHE.read_text())
        if meta.get("key") == _cache_key():
            z = np.load(EVENTS_CACHE)
            return Events(block_ids, meta["contents"], z["pair_block"], z["pair_content"])
    hdfs.extract()
    row = {b: i for i, b in enumerate(block_ids)}
    ids: dict[str, int] = {}
    pb, pc = array("i"), array("i")
    start = time.perf_counter()
    with hdfs.LOG_FILE.open(encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh, start=1):
            content = line_content(line)
            blocks = set(BLOCK.findall(content))
            if not blocks:
                continue
            key = mask(content)
            cid = ids.setdefault(key, len(ids))
            for b in blocks:
                r = row.get(b)
                if r is not None:
                    pb.append(r)
                    pc.append(cid)
            if n % 2_000_000 == 0:
                progress(f"  {n:,} lines, {len(ids):,} distinct masked contents, {time.perf_counter() - start:.0f}s")
    ev = Events(block_ids, list(ids), np.frombuffer(pb, dtype=np.int32).copy(),
                np.frombuffer(pc, dtype=np.int32).copy())
    hdfs.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EVENTS_CACHE, pair_block=ev.pair_block, pair_content=ev.pair_content)
    CONTENTS_CACHE.write_text(json.dumps({"key": _cache_key(), "contents": ev.contents}))
    return ev


# --- 2. templates ------------------------------------------------------------------------------

def mine_templates(contents: Sequence[str]) -> list[str]:
    """Drain3 over masked contents in the given order; returns templates by cluster id order."""
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    cfg = TemplateMinerConfig()
    cfg.drain_depth, cfg.drain_sim_th = DRAIN_DEPTH, DRAIN_SIM
    cfg.masking_instructions, cfg.profiling_enabled = [], False
    miner = TemplateMiner(config=cfg)
    for c in contents:
        miner.add_log_message(c)
    clusters = sorted(miner.drain.clusters, key=lambda c: c.cluster_id)
    return [c.get_template() for c in clusters]


class TemplateMatcher:
    """A masked content matches a template with the same number of tokens where every token is
    equal or the template has the wildcard <*>. The most specific match wins (fewest wildcards,
    then lowest id); -1 means unmatched."""

    def __init__(self, templates: Sequence[str]):
        self.templates = list(templates)
        self._by_len: dict[int, list[tuple[int, int, list[str]]]] = {}
        for tid, t in enumerate(self.templates):
            toks = t.split()
            self._by_len.setdefault(len(toks), []).append((toks.count("<*>"), tid, toks))
        for v in self._by_len.values():
            v.sort(key=lambda x: (x[0], x[1]))

    @lru_cache(maxsize=100_000)  # noqa: B019 - matchers are few and long-lived
    def match(self, masked: str) -> int:
        toks = masked.split()
        for _, tid, ttoks in self._by_len.get(len(toks), []):
            if all(a == b or a == "<*>" for a, b in zip(ttoks, toks, strict=True)):
                return tid
        return -1


def count_matrix(events: Events, content_template: np.ndarray, n_templates: int) -> np.ndarray:
    """sessions x (templates + 1 unmatched) event counts."""
    cols = content_template[events.pair_content]
    cols = np.where(cols < 0, n_templates, cols)
    x = np.zeros((len(events.block_ids), n_templates + 1), dtype=np.float32)
    np.add.at(x, (events.pair_block, cols), 1.0)
    return x


def session_features(templates: Sequence[str], block_ids: Sequence[str],
                     progress: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray]:
    """Event-count vectors and labels (1 = anomaly) of the given sessions under fixed, already mined
    templates (used to score held-out sessions with the saved detector)."""
    events = load_events(progress)
    label = {s.block_id: int(s.label == "Anomaly") for s in hdfs.load()}
    matcher = TemplateMatcher(templates)
    content_template = np.asarray([matcher.match(c) for c in events.contents], dtype=np.int64)
    x_all = count_matrix(events, content_template, len(templates))
    row = {b: i for i, b in enumerate(events.block_ids)}
    return x_all[[row[b] for b in block_ids]], np.asarray([label[b] for b in block_ids])


# --- 3./4. models --------------------------------------------------------------------------------

class LRModel:
    kind = "logistic_regression"

    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, C: float, class_weight: str | None) -> LRModel:
        from sklearn.linear_model import LogisticRegression

        z = np.log1p(x)
        mean, scale = z.mean(axis=0), z.std(axis=0)
        scale[scale == 0] = 1.0
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000, random_state=SEED)
        clf.fit((z - mean) / scale, y)
        return cls(mean, scale, clf.coef_[0], float(clf.intercept_[0]))

    def _z(self, x: np.ndarray) -> np.ndarray:
        return (np.log1p(x) - self.mean) / self.scale

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self._z(x) @ self.coef + self.intercept)))

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-feature contribution to the log-odds, relative to an all-average session."""
        return self._z(x) * self.coef

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LRModel:
        return cls(np.asarray(d["mean"]), np.asarray(d["scale"]), np.asarray(d["coef"]), float(d["intercept"]))


class TreeEnsemble:
    """LightGBM binary model evaluated in numpy from `Booster.dump_model()`, so scoring never loads
    LightGBM's native library. (Its bundled OpenMP runtime can deadlock in a process that has already
    loaded PyTorch's - the API and the evaluation load both.) Contributions are path-based (Saabas):
    for every split on a sample's path, child value minus parent value is credited to the split
    feature; they sum, with the root values, exactly to the raw score."""

    def __init__(self, trees: list[dict[str, np.ndarray]], n_features: int):
        self.trees, self.n_features = trees, n_features

    @staticmethod
    def _flatten(tree: dict[str, Any]) -> dict[str, np.ndarray]:
        feature: list[int] = []
        left: list[int] = []
        right: list[int] = []
        threshold: list[float] = []
        value: list[float] = []

        def add(node: dict[str, Any]) -> int:
            i = len(feature)
            for icol in (feature, left, right):
                icol.append(-1)
            for fcol in (threshold, value):
                fcol.append(-1.0)
            if "leaf_value" in node:
                value[i] = node["leaf_value"]
                return i
            if node.get("decision_type") != "<=" or node.get("missing_type") not in ("None", "NaN"):
                raise ValueError(f"unsupported split {node.get('decision_type')}/{node.get('missing_type')}")
            feature[i], threshold[i], value[i] = node["split_feature"], node["threshold"], node["internal_value"]
            left[i] = add(node["left_child"])
            right[i] = add(node["right_child"])
            return i

        add(tree["tree_structure"])
        return {"feature": np.asarray(feature, dtype=np.int64), "threshold": np.asarray(threshold, dtype=float),
                "left": np.asarray(left, dtype=np.int64), "right": np.asarray(right, dtype=np.int64),
                "value": np.asarray(value, dtype=float)}

    @classmethod
    def from_dump(cls, dump: dict[str, Any]) -> TreeEnsemble:
        if dump.get("objective", "").split()[0] != "binary" or dump.get("num_tree_per_iteration") != 1:
            raise ValueError("only single-output binary LightGBM models are supported")
        return cls([cls._flatten(t) for t in dump["tree_info"]], int(dump["max_feature_idx"]) + 1)

    def raw(self, x: np.ndarray, contributions: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        x = np.asarray(x, dtype=float)
        n = len(x)
        score = np.zeros(n)
        contrib = np.zeros((n, self.n_features)) if contributions else None
        rows = np.arange(n)
        for t in self.trees:
            node = np.zeros(n, dtype=np.int64)
            if t["feature"][0] < 0:                    # a single-leaf tree
                score += t["value"][0]
                continue
            if contrib is not None:
                score += t["value"][0]
            active = t["feature"][node] >= 0
            while active.any():
                r, cur = rows[active], node[active]
                f = t["feature"][cur]
                nxt = np.where(x[r, f] <= t["threshold"][cur], t["left"][cur], t["right"][cur])
                if contrib is not None:
                    np.add.at(contrib, (r, f), t["value"][nxt] - t["value"][cur])
                node[active] = nxt
                active = t["feature"][node] >= 0
            if contrib is None:
                score += t["value"][node]
        return score + (contrib.sum(axis=1) if contrib is not None else 0.0), contrib


class LGBMModel:
    kind = "lightgbm"

    def __init__(self, dump: dict[str, Any]):
        self.dump = dump
        self.ensemble = TreeEnsemble.from_dump(dump)

    @staticmethod
    def train_booster(x: np.ndarray, y: np.ndarray, n_estimators: int, num_leaves: int) -> Any:
        """Native LightGBM training; only call this in a process without PyTorch loaded."""
        import lightgbm as lgb

        params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": num_leaves, "min_child_samples": 20,
                  "seed": SEED, "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1}
        return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=n_estimators)

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, n_estimators: int, num_leaves: int) -> LGBMModel:
        return cls(cls.train_booster(x, y, n_estimators, num_leaves).dump_model())

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.ensemble.raw(x)[0]))

    def contributions(self, x: np.ndarray) -> np.ndarray:
        c = self.ensemble.raw(x, contributions=True)[1]
        assert c is not None
        return c

    def to_json(self) -> dict[str, Any]:
        return self.dump

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LGBMModel:
        return cls(d)


def _ap(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s))


def _evaluate(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, Any]:
    return {"average_precision": _ap(y, s), "threshold": threshold,
            **binary_prf(y.tolist(), (s >= threshold).astype(int).tolist()),
            "at_0.5": binary_prf(y.tolist(), (s >= 0.5).astype(int).tolist())}


@dataclass
class Prepared:
    templates: list[str]
    x: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    ids: dict[str, list[str]]
    unmatched_contents: dict[str, int]


def prepare(progress: Callable[[str], None] = print) -> Prepared:
    events = load_events(progress)
    label = {s.block_id: int(s.label == "Anomaly") for s in hdfs.load()}
    row = {b: i for i, b in enumerate(events.block_ids)}
    ids = {s: read_split_ids("hdfs_v1", s) for s in ("train", "dev")}
    assert_train_only("hdfs_v1", ids["train"])
    train_rows = np.zeros(len(events.block_ids), dtype=bool)
    train_rows[[row[b] for b in ids["train"]]] = True
    # contents of train-session lines, in order of their first appearance in a train line
    train_seq = events.pair_content[train_rows[events.pair_block]]
    _, first = np.unique(train_seq, return_index=True)
    train_contents = train_seq[np.sort(first)]
    templates = mine_templates([events.contents[i] for i in train_contents])
    matcher = TemplateMatcher(templates)
    content_template = np.asarray([matcher.match(c) for c in events.contents], dtype=np.int64)
    x_all = count_matrix(events, content_template, len(templates))
    x = {s: x_all[[row[b] for b in v]] for s, v in ids.items()}
    y = {s: np.asarray([label[b] for b in v]) for s, v in ids.items()}
    dev_rows = np.zeros(len(events.block_ids), dtype=bool)
    dev_rows[[row[b] for b in ids["dev"]]] = True
    unmatched = {s: int((content_template[np.unique(events.pair_content[r[events.pair_block]])] < 0).sum())
                 for s, r in (("train", train_rows), ("dev", dev_rows))}
    return Prepared(templates, x, y, ids, unmatched)


def run_training(out_dir: Path = LOG_DETECTOR_DIR, progress: Callable[[str], None] = print) -> Path:
    t0 = time.perf_counter()
    p = prepare(progress)
    progress(f"{len(p.templates)} templates from train lines; prepared in {time.perf_counter() - t0:.0f}s")
    xtr, ytr, xdv, ydv = p.x["train"], p.y["train"], p.x["dev"], p.y["dev"]
    grid: dict[str, list[dict[str, Any]]] = {"logistic_regression": [], "lightgbm": []}
    fitted: dict[str, tuple[float, dict[str, Any], Any]] = {}
    families: tuple[tuple[str, list[dict[str, Any]], Callable[..., Any]], ...] = (
        ("logistic_regression", LR_GRID, LRModel.fit), ("lightgbm", LGBM_GRID, LGBMModel.fit))
    for family, params_list, fit in families:
        for params in params_list:
            start = time.perf_counter()
            model = fit(xtr, ytr, **params)
            ap = _ap(ydv, model.predict(xdv))
            grid[family].append({**params, "dev_average_precision": ap,
                                 "fit_seconds": round(time.perf_counter() - start, 1)})
            progress(f"{family} {params} dev AP={ap:.4f}")
            if family not in fitted or ap > fitted[family][0]:
                fitted[family] = (ap, params, model)
    results: dict[str, Any] = {}
    for family, (_, params, model) in fitted.items():
        s_dev = model.predict(xdv)
        thr = best_f1_threshold(ydv.tolist(), s_dev.tolist())
        results[family] = {"params": params, "dev": _evaluate(ydv, s_dev, thr),
                           "train": _evaluate(ytr, model.predict(xtr), thr)}
    # the numpy tree evaluator must reproduce LightGBM's own predictions (same seed -> same booster)
    native = LGBMModel.train_booster(xtr, ytr, **fitted["lightgbm"][1]).predict(xdv)
    parity = float(np.max(np.abs(native - fitted["lightgbm"][2].predict(xdv))))
    if parity > 1e-9:
        raise RuntimeError(f"numpy LightGBM scoring differs from LightGBM by {parity}")
    # the tool's default model: best dev F1, then best dev AP, then the simpler (logistic) model
    primary = max(results, key=lambda f: (results[f]["dev"]["f1"], results[f]["dev"]["average_precision"],
                                          f == "logistic_regression"))
    out_dir.mkdir(parents=True, exist_ok=True)
    lr_model, lgbm_model = fitted["logistic_regression"][2], fitted["lightgbm"][2]
    (out_dir / "logistic_regression.json").write_text(json.dumps(lr_model.to_json()))
    (out_dir / "lightgbm.json").write_text(json.dumps(lgbm_model.to_json()))
    train_sha = hashlib.sha256("\n".join(p.ids["train"]).encode()).hexdigest()[:16]
    meta = {"templates": p.templates, "mask_version": MASK_VERSION,
            "drain": {"depth": DRAIN_DEPTH, "sim_th": DRAIN_SIM},
            "primary": primary, "thresholds": {f: r["dev"]["threshold"] for f, r in results.items()},
            "params": {f: r["params"] for f, r in results.items()}, "train_ids_sha256": train_sha,
            "hdfs_manifest_sha256": manifest_sha("hdfs_v1"), "source_sha256": hdfs.HDFS.files[0].sha256}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    metrics = {"split": "dev", "sessions": {s: len(v) for s, v in p.ids.items()},
               "anomalies": {s: int(v.sum()) for s, v in p.y.items()}, "templates": len(p.templates),
               "unmatched_distinct_contents": p.unmatched_contents, "grid": grid, "models": results,
               "lightgbm_numpy_vs_native_max_abs_diff_dev": parity,
               "primary": primary}
    config = {"dataset": "hdfs_v1", "train_split": "train", "selection_split": "dev",
              "hdfs_manifest_sha256": manifest_sha("hdfs_v1"), "drain": meta["drain"], "mask_version": MASK_VERSION,
              "masks": [m[1] for m in MASKS], "lr_grid": LR_GRID, "lgbm_grid": LGBM_GRID,
              "lgbm_fixed": {"learning_rate": 0.05, "min_child_samples": 20},
              "selection": "dev average precision, then the threshold with the highest dev F1", "seed": SEED,
              "templates": p.templates, "saved_files_sha256": file_hashes(out_dir)}
    return log_run("m3_log_anomaly", config, metrics)


# --- inference (the analyze_logs tool) ------------------------------------------------------------

MAX_LINES = 20_000


@dataclass(frozen=True)
class SessionScore:
    session_id: str
    lines: int
    score: float
    anomalous: bool
    unmatched_lines: int
    top_templates: list[dict[str, Any]]   # {"template_id", "template", "count", "contribution"}


class LogAnomalyDetector:
    def __init__(self, templates: Sequence[str], model: LRModel | LGBMModel, threshold: float, model_name: str):
        self.templates = list(templates)
        self.matcher = TemplateMatcher(templates)
        self.model, self.threshold, self.model_name = model, threshold, model_name

    @classmethod
    def load(cls, model_dir: Path = LOG_DETECTOR_DIR, family: str | None = None) -> LogAnomalyDetector:
        meta = json.loads((model_dir / "meta.json").read_text())
        family = family or meta["primary"]
        model: LRModel | LGBMModel
        if family == "lightgbm":
            model = LGBMModel.from_json(json.loads((model_dir / "lightgbm.json").read_text()))
        else:
            model = LRModel.from_json(json.loads((model_dir / "logistic_regression.json").read_text()))
        return cls(meta["templates"], model, float(meta["thresholds"][family]), family)

    def vectorise(self, lines: Sequence[str]) -> tuple[np.ndarray, int]:
        x = np.zeros(len(self.templates) + 1, dtype=np.float32)
        for line in lines:
            tid = self.matcher.match(mask(line_content(line)))
            x[tid if tid >= 0 else len(self.templates)] += 1
        return x, int(x[-1])

    def analyze(self, text: str, top: int = 5) -> list[SessionScore]:
        """Groups lines by block id (a line with several ids counts for each; with no ids anywhere, the
        whole excerpt is one session) and scores each session. Only template ids, the learned template
        text and counts are returned - never the input lines themselves (C8)."""
        lines = [ln for ln in text.splitlines() if ln.strip()][:MAX_LINES]
        sessions: dict[str, list[str]] = {}
        for ln in lines:
            for b in sorted(set(BLOCK.findall(ln))) or ["excerpt"]:
                sessions.setdefault(b, []).append(ln)
        if len(sessions) > 1:
            sessions.pop("excerpt", None)   # lines without a block id belong to no session
        if not sessions:
            return []
        ids = list(sessions)
        vecs = [self.vectorise(sessions[s]) for s in ids]
        x = np.stack([v[0] for v in vecs])
        scores = self.model.predict(x)
        contrib = self.model.contributions(x)
        out = []
        for i, sid in enumerate(ids):
            order = [j for j in np.argsort(-contrib[i], kind="stable") if contrib[i][j] > 0 and x[i][j] > 0][:top]
            tops = [{"template_id": int(j) if j < len(self.templates) else -1,
                     "template": self.templates[j] if j < len(self.templates) else "<unmatched line>",
                     "count": int(x[i][j]), "contribution": round(float(contrib[i][j]), 4)} for j in order]
            out.append(SessionScore(session_id=sid, lines=len(sessions[sid]), score=float(scores[i]),
                                    anomalous=bool(scores[i] >= self.threshold), unmatched_lines=vecs[i][1],
                                    top_templates=tops))
        return out
