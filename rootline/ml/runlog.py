"""Run logging for the ML components: eval/results/ml/<component>_<UTC timestamp>/.

- config.json   component, split(s) used, hyper-parameters, git commit, code fingerprint, the
                manifest hashes of the dataset splits, pinned model revisions
- metrics.json  every number a doc may quote (C3)
- outputs/*.jsonl  optional per-item rows, so metrics can be recomputed
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rootline.config import EVAL_DIR
from rootline.datasets.splits import SPLITS_DIR

ML_RESULTS_DIR = EVAL_DIR / "results" / "ml"
NOTICE = ("Real-world public datasets (see docs/DATASETS.md); dev split only - test-split results are "
          "produced by the evaluation suite.")


def manifest_sha(key: str) -> str:
    return hashlib.sha256((SPLITS_DIR / key / "manifest.json").read_bytes()).hexdigest()[:16]


def log_run(component: str, config: dict[str, Any], metrics: dict[str, Any],
            outputs: dict[str, list[dict[str, Any]]] | None = None, root: Path = ML_RESULTS_DIR) -> Path:
    from rootline.benchmark.runner import code_fingerprint
    from rootline.evaluation import _git_commit

    now = datetime.now(UTC)
    out = root / f"{component}_{now.strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=False)
    full = {"component": component, "notice": NOTICE, "created_at": now.isoformat(), "git_commit": _git_commit(),
            "code_sha256": code_fingerprint(), "python": sys.version.split()[0], "platform": platform.platform(),
            **config}
    (out / "config.json").write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    for name, rows in (outputs or {}).items():
        (out / "outputs").mkdir(exist_ok=True)
        with (out / "outputs" / f"{name}.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    return out


def latest_run(component: str, root: Path = ML_RESULTS_DIR) -> Path | None:
    runs = sorted(p for p in root.glob(f"{component}_*") if (p / "metrics.json").exists())
    return runs[-1] if runs else None


def file_hashes(directory: Path) -> dict[str, str]:
    """SHA-256 of every file saved in a model directory (shows whether a re-run reproduced it)."""
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(directory.iterdir()) if f.is_file()}

