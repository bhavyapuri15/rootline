"""Read the logged evaluation runs in eval/results/ for the web client (C3: the UI shows only numbers
from these files, never computes or estimates its own).

A run is a top-level folder `<suite>_<split>_<UTC time>/` with `config.json` and `metrics.json`
(written by `python -m eval.run` and `python -m eval.gate`). Names are matched against that pattern and
looked up in the listing, so a request can never read a path outside eval/results/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rootline.config import EVAL_DIR

RESULTS_DIR = EVAL_DIR / "results"
RUN_NAME = re.compile(r"^(?P<suite>[a-z0-9]+)_(?P<split>dev|test)_(?P<ts>\d{8}T\d{6}Z)$")


def _summary(d: Path) -> dict[str, Any] | None:
    m = RUN_NAME.match(d.name)
    if not m or not (d / "metrics.json").is_file() or not (d / "config.json").is_file():
        return None
    try:
        config = json.loads((d / "config.json").read_text())
    except (OSError, ValueError):
        return None
    return {"name": d.name, "suite": m["suite"], "split": m["split"], "created_at": config.get("created_at"),
            "dataset": config.get("dataset"), "git_commit": config.get("git_commit")}


def list_runs(root: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """Newest first."""
    runs = [s for d in (root.iterdir() if root.is_dir() else []) if d.is_dir() and (s := _summary(d))]
    return sorted(runs, key=lambda r: r["name"].rsplit("_", 1)[-1], reverse=True)


def get_run(name: str, root: Path = RESULTS_DIR) -> dict[str, Any]:
    if not RUN_NAME.match(name):
        raise KeyError(name)
    d = root / name
    summary = _summary(d) if d.is_dir() else None
    if summary is None:
        raise KeyError(name)
    config = json.loads((d / "config.json").read_text())
    return {**summary, "systems": config.get("systems") if isinstance(config.get("systems"), dict) else None,
            "metrics": json.loads((d / "metrics.json").read_text())}
