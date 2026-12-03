"""Read-only tools the agent can call. None of them writes anything or talks to a machine (C7).

analyze_logs (M3): scores a log excerpt with the log-anomaly detector trained on D3 train sessions
(rootline/ml/logs.py) and returns the score, the decision threshold chosen on dev, and the learned
templates that pushed the score up. The input is untrusted (C8): it is only matched against learned
templates, and no part of it is copied into the result except validated block ids and counts.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from rootline.agent.schema import LogAnalysis, SessionAnalysis, TemplateHit
from rootline.config import LOG_DETECTOR_DIR

if TYPE_CHECKING:  # pragma: no cover
    from rootline.ml.logs import LogAnomalyDetector

MAX_SESSIONS = 10
MAX_TEMPLATES = 10

LogAnalyzer = Callable[[str], LogAnalysis | None]


def analyze_logs(log_text: str, detector: LogAnomalyDetector | None = None) -> LogAnalysis | None:
    """None when there is no log text or no trained detector."""
    detector = detector if detector is not None else load_detector()
    if detector is None or not log_text.strip():
        return None
    sessions = detector.analyze(log_text, top=5)
    if not sessions:
        return None
    ranked = sorted(sessions, key=lambda s: (-s.score, s.session_id))
    merged: dict[int, TemplateHit] = {}
    for s in ranked:
        if not s.anomalous:
            continue
        for t in s.top_templates:
            hit = merged.get(t["template_id"])
            if hit is None:
                merged[t["template_id"]] = TemplateHit(**t)
            else:
                hit.count += t["count"]
                hit.contribution = round(hit.contribution + t["contribution"], 4)
    top = sorted(merged.values(), key=lambda h: (-h.contribution, h.template_id))[:MAX_TEMPLATES]
    return LogAnalysis(
        model=detector.model_name, threshold=detector.threshold, score=ranked[0].score,
        anomalous=any(s.anomalous for s in ranked), lines_analysed=_lines_in_sessions(log_text),
        unmatched_lines=_unmatched_lines(log_text, detector),
        sessions=[SessionAnalysis(session_id=s.session_id, lines=s.lines, score=s.score, anomalous=s.anomalous,
                                  unmatched_lines=s.unmatched_lines,
                                  top_templates=[TemplateHit(**t) for t in s.top_templates])
                  for s in ranked[:MAX_SESSIONS]],
        anomalous_templates=top)


def _session_lines(log_text: str) -> list[str]:
    """Distinct input lines that belong to a session: the lines with a block id, or every line when
    none has one (the detector's grouping)."""
    from rootline.ml.logs import BLOCK, MAX_LINES

    lines = [ln for ln in log_text.splitlines() if ln.strip()][:MAX_LINES]
    with_block = [ln for ln in lines if BLOCK.search(ln)]
    return with_block or lines


def _lines_in_sessions(log_text: str) -> int:
    return len(_session_lines(log_text))


def _unmatched_lines(log_text: str, detector: LogAnomalyDetector) -> int:
    """Distinct session lines that match no learned template (each line counted once)."""
    from rootline.ml.logs import line_content, mask

    return sum(1 for ln in _session_lines(log_text) if detector.matcher.match(mask(line_content(ln))) < 0)


@lru_cache(maxsize=1)
def _load(model_dir: Path) -> LogAnomalyDetector | None:
    from rootline.ml.logs import LogAnomalyDetector

    if not (model_dir / "meta.json").exists():
        return None
    return LogAnomalyDetector.load(model_dir)


def load_detector(model_dir: Path = LOG_DETECTOR_DIR) -> LogAnomalyDetector | None:
    """The trained detector, or None if `python -m rootline.ml logs` has not been run."""
    return _load(model_dir)


def default_log_analyzer() -> LogAnalyzer | None:
    return analyze_logs if load_detector() is not None else None
