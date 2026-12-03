"""Systems suite: latency, model calls, tokens and cost per query of every system, collected from
the latest logged run of each suite on the same split (so the numbers stay tied to those runs).

Latency is wall-clock per query on the development laptop with the local model (one request at a
time); a call served from the response cache is charged its originally measured latency. Cost is
tokens x the configured price (0 USD for the local model); tokens are the portable measure.
"""

from __future__ import annotations

import json
from typing import Any

from eval.suites.common import latest_suite_run, write_run

SAFETY_KEYS = ("latency_ms_mean", "latency_ms_p95", "llm_calls_per_query", "tokens_per_query",
               "prompt_tokens_per_query", "completion_tokens_per_query", "cost_usd_per_query")


def run(split: str = "test") -> Any:
    sources: dict[str, str] = {}
    table: dict[str, dict[str, Any]] = {}
    for suite in ("retrieval", "diagnosis", "extraction", "logs", "failure", "safety"):
        run_dir = latest_suite_run(suite, split)
        if run_dir is None:
            continue
        sources[suite] = run_dir.name
        m = json.loads((run_dir / "metrics.json").read_text())
        if suite == "retrieval":
            table[suite] = {s: {"latency_ms_mean": v, "llm_calls_per_query": 0.0, "tokens_per_query": 0.0}
                            for s, v in m["mean_query_ms"].items()}
        elif suite == "logs":
            table[suite] = {s: {"latency_ms_per_1000_sessions": v["scoring_ms_per_1000_sessions"],
                                "llm_calls_per_query": 0.0, "tokens_per_query": 0.0} for s, v in m["models"].items()}
        elif suite == "safety":
            table[suite] = {s: {k: v["metrics"][k] for k in SAFETY_KEYS} for s, v in m["systems"].items()}
        else:
            table[suite] = {s: v["cost"] for s, v in m["systems"].items()}
    if not sources:
        raise SystemExit(f"no suite runs on the {split} split to summarise")
    return write_run("systems", split, {"sources": sources}, {"sources": sources, "per_suite": table})
