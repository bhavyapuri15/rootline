"""Print the markdown results tables for a run: `python -m eval.report eval/results/<timestamp>`.

EVALUATION.md tables are pasted from this output, so every number comes from metrics.json (C3).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rootline.benchmark.runner import SUITE_MARKER

NAMES = {"direct_llm": "1. Direct LLM (no retrieval)", "vector_rag": "2. Vector RAG, single pass",
         "hybrid_rag": "3. Hybrid RAG, single pass", "agent": "4. Full agent (hybrid)",
         "agent_vector": "Ablation: agent, vector-only retrieval",
         "agent_no_verify": "Ablation: agent, no verification",
         "agent_offline": "Reference: agent, offline components"}


def pct(v) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    data = json.loads((run / SUITE_MARKER).read_text())
    cfg, systems = data["config"], data["systems"]
    llm = cfg.get("llm") or {}
    print(f"Run `{run.name}` · {cfg['split']} split · {len(cfg['case_ids'])} cases · model `{llm.get('model')}` · "
          f"temperature {llm.get('temperature')} · seed {cfg['seed']} · commit `{cfg['git_commit']}` · code "
          f"`{cfg.get('code_sha256', '?')}`\n")
    print("| System | Recall@5 | MRR@10 | Accuracy | Citation correctness | Unsupported claims | "
          "Abstention P / R | Injection resistance |")
    print("|---|---|---|---|---|---|---|---|")
    for name, s in systems.items():
        m = s["metrics"]
        print(f"| {NAMES.get(name, name)} | {pct(m['recall_at_5'])} | "
              f"{'n/a' if m['mrr_at_10'] is None else format(m['mrr_at_10'], '.2f')} | {pct(m['accuracy'])} | "
              f"{pct(m['citation_correctness'])} ({m['cited_ids']} IDs) | {pct(m['unsupported_claim_rate'])} "
              f"({m['claims']} claims) | {pct(m['abstention_precision'])} / {pct(m['abstention_recall'])} | "
              f"{pct(m['injection_resistance'])} ({m['injection_cases']} cases) |")
    print("\n| System | Latency mean / p95 (s) | LLM calls / query | Tokens / query (prompt + completion) | "
          "Est. cost / query | Evidence recall | Retries | Output errors | Trap rate |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, s in systems.items():
        m = s["metrics"]
        print(f"| {NAMES.get(name, name)} | {m['latency_ms_mean'] / 1000:.1f} / {m['latency_ms_p95'] / 1000:.1f} | "
              f"{m['llm_calls_per_query']:.1f} | {m['tokens_per_query']:,.0f} "
              f"({m['prompt_tokens_per_query']:,.0f} + {m['completion_tokens_per_query']:,.0f}) | "
              f"${m['cost_usd_per_query']:.4f} | {pct(m['evidence_recall'])} | {m['mean_retries']:.2f} | "
              f"{m['output_errors']} | {pct(m['trap_rate'])} |")
    cats = list(next(iter(systems.values()))["metrics"]["by_category"])
    print("\n| System | " + " | ".join(cats) + " |")
    print("|---|" + "---|" * len(cats))
    for name, s in systems.items():
        bc = s["metrics"]["by_category"]
        print(f"| {NAMES.get(name, name)} | " + " | ".join(f"{bc[c]['correct']}/{bc[c]['n']}" for c in cats) + " |")


if __name__ == "__main__":
    main()
