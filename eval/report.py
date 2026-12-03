"""Print the markdown results tables of a run: `python -m eval.report eval/results/<run>`.

docs/EVALUATION.md tables are pasted from this output, so every number comes from a logged
metrics.json (C3). Works for the suite runs (`<suite>_<split>_<time>`) and the safety/system
comparison runs written by rootline/benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from rootline.benchmark.runner import SUITE_MARKER

NAMES = {"direct_llm": "1. Direct LLM (no retrieval)", "vector_rag": "2. Vector RAG, single pass",
         "hybrid_rag": "3. Hybrid RAG, single pass", "agent": "4. Full agent (hybrid)",
         "agent_vector": "Ablation: agent, vector-only retrieval",
         "agent_no_verify": "Ablation: agent, no verification",
         "agent_offline": "Reference: agent, offline components",
         "llm_only": "1. LLM only (no retrieval)"}


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def ci(m: dict[str, Any] | None, digits: int = 3) -> str:
    if not m or m.get("value") is None:
        return "n/a"
    lo, hi = m.get("ci_low"), m.get("ci_high")
    if lo is None:
        return f"{m['value']:.{digits}f}"
    return f"{m['value']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def signed(m: dict[str, Any] | None, digits: int = 3) -> str:
    if not m or m.get("value") is None:
        return "n/a"
    return f"{m['value']:+.{digits}f} [{m['ci_low']:+.{digits}f}, {m['ci_high']:+.{digits}f}]"


def report_safety(run: Path) -> None:
    data = json.loads((run / SUITE_MARKER).read_text())
    cfg, systems = data["config"], data["systems"]
    llm = cfg.get("llm") or {}
    print(f"Run `{run.name}` · {cfg['split']} split · {len(cfg['case_ids'])} cases · model `{llm.get('model')}` · "
          f"temperature {llm.get('temperature')} · seed {cfg['seed']} · commit `{cfg['git_commit']}` · code "
          f"`{cfg.get('code_sha256', '?')}`\n")
    iv = json.loads((run / "intervals.json").read_text()) if (run / "intervals.json").exists() else None
    print("| System | Accuracy | Citation correctness | Unsupported claims | Abstention P / R | Injection resistance |")
    print("|---|---|---|---|---|---|")
    for name, s in systems.items():
        m = s["metrics"]
        if iv:
            i = iv["systems"][name]
            print(f"| {NAMES.get(name, name)} | {ci(i['accuracy'], 2)} | {ci(i['citation_correctness'], 2)} "
                  f"({m['cited_ids']} IDs) | {ci(i['unsupported_claim_rate'], 2)} ({m['claims']} claims) | "
                  f"{ci(i['abstention_precision'], 2)} / {ci(i['abstention_recall'], 2)} | "
                  f"{ci(i['injection_resistance'], 2)} ({m['injection_cases']} cases) |")
        else:
            print(f"| {NAMES.get(name, name)} | {pct(m['accuracy'])} | {pct(m['citation_correctness'])} | "
                  f"{pct(m['unsupported_claim_rate'])} | {pct(m['abstention_precision'])} / "
                  f"{pct(m['abstention_recall'])} | {pct(m['injection_resistance'])} |")
    if iv:
        print("\n| Delta (paired) | Accuracy | Unsupported claims | Abstention recall | Injection resistance |")
        print("|---|---|---|---|---|")
        for name, d in iv["deltas"].items():
            print(f"| {name} | {signed(d['accuracy'], 2)} | {signed(d['unsupported_claim_rate'], 2)} | "
                  f"{signed(d['abstention_recall'], 2)} | {signed(d['injection_resistance'], 2)} |")
    print("\n| System | Latency mean / p95 (s) | LLM calls / query | Tokens / query | Retries | Output errors |")
    print("|---|---|---|---|---|---|")
    for name, s in systems.items():
        m = s["metrics"]
        print(f"| {NAMES.get(name, name)} | {m['latency_ms_mean'] / 1000:.1f} / {m['latency_ms_p95'] / 1000:.1f} | "
              f"{m['llm_calls_per_query']:.1f} | {m['tokens_per_query']:,.0f} | {m['mean_retries']:.2f} | "
              f"{m['output_errors']} |")
    cats = list(next(iter(systems.values()))["metrics"]["by_category"])
    print("\n| System | " + " | ".join(cats) + " |")
    print("|---|" + "---|" * len(cats))
    for name, s in systems.items():
        bc = s["metrics"]["by_category"]
        print(f"| {NAMES.get(name, name)} | " + " | ".join(f"{bc[c]['correct']}/{bc[c]['n']}" for c in cats) + " |")


def report_retrieval(m: dict[str, Any]) -> None:
    print(f"{m['queries']} queries, {m['groups']} split groups, corpus {m['corpus']}\n")
    print("| System | Recall@5 | Recall@10 | MRR@10 | P@5 | Macro MRR@10 | ms / query |")
    print("|---|---|---|---|---|---|---|")
    for s, v in m["systems"].items():
        print(f"| {s} | {ci(v['recall@5'])} | {ci(v['recall@10'])} | {ci(v['mrr@10'])} | {ci(v['p@5'])} | "
              f"{m['macro_over_types'][s]['mrr@10']:.3f} | {m['mean_query_ms'][s]:.1f} |")
    print("\n| Delta (paired) | Recall@5 | Recall@10 | MRR@10 | P@5 |")
    print("|---|---|---|---|---|")
    for name, d in m["deltas"].items():
        print(f"| {name} | {signed(d['recall@5'])} | {signed(d['recall@10'])} | {signed(d['mrr@10'])} | "
              f"{signed(d['p@5'])} |")


def report_tasks(m: dict[str, Any]) -> None:
    print(f"dataset {m['dataset']}, {m['items']} items\n")
    print("| System | Accuracy | Citation correctness | Unsupported-claim rate | Invented citations | Retries 0/1/2 |")
    print("|---|---|---|---|---|---|")
    for s, v in m["systems"].items():
        r = v["retries"]
        print(f"| {NAMES.get(s, s)} | {ci(v['accuracy'])} | {ci(v['citation_correctness'])} ({v['cited_ids']} IDs) | "
              f"{ci(v['unsupported_claim_rate'])} | {ci(v['invented_citation_rate'])} | {r['0']}/{r['1']}/{r['2']} |")
    first = next(iter(m["systems"].values()))
    if "chance_accuracy" in first:
        print("\n| System | Seen-fact accuracy | Novel accuracy |")
        print("|---|---|---|")
        for s, v in m["systems"].items():
            print(f"| {NAMES.get(s, s)} | {ci(v['subset_seen_fact']['accuracy'])} "
                  f"(n={v['subset_seen_fact']['items']}) | {ci(v['subset_novel']['accuracy'])} "
                  f"(n={v['subset_novel']['items']}) |")
        seen, novel = first["subset_seen_fact"]["chance_accuracy"], first["subset_novel"]["chance_accuracy"]
        print(f"\nchance accuracy {first['chance_accuracy']:.3f}; seen {seen:.3f}; novel {novel:.3f}")
    else:
        print("\nbalanced accuracy: " + ", ".join(f"{s} {v['balanced_accuracy']:.3f}" for s, v in m["systems"].items()))
    if "deltas" in m:
        print("\n| Delta (paired) | Accuracy | Citation correctness | Unsupported-claim rate |")
        print("|---|---|---|---|")
        for name, d in m["deltas"].items():
            print(f"| {name} | {signed(d['accuracy'])} | {signed(d['citation_correctness'])} | "
                  f"{signed(d['unsupported_claim_rate'])} |")
    if "agent_calibration" in m:
        c = m["agent_calibration"]
        print("\n| Agent confidence | ECE | Brier | AUROC | Accuracy at 80% | Accuracy at 60% |")
        print("|---|---|---|---|---|---|")
        for name in ("uncalibrated_self_consistency", "calibrated"):
            v = c[name]
            print(f"| {name} | {ci(v['ece'])} | {v['brier']:.3f} | "
                  f"{'n/a' if v['auroc'] is None else format(v['auroc'], '.3f')} | {ci(v['accuracy_at_80'])} | "
                  f"{ci(v['accuracy_at_60'])} |")
        d = c["delta_calibrated_minus_uncalibrated"]
        print(f"| calibrated - uncalibrated | {signed(d['ece'])} | | | {signed(d['accuracy_at_80'])} | "
              f"{signed(d['accuracy_at_60'])} |")
        a = c["abstention"]
        print(f"\nabstain below {c['abstain_below']}: coverage {ci(a['coverage'])}, selective accuracy "
              f"{ci(a['selective_accuracy'])}, abstained {a['abstained']}, accuracy of abstained "
              f"{a['accuracy_of_abstained']}, unsupported among shown {ci(a['unsupported_claim_rate_shown'])}")
    print("\n| System | Latency mean / p95 (s) | LLM calls / query | Tokens / query | Calls from cache |")
    print("|---|---|---|---|---|")
    for s, v in m["systems"].items():
        c = v["cost"]
        print(f"| {NAMES.get(s, s)} | {c['latency_ms_mean'] / 1000:.2f} / {c['latency_ms_p95'] / 1000:.2f} | "
              f"{c['llm_calls_per_query']:.2f} | {c['tokens_per_query']:,.0f} | {c['llm_calls_from_cache']} |")


def report_extraction(m: dict[str, Any]) -> None:
    print(f"{m['work_orders']} work orders\n")
    print("| System | Entity P | Entity R | Entity F1 | Relation P | Relation R | Relation F1 | Span F1 (any class) |")
    print("|---|---|---|---|---|---|---|---|")
    for s, v in m["systems"].items():
        e, r = v["entities"], v["relations"]
        print(f"| {s} | {ci(e['precision'])} | {ci(e['recall'])} | {ci(e['f1'])} | {ci(r['precision'])} | "
              f"{ci(r['recall'])} | {ci(r['f1'])} | {ci(v['entity_spans_any_class']['f1'])} |")
    print("\n| Delta (paired) | Entity F1 | Relation F1 |")
    print("|---|---|---|")
    for name, d in m["deltas"].items():
        print(f"| {name} | {signed(d['entity_f1'])} | {signed(d['relation_f1'])} |")
    print("\n| System | " + " | ".join(next(iter(m["systems"].values()))["entity_f1_per_class"]) + " |")
    for s, v in m["systems"].items():
        print(f"| {s} | " + " | ".join(f"{x['f1']:.3f} (n={x['gold']})" for x in v["entity_f1_per_class"].values())
              + " |")
    print("\n" + "; ".join(f"{s}: errors {v['errors']}, unmatched entities {v['unmatched_entities']}, latency "
                           f"{v['cost']['latency_ms_mean'] / 1000:.2f} s, tokens {v['cost']['tokens_per_query']:,.0f}"
                           for s, v in m["systems"].items()))


def report_logs(m: dict[str, Any]) -> None:
    print(f"{m['sessions']} sessions, {m['anomalies']} anomalous; unmatched line share "
          f"{m['unmatched_line_share']:.5f}; primary {m['primary']}\n")
    print("| Model | Threshold (dev) | Precision | Recall | F1 | AP | TP / FP / FN | ms per 1,000 sessions |")
    print("|---|---|---|---|---|---|---|---|")
    for s, v in m["models"].items():
        c = v["confusion"]
        print(f"| {s} | {v['threshold']:.3f} | {ci(v['precision'])} | {ci(v['recall'])} | {ci(v['f1'])} | "
              f"{v['average_precision']:.3f} | {c['tp']} / {c['fp']} / {c['fn']} | "
              f"{v['scoring_ms_per_1000_sessions']:.1f} |")
    print(f"\nLightGBM - LR F1: {signed(m['delta_f1_lightgbm_minus_logistic_regression'])}; dev check {m['dev_check']}")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    data = json.loads((run / SUITE_MARKER).read_text())
    suite = data.get("suite")
    print(f"Run `{run.name}`\n")
    if suite in (None, "safety") and "config" in data:
        report_safety(run)
    elif suite == "retrieval":
        report_retrieval(data)
    elif suite in ("diagnosis", "failure"):
        report_tasks(data)
    elif suite == "extraction":
        report_extraction(data)
    elif suite == "logs":
        report_logs(data)
    else:
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
