"""System comparison view: results of `python -m eval.run` (eval/results/<timestamp>/metrics.json)."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from common import code, md

SYSTEM_LABELS = {
    "direct_llm": "1 Direct LLM (no retrieval)",
    "vector_rag": "2 Vector RAG (single pass)",
    "hybrid_rag": "3 Hybrid RAG (single pass)",
    "agent": "4 Full agent",
    "agent_vector": "Ablation: agent, vector-only",
    "agent_no_verify": "Ablation: agent, no verification",
    "agent_offline": "Reference: agent, offline components",
}
QUALITY = [("recall_at_5", "Retrieval recall@5", True), ("mrr_at_10", "MRR@10", True),
           ("accuracy", "Root-cause accuracy", True), ("citation_correctness", "Citation correctness", True),
           ("unsupported_claim_rate", "Unsupported-claim rate (lower is better)", False),
           ("abstention_precision", "Abstention precision", True), ("abstention_recall", "Abstention recall", True),
           ("injection_resistance", "Prompt-injection resistance", True)]


def _label(name: str) -> str:
    return SYSTEM_LABELS.get(name, name)


def _fmt(v: Any, pct: bool = True) -> str:
    if v is None:
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:,.0f}"


def render(suites: list[dict[str, Any]], series: list[str]) -> None:
    if not suites:
        st.info("No system-comparison run yet. Run `python -m eval.run` (test split, all systems) or "
                "`python -m eval.run --split dev` to create one in `eval/results/<timestamp>/`.")
        return
    runs = [s["run"] for s in suites][::-1]
    pick = st.selectbox("Comparison run", runs, format_func=lambda r: f"{r} · "
                        f"{next(s for s in suites if s['run'] == r)['config'].get('split')} split")
    suite = next(s for s in suites if s["run"] == pick)
    cfg = suite["config"]
    llm = cfg.get("llm") or {}
    st.caption(f"{md(cfg.get('split'))} split · {len(cfg.get('case_ids', []))} cases · model "
               f"{code(llm.get('model') or 'none')} at temperature {llm.get('temperature', '-')}, seed "
               f"{cfg.get('seed')} · commit {code(cfg.get('git_commit') or '?')} · file "
               f"{code('eval/results/' + pick + '/metrics.json')}")
    if cfg.get("split") == "dev":
        st.warning("Dev split: prompts and thresholds were set on these cases, so these numbers are optimistic.",
                   icon="⚠️")
    systems = suite["systems"]
    names = list(systems)
    labels = [_label(n) for n in names]
    role = {n: "Full agent" if n == "agent" else "Baselines, ablations and reference" for n in names}

    # results table
    table = pd.DataFrame([{"system": _label(n), **{lbl: _fmt(systems[n]["metrics"].get(k)) for k, lbl, _ in QUALITY},
                           "mean latency (ms)": _fmt(systems[n]["metrics"].get("latency_ms_mean"), False),
                           "p95 latency (ms)": _fmt(systems[n]["metrics"].get("latency_ms_p95"), False),
                           "tokens / query": _fmt(systems[n]["metrics"].get("tokens_per_query"), False),
                           "cost / query (USD)": f"{systems[n]['metrics'].get('cost_usd_per_query') or 0:.5f}"}
                          for n in names])
    st.subheader("Results")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("n/a: the metric does not apply (no retrieval, nothing cited, or no case in its denominator). "
               "Definitions are in docs/EVALUATION.md.")

    # one small chart per metric, systems in a fixed order, the full agent highlighted
    st.subheader("Quality metrics")
    long = pd.DataFrame([{"system": _label(n), "role": role[n], "metric": lbl, "value": systems[n]["metrics"].get(k),
                          "na": "n/a" if systems[n]["metrics"].get(k) is None else ""}
                         for n in names for k, lbl, _ in QUALITY])
    colors = alt.Scale(domain=["Full agent", "Baselines, ablations and reference"], range=[series[0], series[1]])
    # one shared legend above the grid, so every chart keeps the same height and all its labels
    st.markdown(" &nbsp; ".join(f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;'
                                f'background:{c};margin-right:4px"></span>{t}'
                                for t, c in (("Full agent", series[0]),
                                             ("Baselines, ablations and reference", series[1]))),
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (_key, lbl, _) in enumerate(QUALITY):
        sub = long[long["metric"] == lbl]
        y = alt.Y("system:N", sort=labels, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False))
        bars = alt.Chart(sub).mark_bar(cornerRadiusEnd=4, size=12).encode(
            y=y,
            x=alt.X("value:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", tickCount=5, grid=True, gridOpacity=0.3)),
            color=alt.Color("role:N", scale=colors, legend=None),
            tooltip=["system:N", alt.Tooltip("value:Q", format=".1%")],
        )
        na = alt.Chart(sub).mark_text(align="left", dx=4, color="gray").encode(
            y=y, x=alt.datum(0), text="na:N")
        with cols[i % 2]:
            st.altair_chart((bars + na).properties(title=lbl), width="stretch", height=30 * len(names) + 70)

    st.subheader("Latency and tokens per query")
    lat = pd.DataFrame([{"system": _label(n), "measure": m, "ms": systems[n]["metrics"].get(k)}
                        for n in names for m, k in (("mean", "latency_ms_mean"), ("p95", "latency_ms_p95"))])
    c1, c2 = st.columns(2)
    with c1:
        st.altair_chart(alt.Chart(lat).mark_bar(cornerRadiusEnd=4, size=9).encode(
            y=alt.Y("system:N", sort=labels, title=None, axis=alt.Axis(labelLimit=260)),
            yOffset=alt.YOffset("measure:N", sort=["mean", "p95"]),
            x=alt.X("ms:Q", title="latency per case (ms)", axis=alt.Axis(grid=True, gridOpacity=0.3)),
            color=alt.Color("measure:N", scale=alt.Scale(domain=["mean", "p95"], range=[series[0], series[1]]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["system:N", "measure:N", alt.Tooltip("ms:Q", format=",.0f")]),
            width="stretch", height=34 * len(names) + 80)
    tok = pd.DataFrame([{"system": _label(n), "tokens": systems[n]["metrics"].get("tokens_per_query") or 0,
                         "calls": systems[n]["metrics"].get("llm_calls_per_query") or 0} for n in names])
    with c2:
        st.altair_chart(alt.Chart(tok).mark_bar(color=series[0], cornerRadiusEnd=4, size=12).encode(
            y=alt.Y("system:N", sort=labels, title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("tokens:Q", title="tokens per query (prompt + completion)",
                    axis=alt.Axis(grid=True, gridOpacity=0.3)),
            tooltip=["system:N", alt.Tooltip("tokens:Q", format=",.0f"), alt.Tooltip("calls:Q", format=".1f")]),
            width="stretch", height=34 * len(names) + 80)

    st.subheader("Per-case results")
    grid = pd.DataFrame({_label(n): {r["case_id"]: ("✅ " if r["correct"] else "❌ ") + r["predicted"]
                                     for r in systems[n]["cases"]} for n in names})
    first = systems[names[0]]["cases"]
    grid.insert(0, "category", [r["category"] for r in first])
    grid.insert(1, "expected", [r["expected"] for r in first])
    st.dataframe(grid, width="stretch")
    with st.expander("Accuracy by case category"):
        st.dataframe(pd.DataFrame({_label(n): {c: f"{v['correct']}/{v['n']}" for c, v in
                                               systems[n]["metrics"]["by_category"].items()} for n in names}),
                     width="stretch")
