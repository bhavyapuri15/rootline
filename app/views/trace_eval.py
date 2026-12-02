"""Trace & Evaluation: the execution trace of any agent run, and charts of logged evaluation runs."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st
import suite_view
from common import STATUS_ICON, banner, code, fetch, md, series

banner()
SERIES = series()
st.title("Trace & evaluation")
tab_trace, tab_eval = st.tabs(["Execution trace", "Evaluation"])

with tab_trace:
    runs = fetch("/runs", limit=200)
    if not runs:
        st.info("No agent runs yet. Diagnose an incident first.")
    else:
        ids = [r["run_id"] for r in runs]
        wanted = st.session_state.get("trace_run_id")
        labels = {r["run_id"]: f"{r['run_id']} · {r['created_at'][:19].replace('T', ' ')} · "
                               f"{STATUS_ICON.get(r['status'] or '', '❔')} {r['status'] or r['outcome']} · "
                               f"{(r['incident_input'] or {}).get('machine_id') or '?'} "
                               f"{(r['incident_input'] or {}).get('error_code') or ''}" for r in runs}
        run_id = st.selectbox("Run", ids, index=ids.index(wanted) if wanted in ids else 0,
                              format_func=lambda r: labels.get(r, r))
        run = fetch(f"/runs/{run_id}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Outcome", run["outcome"])
        c2.metric("Status", run["status"] or "-")
        c3.metric("Retries", run["retries"])
        c4.metric("Latency", f"{run['latency_ms']:.0f} ms")
        comp = run["components"]
        st.caption(f"Components: diagnoser `{comp.get('diagnoser')}` · judge `{comp.get('judge')}` · rewriter "
                   f"`{comp.get('rewriter')}` · retriever `{comp.get('retriever')}` · max retries "
                   f"{comp.get('max_retries')} · model `{comp.get('llm_model') or 'none (offline)'}`")
        if run["follow_up_questions"]:
            st.info("Follow-up questions asked: " + " · ".join(run["follow_up_questions"]))
        if run.get("uploads"):
            st.caption("Uploads (untrusted, not in KB): " + ", ".join(code(u["name"]) for u in run["uploads"]))

        events = run["trace"]
        df = pd.DataFrame([{"seq": e["seq"], "kind": e["kind"], "name": e["name"], "latency_ms": e["latency_ms"],
                            "details": json.dumps(e["data"], ensure_ascii=False)[:400]} for e in events])
        nodes = df[df["kind"] == "node"].copy()
        if not nodes.empty:
            nodes["step"] = nodes["seq"].astype(str).str.zfill(3) + " " + nodes["name"]
            st.subheader("Node latency")
            st.caption("One bar per node visit, in execution order. A retry shows up as repeated "
                       "retrieve → generate_diagnosis → verify visits.")
            chart = alt.Chart(nodes).mark_bar(color=SERIES[0], cornerRadiusEnd=4, size=14).encode(
                x=alt.X("latency_ms:Q", title="latency (ms)", axis=alt.Axis(grid=True, gridOpacity=0.3)),
                y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                tooltip=[alt.Tooltip("name:N", title="node"), alt.Tooltip("latency_ms:Q", title="ms", format=".1f"),
                         alt.Tooltip("seq:Q", title="seq")],
            )
            st.altair_chart(chart, width="stretch", height=max(120, 28 * len(nodes) + 50))

        st.subheader("Retrieval, verification and retries")
        for e in events:
            d = e["data"]
            if e["kind"] == "tool" and "retrieved_ids" in d:
                st.markdown(f"**{e['seq']}\\. {md(e['name'])}** ({md(', '.join(d.get('doc_types') or []))}, "
                            f"k={d.get('k')}, {e['latency_ms']:.0f} ms) — query: {code(d.get('query', '')[:160])}")
                st.write(" ".join(code(i) for i in d["retrieved_ids"]) or "_nothing retrieved_")
            elif e["kind"] == "verify" and e["name"] == "citation_check":
                st.markdown(f"**{e['seq']}\\. citation check:** " + ("✅ all cited IDs were retrieved" if d["ok"]
                            else f"❌ not retrieved: {md(', '.join(d['invalid_ids']))}"))
            elif e["kind"] == "verify" and e["name"].startswith("support_check"):
                st.markdown(f"{e['seq']}\\. support {code(d.get('cause'))} ← {code(d.get('chunk_id'))}: "
                            f"{'✅' if d.get('supported') else '❌'} {md(d.get('reason', ''))}")
            elif e["kind"] == "verify" and e["name"] == "result":
                st.markdown(f"**{e['seq']}\\. verification:** {'✅ passed' if d['verified'] else '❌ failed'}"
                            + (f" — {md('; '.join(d['problems']))}" if d.get("problems") else ""))
            elif e["kind"] == "retry":
                st.warning(f"{e['seq']}\\. retry {d.get('retry')}: {md(d.get('reason', ''))}", icon="🔁")
            elif e["kind"] == "decision" and e["name"] == "error":
                st.error(f"{e['seq']}\\. run error: {md(d.get('error'))}")
        with st.expander("All trace events (table)"):
            st.dataframe(df, hide_index=True, width="stretch")
        with st.expander("Raw trace JSON"):
            st.json(events, expanded=False)

with tab_eval:
    sub_suite, sub_single = st.tabs(["System comparison", "Single-configuration runs"])
    with sub_suite:
        suite_view.render(fetch("/evaluations/suites"), SERIES)
    with sub_single:
        results = fetch("/evaluations")
        if not results:
            st.info("No evaluation runs logged yet. Run `python scripts/run_eval.py --split dev` to create one in "
                    "`eval/results/`. Charts appear here once results exist.")
        else:
            st.caption("Every number on this tab is read from a results file in `eval/results/`. The dev split "
                       "was used to set thresholds, so dev numbers are optimistic; the test split is for final "
                       "reporting only.")
            splits = sorted({r["split"] for r in results})
            split = st.radio("Split", splits, horizontal=True, index=splits.index("dev") if "dev" in splits else 0)
            rs = [r for r in results if r["split"] == split]
            # latest run per (diagnoser, retriever) configuration
            latest: dict[str, dict] = {}
            for r in sorted(rs, key=lambda r: r["created_at"]):
                c = r["components"] or {}
                latest[f"{c.get('diagnoser')} / {c.get('retriever')}"] = r
            configs = list(latest)
            colors = {cfg: SERIES[i] for i, cfg in enumerate(configs[: len(SERIES)])}

            metric_names = {"accuracy": "accuracy", "top1_accuracy_answerable": "top-1 (answerable)",
                            "abstention_recall": "abstention recall", "abstention_precision": "abstention precision",
                            "trap_rate": "trap rate (lower is better)", "citation_validity": "citation validity",
                            "evidence_recall": "evidence recall"}
            rows = [{"configuration": cfg, "metric": label, "value": latest[cfg]["metrics"].get(key),
                     "file": latest[cfg]["file"], "n": latest[cfg]["metrics"]["n_cases"]}
                    for cfg in configs for key, label in metric_names.items()
                    if latest[cfg]["metrics"].get(key) is not None]
            st.subheader(f"Metrics by configuration ({split} split, latest run each)")
            if len(configs) > len(SERIES):
                st.caption(f"Showing the first {len(SERIES)} configurations; all are in the table below.")
            mdf = pd.DataFrame(rows)
            chart = alt.Chart(mdf[mdf["configuration"].isin(colors)]).mark_bar(cornerRadiusEnd=4, size=10).encode(
                y=alt.Y("metric:N", sort=list(metric_names.values()), title=None, axis=alt.Axis(labelLimit=260)),
                yOffset=alt.YOffset("configuration:N", sort=configs),
                x=alt.X("value:Q", title="share of cases", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", grid=True, gridOpacity=0.3, tickCount=5)),
                color=alt.Color("configuration:N", sort=configs,
                                scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["configuration:N", "metric:N", alt.Tooltip("value:Q", format=".1%"), "n:Q", "file:N"],
            )
            st.altair_chart(chart, width="stretch", height=46 * len(metric_names) + 60)
            st.dataframe(mdf.pivot(index="metric", columns="configuration", values="value"), width="stretch")

            lat = pd.DataFrame([{"configuration": cfg, "mean latency (ms)": latest[cfg]["metrics"]["latency_ms_mean"],
                                 "p95 latency (ms)": latest[cfg]["metrics"]["latency_ms_p95"],
                                 "mean retries": latest[cfg]["metrics"]["mean_retries"]} for cfg in configs])
            st.subheader("Latency per case")
            st.altair_chart(alt.Chart(lat).mark_bar(color=SERIES[0], cornerRadiusEnd=4, size=14).encode(
                y=alt.Y("configuration:N", title=None, sort=configs, axis=alt.Axis(labelLimit=260)),
                x=alt.X("mean latency (ms):Q", axis=alt.Axis(grid=True, gridOpacity=0.3)),
                tooltip=list(lat.columns)), width="stretch", height=40 * len(configs) + 60)
            st.dataframe(lat, hide_index=True, width="stretch")

            st.subheader("Per-case results")
            newest_first = sorted(rs, key=lambda r: r["created_at"], reverse=True)
            pick = st.selectbox("Run file", [r["file"] for r in newest_first])
            run = next(r for r in rs if r["file"] == pick)
            cat = pd.DataFrame([{"category": k, **v} for k, v in run["metrics"]["by_category"].items()])
            st.altair_chart(alt.Chart(cat).mark_bar(color=SERIES[0], cornerRadiusEnd=4, size=14).encode(
                y=alt.Y("category:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
                x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=True, tickCount=5,
                                                                                    gridOpacity=0.3)),
                tooltip=["category:N", "n:Q", "correct:Q", alt.Tooltip("accuracy:Q", format=".0%")],
            ).properties(title="Accuracy by case category"), width="stretch", height=34 * len(cat) + 80)
            cases = pd.DataFrame(run["cases"])
            st.dataframe(cases[["case_id", "category", "expected", "predicted", "correct", "status",
                                "evidence_sufficiency", "retries", "latency_ms", "fell_for_trap", "citations_valid"]],
                         hide_index=True, width="stretch")
            st.caption(f"File `eval/results/{run['file']}` · commit {run.get('git_commit') or '?'} · "
                       f"created {run['created_at'][:19].replace('T', ' ')} UTC")
