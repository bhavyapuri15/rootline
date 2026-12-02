"""Knowledge Base: search and filter incidents, documents and reports; search the indexed chunks."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from common import STATUS_ICON, banner, catalog, code, fetch, md

banner()
st.title("Knowledge base")
st.caption("Trusted evidence = the curated synthetic seed data plus incidents a person approved. Uploads and "
           "agent suggestions are stored with their provenance but are never trusted evidence.")

tab_inc, tab_docs, tab_search, tab_reports = st.tabs(["Incidents", "Documents", "Search evidence", "Reports"])
cat = catalog()

with tab_inc:
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    q = c1.text_input("Search text", placeholder="symptom, cause or resolution words")
    machine = c2.selectbox("Machine", ["", *[m["machine_id"] for m in cat["machines"]]])
    err_code = c3.selectbox("Error code", ["", *[e["code"] for e in cat["error_codes"]]])
    cat_names = {x["code"]: x["name"] for x in cat["categories"]}
    category = c4.selectbox("Category", ["", *[c["code"] for c in cat["categories"]]],
                            format_func=lambda c: c and f"{c} — {cat_names[c]}")
    trust = c5.selectbox("Trust", ["all", "trusted only", "untrusted only"])
    cause = st.selectbox("Root cause", ["", *[rc["root_cause_id"] for rc in cat["root_causes"]]])
    rows = fetch("/incidents", q=q, machine_id=machine, error_code=err_code, category=category,
                     root_cause_id=cause, limit=1000,
                     trusted={"all": None, "trusted only": True, "untrusted only": False}[trust])
    st.write(f"**{len(rows)}** incidents")
    if rows:
        df = pd.DataFrame(rows)
        df["symptoms"] = df["symptoms"].map(lambda s: "; ".join(s))
        st.dataframe(df[["incident_id", "date", "machine_id", "error_code", "root_cause_id", "symptoms",
                         "resolution", "downtime_min", "trusted", "provenance", "source_report_id"]],
                     hide_index=True, width="stretch")
        pick = st.selectbox("Show incident", [r["incident_id"] for r in rows])
        sel = next(r for r in rows if r["incident_id"] == pick)
        st.markdown(f"**{md(sel['incident_id'])}** · {md(sel['machine_id'])} · {md(sel['error_code'])} · "
                    f"{'trusted' if sel['trusted'] else 'untrusted'} · provenance {code(sel['provenance'])}")
        st.markdown(f"**Confirmed cause:** {md(sel['root_cause_id'] or '-')} — {md(sel['root_cause'])}")
        st.markdown(f"**Resolution:** {md(sel['resolution'] or '-')}")
        if sel["log_excerpt"]:
            st.code(sel["log_excerpt"], language=None)

with tab_docs:
    dtype = st.radio("Type", ["all", "manual", "bulletin", "upload"], horizontal=True)
    docs = fetch("/documents", doc_type=None if dtype == "all" else dtype, limit=1000)
    st.write(f"**{len(docs)}** documents")
    if docs:
        df = pd.DataFrame(docs)
        df["sections"] = df["chunk_ids"].map(len)
        st.dataframe(df[["doc_id", "name", "doc_type", "title", "revision", "published", "sections",
                         "in_knowledge_base", "provenance", "size_bytes", "run_id"]],
                     hide_index=True, width="stretch")
        manuals = [d for d in docs if d["chunk_ids"]]
        if manuals:
            doc = st.selectbox("Browse sections of", [d["doc_id"] for d in manuals])
            for cid in next(d for d in manuals if d["doc_id"] == doc)["chunk_ids"]:
                with st.expander(md(cid)):
                    st.code(fetch(f"/chunks/{cid.replace('#', '%23')}")["text"], language=None,
                            wrap_lines=True)

with tab_search:
    c1, c2, c3 = st.columns([3, 1, 2])
    query = c1.text_input("Query", placeholder="e.g. E-HYD-201 hold pressure drop")
    retriever = c2.selectbox("Retriever", ["hybrid", "bm25", "vector"])
    types = c3.multiselect("Types", ["manual", "bulletin", "incident"], default=["manual", "bulletin", "incident"])
    if query.strip():
        hits = fetch("/search", q=query, k=10, retriever=retriever, doc_type=types or None)
        for h in hits:
            with st.expander(f"#{h['rank']} · {code(h['chunk_id'])} · {md(h['label'])} · {h['doc_type']} · "
                             f"score {h['score']:.4f}"):
                st.code(h["text"], language=None, wrap_lines=True)

with tab_reports:
    status = st.radio("Status", ["all", "SUGGESTED", "ABSTAINED", "CONFIRMED", "REJECTED"], horizontal=True)
    reports = fetch("/reports", status=None if status == "all" else status, limit=500)
    st.write(f"**{len(reports)}** reports")
    if reports:
        st.dataframe(pd.DataFrame([{
            "report": r["incident_id"], "status": f"{STATUS_ICON.get(r['status'], '')} {r['status']}",
            "machine": r["machine_id"], "code": r["error_code"],
            "top suggestion": r["suggested_causes"][0]["cause_id"] if r["suggested_causes"] else "-",
            "confirmed": r.get("confirmed_cause_id") or r.get("confirmed_cause") or "-",
            "reviewed by": r.get("reviewed_by") or "-", "run": r.get("run_id"),
            "created (UTC)": r["timestamp"][:19].replace("T", " ")} for r in reports]),
            hide_index=True, width="stretch")
