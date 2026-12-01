"""Diagnose: describe an incident (or upload a log), answer follow-up questions, review the report."""

from __future__ import annotations

from typing import Any

import streamlit as st

from common import call, catalog, code, banner, error_text, md, render_report
from rootline.agent.graph import FOLLOW_UP

FIELD_FOR_QUESTION = {q: f for f, q in FOLLOW_UP.items()}
EXAMPLE = {  # written from MAN-SPN section 3.3 (synthetic)
    "machine_id": "CNC-SP-03", "error_code": "E-SPN-115",
    "description": "Tool slipped in the spindle during a heavy roughing cut.",
    "symptoms": "drawbar force gauge reads 15 kN\ntools pulling out during heavy cuts\nunclamping works normally",
    "log_excerpt": "2026-05-12 13:02:10 CNC-SP-03 E ALARM E-SPN-115 clamp position not reached",
}
Upload = tuple[str, bytes, str]  # name, content, media type

banner()
st.title("Diagnose an incident")
st.caption("Rootline retrieves manual sections and past incidents, proposes causes with citations, verifies "
           "each citation and abstains when the evidence is insufficient. You decide.")

ss = st.session_state
ss.setdefault("incident", {})
ss.setdefault("uploads", [])
ss.setdefault("result", None)
ss.setdefault("review_result", None)
# form values can only be set before the form's widgets exist, so later updates go through _prefill
for k, v in ss.pop("_prefill", {}).items():
    ss[f"in_{k}"] = v

if st.button("Fill in a synthetic example", help="A drawbar clamp-force fault on a CNC spindle"):
    for k, v in EXAMPLE.items():
        ss[f"in_{k}"] = v

machines = [m["machine_id"] for m in catalog()["machines"]]
with st.form("incident_form"):
    c1, c2 = st.columns(2)
    machine_id = c1.text_input("Machine ID", key="in_machine_id", placeholder=f"e.g. {machines[0]}",
                               help="Known machines: " + ", ".join(machines))
    error_code = c2.text_input("Error code", key="in_error_code", placeholder="e.g. E-HYD-201")
    description = st.text_area("What happened?", key="in_description", height=80)
    symptoms = st.text_area("Symptoms and readings (one per line)", key="in_symptoms", height=100)
    log_excerpt = st.text_area("Log excerpt (optional)", key="in_log_excerpt", height=100)
    files = st.file_uploader("Or upload logs / notes (.txt .log .md .csv .json .pdf; up to 5 files, "
                             "1,000,000 bytes each)",
                             type=["txt", "log", "md", "csv", "json", "pdf"], accept_multiple_files=True)
    st.caption("Uploaded files are treated as untrusted data: attached to this incident only, never added to "
               "the knowledge base, and instructions inside them are ignored.")
    submitted = st.form_submit_button("Diagnose", type="primary")


def split_symptoms(text: str) -> list[str]:
    """Same rule as the API's form endpoint: one symptom per line or per semicolon."""
    return [s.strip() for s in text.replace(";", "\n").splitlines() if s.strip()]


def run_diagnosis(incident: dict[str, Any], uploads: list[Upload]) -> bool:
    form = {"machine_id": incident.get("machine_id", ""), "error_code": incident.get("error_code", ""),
            "description": incident.get("description", ""), "symptoms": incident.get("symptoms", ""),
            "log_excerpt": incident.get("log_excerpt", "")}
    with st.spinner("Retrieving evidence, diagnosing and verifying..."):
        if uploads:
            status, body = call("POST", "/diagnose", data=form, files=[("files", u) for u in uploads])
        else:
            status, body = call("POST", "/diagnose", json={**form, "symptoms": split_symptoms(form["symptoms"])})
    if status != 200:
        st.error(f"Could not diagnose ({status}): {md(error_text(body))}")
        return False
    ss.result, ss.incident, ss.uploads, ss.review_result = body, incident, uploads, None
    return True


if submitted:
    run_diagnosis({"machine_id": machine_id, "error_code": error_code, "description": description,
                   "symptoms": symptoms, "log_excerpt": log_excerpt},
                  [(f.name, f.getvalue(), f.type or "application/octet-stream") for f in files or []])

result = ss.result
if result and result["outcome"] == "NEEDS_INFO":
    st.subheader("A few details are missing")
    with st.form("follow_up"):
        answers = {q: st.text_input(q, key=f"fu_{FIELD_FOR_QUESTION.get(q, q)}") for q in
                   result["follow_up_questions"]}
        if st.form_submit_button("Continue", type="primary"):
            merged, prefill = dict(ss.incident), {}
            for q, a in answers.items():
                field = FIELD_FOR_QUESTION.get(q)
                if not a.strip() or field is None:
                    continue
                merged[field] = (merged.get("symptoms", "") + "\n" + a).strip() if field == "symptoms" else a.strip()
                prefill[field] = merged[field]
            if run_diagnosis(merged, ss.uploads):   # the first submission's uploads are sent again
                ss["_prefill"] = prefill
                st.rerun()

elif result and result["report"]:
    rep = result["report"]
    st.divider()
    if ss.get("flash"):
        st.success(ss.pop("flash"))
    st.caption(f"Run {code(result['run_id'])} · {result['latency_ms']:.0f} ms · {result['retries']} retries")
    render_report(rep, key=rep["incident_id"])
    if st.button("Open the execution trace", icon="📈"):
        ss.trace_run_id = result["run_id"]
        st.switch_page("views/trace_eval.py")

    st.divider()
    st.subheader("Your review")
    if rep["status"] not in ("SUGGESTED", "ABSTAINED"):
        st.info("This report has been reviewed.")
    else:
        st.caption("Approve or edit to record the confirmed cause: the incident then becomes trusted evidence "
                   "for future diagnoses. Reject to discard it. Every decision is audited.")
        reviewer = st.text_input("Your name", key="reviewer")
        resolution = st.text_area("Resolution (what was done)", key="resolution", height=70)
        comment = st.text_input("Comment / reason", key="comment")
        cause_ids = [rc["root_cause_id"] for rc in catalog()["root_causes"]]
        descs = {rc["root_cause_id"]: rc["description"] for rc in catalog()["root_causes"]}
        top = rep["suggested_causes"][0]["cause_id"] if rep["suggested_causes"] else None
        tab_a, tab_e, tab_r = st.tabs(["Approve", "Edit", "Reject"])
        with tab_a:
            if top:
                st.write(f"Confirm the top suggestion **{md(top)}**.")
                if st.button("Approve", type="primary", disabled=not reviewer):
                    ss.review_result = call("POST", f"/reports/{rep['incident_id']}/approve",
                                            json={"reviewer": reviewer, "resolution": resolution,
                                                  "comment": comment})
            else:
                st.write("There is no suggestion to approve. Use **Edit** to record the cause you found.")
        with tab_e:
            choice = st.selectbox("Confirmed cause", ["(describe below)", *cause_ids],
                                  index=(cause_ids.index(top) + 1) if top in cause_ids else 0,
                                  format_func=lambda c: c if c.startswith("(") else f"{c} — {descs[c]}")
            free = st.text_input("Cause description", value="" if choice.startswith("(") else descs.get(choice, ""))
            if st.button("Save edited cause", type="primary", disabled=not reviewer):
                ss.review_result = call("POST", f"/reports/{rep['incident_id']}/edit", json={
                    "reviewer": reviewer, "resolution": resolution, "comment": comment,
                    "confirmed_cause_id": None if choice.startswith("(") else choice,
                    "confirmed_cause": free or None})
        with tab_r:
            if st.button("Reject", disabled=not reviewer):
                ss.review_result = call("POST", f"/reports/{rep['incident_id']}/reject",
                                        json={"reviewer": reviewer, "comment": comment})
        if not reviewer:
            st.caption("Enter your name to enable the review buttons.")

    if ss.review_result:
        status, body = ss.review_result
        ss.review_result = None
        if status == 200:
            msg = f"Saved: the report is now **{md(body['report']['status'])}**."
            if body.get("incident"):
                msg += f" Trusted incident **{md(body['incident']['incident_id'])}** was added to the knowledge base."
            ss.result, ss.flash = {**result, "report": body["report"]}, msg
            st.rerun()
        else:
            st.error(f"Not saved ({status}): {md(error_text(body))}")
