# Rootline

> **Synthetic data — prototype.** Every machine, manual, incident and evaluation case in this
> repository is synthetic and was written for this prototype. Nothing here comes from, or
> describes, any real company's equipment, data or systems.

Rootline is an evidence-grounded decision-support assistant for industrial fault diagnosis (work in
progress). The goal: given an incident (machine, error code, symptoms, log excerpt), retrieve
relevant manual sections and past incidents, propose root causes with citations, verify that each
claim is backed by the cited evidence, and abstain when the evidence is insufficient. A human
approves, edits or rejects every suggestion; Rootline never executes machine commands.

Status: the synthetic dataset is in place. Retrieval, the agent, the API and the UI are being built.

## Dataset

- `data/manuals/` – 7 troubleshooting manuals and 1 service bulletin (Markdown, numbered sections)
- `data/incidents.json` – 70 historical incidents across 11 machine categories and 40 error codes
- `data/catalog.json` – categories, machines, error codes, root-cause taxonomy
- `eval/cases_dev.json`, `eval/cases_test.json` – 10 + 30 new incidents that are **not** in the KB

Regenerate: `python scripts/build_dataset.py && python scripts/build_eval_cases.py`

## Setup

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # optional: LLM settings; leave empty to run offline
.venv/bin/pytest
```
