# Rootline

> **Synthetic data — prototype.** Every machine, manual, incident and evaluation case in this
> repository is synthetic and was written for this prototype. Nothing here comes from, or
> describes, any real company's equipment, data or systems.

Rootline is an evidence-grounded decision-support assistant for industrial fault diagnosis (work in
progress). The goal: given an incident (machine, error code, symptoms, log excerpt), retrieve
relevant manual sections and past incidents, propose root causes with citations, verify that each
claim is backed by the cited evidence, and abstain when the evidence is insufficient. A human
approves, edits or rejects every suggestion; Rootline never executes machine commands.

Status: synthetic dataset, retrieval (BM25, FAISS vector, hybrid RRF) and the diagnosis agent are in
place. The API and UI are being built.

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

## Retrieval

```python
from rootline.retrieval import KnowledgeIndex, load_knowledge_base

index = KnowledgeIndex(load_knowledge_base())
for hit in index.hybrid.search("E-HYD-201 pressure dips at start of hold", k=5, doc_types=["manual", "bulletin"]):
    print(hit.rank, hit.chunk_id, hit.citation.label())
```

Supported inputs: `.md`, `.txt`, `.pdf`, `.csv`, `.json`. Check: `pytest tests/test_retrieval.py`.

## Agent

A bounded LangGraph state machine: parse the incident, ask follow-up questions if the machine ID,
error code or symptoms are missing, retrieve manual sections and past incidents, generate a
diagnosis, verify every citation and claimed cause, retry with a rewritten query (at most twice),
and abstain if the evidence stays insufficient. The output is a `SUGGESTED` or `ABSTAINED` report;
only a human can confirm or reject it. Without an LLM configured, deterministic offline components
are used.

```python
from rootline.agent import build_agent
from rootline.llm import get_llm

agent = build_agent(index, llm=get_llm())   # get_llm() is None when no endpoint is configured
result = agent.run({"machine_id": "CNC-SP-01", "error_code": "E-SPN-115",
                    "symptoms": ["drawbar force gauge reads 15 kN", "tools pulling out during heavy cuts",
                                 "unclamping works normally"]})
print(result.outcome, result.report.status if result.report else result.follow_up_questions)
```

Check: `pytest tests/test_agent.py`. See `DECISIONS.md` D8-D11.
