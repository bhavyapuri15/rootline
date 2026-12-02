# Rootline

> **Synthetic data — prototype.** Every machine, manual, incident and evaluation case in this
> repository is synthetic and was written for this prototype. Nothing here comes from, or
> describes, any real company's equipment, data or systems.

Rootline is an evidence-grounded decision-support assistant for industrial fault diagnosis (work in
progress). The goal: given an incident (machine, error code, symptoms, log excerpt), retrieve
relevant manual sections and past incidents, propose root causes with citations, verify that each
claim is backed by the cited evidence, and abstain when the evidence is insufficient. A human
approves, edits or rejects every suggestion; Rootline never executes machine commands.

Status: synthetic dataset, retrieval (BM25, FAISS vector, hybrid RRF), the diagnosis agent, the
SQLite knowledge base with human review, the API, the evaluation runner and the Streamlit UI are in
place. The system comparison on the test split is reported in `EVALUATION.md`.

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

## Knowledge base and API

SQLite (`var/rootline.db`, created on first start) stores incidents, documents, reports, feedback,
an audit log and agent runs. Only a report a person approves or edits becomes a trusted incident
that later diagnoses can cite; every write records its provenance and an audit entry.

```bash
.venv/bin/uvicorn rootline.api.app:app --port 8000   # docs at http://localhost:8000/docs
curl -s -X POST localhost:8000/diagnose -H 'content-type: application/json' \
  -d '{"machine_id": "CNC-SP-01", "error_code": "E-SPN-115", "symptoms": ["drawbar force gauge reads 15 kN", "tools pulling out during heavy cuts", "unclamping works normally"]}'
curl -s -X POST localhost:8000/reports/<report id>/approve -H 'content-type: application/json' \
  -d '{"reviewer": "j.doe", "resolution": "Replaced the disc spring stack"}'
```

| Endpoint | Purpose |
|----------|---------|
| `POST /diagnose` | JSON incident, or multipart form with up to 5 files (`.txt .log .md .csv .json .pdf`, 1 MB each) |
| `POST /reports/{id}/approve` · `/edit` · `/reject` | human decision; approve/edit create a trusted incident |
| `GET /incidents` | filter by text, machine, code, cause, category, trust |
| `GET /runs/{id}` | agent run with its full execution trace |
| `GET /reports`, `/documents`, `/search`, `/chunks/{id}`, `/audit`, `/evaluations`, `/health` | browsing |

Check: `pytest tests/test_api.py`. See `DECISIONS.md` D12-D14.

## UI

```bash
.venv/bin/streamlit run app/main.py      # http://localhost:8501, bound to localhost only
```

Three pages, each with the "Synthetic data — prototype" banner:

- **Diagnose** – enter an incident (or fill in the synthetic example), optionally upload logs, answer
  follow-up questions, read the suggested causes with their cited KB text, then approve, edit or
  reject. Approved and edited reports become trusted incidents.
- **Knowledge Base** – filter incidents (text, machine, code, category, cause, trust), browse
  documents and their sections, search the index with any retriever, list reports by status.
- **Trace & Evaluation** – the execution trace of any run (node latency, retrievals, citation and
  support checks, retries) and charts of the logged evaluation runs in `eval/results/`, each with a
  table view.

The UI calls the API in-process by default; set `ROOTLINE_API_URL=http://localhost:8000` to use a
separately started API. Check: `pytest tests/test_app.py`. See `DECISIONS.md` D16.

## Evaluation

The comparison uses a local model through Ollama (any chat-completions endpoint works):

```bash
brew install ollama && ollama serve &                 # or install Ollama from ollama.com
ollama pull qwen2.5:3b && ollama create rootline-qwen2.5-3b -f eval/ollama/Modelfile
# .env: LLM_API_KEY=local-ollama  LLM_BASE_URL=http://127.0.0.1:11434/v1  LLM_MODEL=rootline-qwen2.5-3b
.venv/bin/python -m eval.run                          # all systems on the test split
.venv/bin/python -m eval.run --split dev              # development split: tuning happens here only
.venv/bin/python -m eval.compare eval/results/<a> eval/results/<b>   # re-run check
```

Each run writes `eval/results/<UTC time>/` (`config.json`, `outputs/<system>.jsonl`,
`metrics.json`); the Trace & Evaluation page charts it. `scripts/run_eval.py` still runs a single
agent configuration. See `EVALUATION.md` and `DECISIONS.md` D17.

Test-split result (run `eval/results/20261202T113307Z`, Qwen2.5-3B, re-run identical): retrieval
lifts accuracy from 20% (direct LLM) to 50–57%; the full agent (53%) does not beat single-pass
vector RAG (53%) on accuracy, but has fewer unsupported claims (2% vs 5–9%) and resisted all 4
injection cases. No LLM system abstained on any of the 7 cases that call for it.

