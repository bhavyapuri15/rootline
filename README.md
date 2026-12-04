# Rootline

> **Prototype — decision support only.** Every machine, manual, incident and evaluation case in
> `data/manuals/`, `data/incidents.json`, `data/catalog.json` and `eval/` is synthetic and was
> written for this prototype; nothing there comes from, or describes, any real company's equipment,
> data or systems. The public real-world datasets D1-D4 are downloaded separately (`make data`) and
> are not redistributed; `data/splits/` holds only their split ids and hashes.

Rootline is an evidence-grounded decision-support assistant for industrial fault diagnosis (work in
progress). The goal: given an incident (machine, error code, symptoms, log excerpt), retrieve
relevant manual sections and past incidents, propose root causes with citations, verify that each
claim is backed by the cited evidence, and abstain when the evidence is insufficient. A human
approves, edits or rejects every suggestion; Rootline never executes machine commands.

Status: synthetic dataset, retrieval (BM25, FAISS vector, hybrid RRF), the diagnosis agent, the
SQLite knowledge base with human review, the API, the evaluation runner and the Streamlit UI are in
place; trained components (M1-M4) and the Phase 3 evaluation on the real datasets D1-D4 and the
synthetic adversarial set D5 are reported in [docs/EVALUATION.md](docs/EVALUATION.md).

## Real-world datasets

| ID | Dataset | Used for | Licence |
|---|---|---|---|
| D1 | MaintNet aviation maintenance logbook + problem-type annotation (6,169 records) | incident KB, retrieval and diagnosis eval | MaintNet: no licence stated, attribution requested; annotation: CC-BY-4.0 |
| D2 | MaintIE work orders (1,076 gold, 7,000 silver) | structured-extraction eval | MIT |
| D3 | Loghub HDFS_v1 (575,061 labelled log sessions) | log-anomaly detector | research or academic use only |
| D4 | FailureSensorIQ (2,667 single-correct questions) | failure-mode reasoning, abstention | Apache-2.0 |

**Loghub (D3) is licensed for research or academic work only** (the repository licence; Rootline
follows it although the Zenodo record is tagged CC-BY-4.0). Rootline uses it for research;
any use or distribution must refer to https://github.com/logpai/loghub and cite the Loghub paper.
MaintNet (D1) publishes no licence and asks to be acknowledged, so it is used for research only and
not redistributed.

```bash
make data          # download every pinned file (URL + SHA-256) into var/datasets/raw/
make data-check    # verify pins, rebuild the splits, run the leakage checks
```

Train/dev/test splits (seed 0; time-based with a purge for D3, grouped for D1, D2 and D4) are
committed as ids and hashes under `data/splits/`; the 575k HDFS ids are rebuilt by `make data` and
pinned by hash. Datasheets with sources, citations, fields, split
method, biases and limitations: [docs/DATASETS.md](docs/DATASETS.md).

## Synthetic dataset (demo and adversarial set D5)

- `data/manuals/` – 7 troubleshooting manuals and 1 service bulletin (Markdown, numbered sections)
- `data/incidents.json` – 70 historical incidents across 11 machine categories and 40 error codes
- `data/catalog.json` – categories, machines, error codes, root-cause taxonomy
- `eval/cases_dev.json`, `eval/cases_test.json` – 10 + 30 new incidents that are **not** in the KB

Regenerate: `python scripts/build_dataset.py && python scripts/build_eval_cases.py`

## Setup

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # optional: LLM settings; leave empty to run offline
make data   # real-world datasets; the dataset tests need them
make test   # ruff, mypy, pytest
```

## Retrieval

```python
from rootline.retrieval import KnowledgeIndex, load_knowledge_base

index = KnowledgeIndex(load_knowledge_base())
for hit in index.hybrid.search("E-HYD-201 pressure dips at start of hold", k=5, doc_types=["manual", "bulletin"]):
    print(hit.rank, hit.chunk_id, hit.citation.label())
```

Supported inputs: `.md`, `.txt`, `.pdf`, `.csv`, `.json`. Check: `pytest tests/test_retrieval.py`.

## Trained components

Trained on train splits; every setting is chosen on dev, and test results come only from the
evaluation suite. Run logs go to `eval/results/ml/`; weights go to the git-ignored `var/models/`.

| | Component | Data | Command |
|---|---|---|---|
| M1 | `all-MiniLM-L6-v2` fine-tuned with MultipleNegativesRankingLoss ([model card](docs/MODEL_CARD_retriever.md)) | D1 | `make ml-retriever` |
| M2 | optional `ms-marco-MiniLM-L6-v2` cross-encoder rerank after hybrid retrieval (`retriever="hybrid_rerank"`) | D1 | `make ml-rerank` |
| M3 | log-anomaly detector: Drain3 templates, event counts, logistic regression and LightGBM; the agent tool `analyze_logs` | D3 | `make ml-logs` |
| M4 | calibrated abstention: verification pass rate, retrieval margin and self-consistency -> logistic calibration | D1, D4 | `make ml-calibrate` (needs the local model) |

Design choices and their trade-offs: D24-D29 in [docs/DECISIONS.md](docs/DECISIONS.md).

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

Check: `pytest tests/test_agent.py`. See `docs/DECISIONS.md` D8-D11.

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

Check: `pytest tests/test_api.py`. See `docs/DECISIONS.md` D12-D14.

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
separately started API. Check: `pytest tests/test_app.py`. See `docs/DECISIONS.md` D16.

## Evaluation

Every suite, system and ablation runs on the test split with one command; results and definitions
are in [docs/EVALUATION.md](docs/EVALUATION.md). It needs a local model through Ollama (any
chat-completions endpoint works), the raw datasets (`make data`) and the Phase 2 artefacts (`make ml`):

```bash
brew install ollama && ollama serve &                 # or install Ollama from ollama.com
ollama pull qwen2.5:3b && ollama create rootline-qwen2.5-3b -f eval/ollama/Modelfile
# .env: LLM_API_KEY=local-ollama  LLM_BASE_URL=http://127.0.0.1:11434/v1  LLM_MODEL=rootline-qwen2.5-3b
make eval                                             # every suite on the test split
make eval-dev                                         # development split: tuning happens here only
.venv/bin/python -m eval.run --suite diagnosis --split dev --limit 20   # one suite, smoke run
.venv/bin/python -m eval.report eval/results/<run>    # markdown tables of a run
.venv/bin/python -m eval.compare eval/results/<a> eval/results/<b>      # re-run check (safety runs)
```

Each suite writes `eval/results/<suite>_<split>_<UTC time>/` (`config.json`, `metrics.json`,
`outputs/`); the Trace & Evaluation page charts the safety runs. The earlier synthetic-only runs are
kept in `eval/results/archive/` and are superseded.

Headline test results (Qwen2.5-3B, 95% bootstrap intervals; runs listed in docs/EVALUATION.md):

| Effect | Result |
|---|---|
| Calibrated confidence (M4), D4 failure reasoning, 500 questions | ECE 0.259 -> 0.034 (-0.225 [-0.274, -0.137]); abstaining below 0.5 answers 49.2% with 0.988 accuracy (0.688 when answering all) |
| Retrieval over train records vs the model alone | D1 issue type 0.837 -> 0.967 (+0.130 [+0.074, +0.184]); D4 0.532 -> 0.688 (+0.156 [+0.072, +0.231]) |
| Fine-tuned retriever (M1), D1 | MRR@10 0.920 -> 0.965 (+0.045 [+0.024, +0.079]); agent accuracy +0.043 [+0.019, +0.085] |

Where the agent does not beat a baseline: on D1 it equals one-pass vector RAG; on D4 novel
questions the model alone scores higher (point estimate; the intervals overlap); on D2 the dictionary baseline beats few-shot entity
extraction; on D5 no LLM system abstains when it should. Details and eight analysed errors are in
docs/EVALUATION.md.
