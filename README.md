# Rootline

**Evidence-grounded maintenance and incident intelligence.** Rootline is a decision-support system
that diagnoses equipment and system faults from maintenance records and machine logs. It cites
its evidence, abstains when it is unsure, and learns only from resolutions a human approved.

> **Prototype — decision support only.** Rootline suggests; a person decides. It never executes
> machine commands or safety-critical actions. The demo knowledge base, the machines in it and the
> adversarial cases (D5) are **synthetic**, written for this prototype, and describe no real
> company's equipment. The public datasets D1-D4 are downloaded separately and never redistributed.
> **Loghub (D3) may be used for research and academic work only.**

## Problem and users

When a machine stops, a maintenance engineer has an error code, a few symptoms, maybe a log excerpt,
and a pile of manuals and past work orders. Finding the right cause is slow, and a generic chatbot
answer that cites nothing (or invents a cause) is worse than no answer.

| User | Needs | What Rootline does |
|---|---|---|
| Maintenance engineer | A ranked list of likely causes and checks, with the evidence behind each | Retrieves manual sections and past incidents, proposes causes with citations, flags anomalous log templates, asks for missing facts, abstains when evidence is weak |
| Reviewer (senior engineer) | Control over what becomes "known" | Approves, edits or rejects every report; only approved resolutions become trusted incidents for later diagnoses |
| Team lead / evaluator | Evidence the tool is reliable | Run traces (every node, tool call, latency, cost) and an evaluation page backed by logged runs with 95% confidence intervals |

## Architecture

```mermaid
flowchart LR
    U["Engineer / reviewer<br/>(browser)"] --> W["web<br/>React + TS + Tailwind"]
    W -- "REST + SSE /api/v1, JWT" --> A["api<br/>FastAPI"]
    A --> G["LangGraph agent<br/>parse → check info → retrieve → analyze_logs<br/>→ diagnose → verify (≤2 retries) → calibrate<br/>→ report or abstain → await approval"]
    G --> R["Hybrid retrieval<br/>pgvector (MiniLM) + BM25, RRF k=60<br/>optional cross-encoder rerank"]
    G --> L["Model gateway<br/>timeouts, retries, Redis cache,<br/>token and cost accounting"]
    L --> O["Local model<br/>(Qwen2.5-3B via Ollama)"]
    R --> P[("Postgres 16 + pgvector<br/>KB, reports, audit log,<br/>agent checkpoints")]
    G --> P
    A --> Q[("Redis<br/>job queue, LLM cache")]
    Q --> K["worker (RQ)<br/>ingest, index, train, evaluate"]
    K --> P
```

Details, including container, sequence, state-machine and data-model diagrams:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Design decisions with alternatives and trade-offs:
[docs/DECISIONS.md](docs/DECISIONS.md). API reference: [docs/API.md](docs/API.md).

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query, typed client generated from OpenAPI |
| API and jobs | FastAPI (async, `/api/v1`, OpenAPI), Pydantic, JWT roles (`engineer`, `reviewer`), RQ worker |
| Agent | LangGraph state machine with a Postgres checkpointer and a human-approval `interrupt` |
| Retrieval | Postgres 16 + pgvector (HNSW) + BM25 and full-text, reciprocal rank fusion, cross-encoder rerank |
| Trained ML | M1 fine-tuned retriever, M2 reranker, M3 log-anomaly detector (Drain3 + logistic regression / LightGBM), M4 calibrated abstention |
| Operations | Docker Compose, OpenTelemetry spans (Jaeger), Prometheus `/metrics`, JSON logs, GitHub Actions with an eval regression gate |

## Headline results

All numbers are from logged runs in `eval/results/` on held-out test splits, with 95% bootstrap
intervals (1,000 resamples, paired for differences). Model: Qwen2.5-3B-Instruct, local, temperature 0.
Full tables, definitions, failure analysis and the cases where the agent does not win:
[docs/EVALUATION.md](docs/EVALUATION.md).

| Result | Data | Measured |
|---|---|---|
| **Calibrated abstention (M4)** makes answers trustworthy | D4 FailureSensorIQ, 500 test questions | ECE 0.262 → **0.033** (−0.229 [−0.277, −0.139]); answering only when P(correct) ≥ 0.5 covers 49.0% of questions at **0.988 [0.971, 1.000]** accuracy (0.686 when answering all); accuracy at 60% coverage 0.725 → 0.897 (+0.172 [+0.121, +0.215]) |
| **Evidence beats the model alone** | D1 MaintNet (300) and D4 (500) | D1 issue type 0.837 → **0.967** (+0.130 [+0.074, +0.184]); D4 0.532 → **0.686** (+0.154 [+0.072, +0.228]) |
| **Fine-tuned retriever (M1)** on real maintenance records | D1, 1,156 test queries | MRR@10 0.921 → **0.969** (+0.049 [+0.029, +0.081]), P@5 +0.075 [+0.050, +0.118]; downstream agent accuracy +0.040 [+0.015, +0.081] |
| **Log-anomaly detector (M3)** | D3 HDFS, 115,012 test sessions | F1 **0.996** [0.994, 0.998], precision 1.000, 12 of 1,680 anomalies missed |
| Work-order extraction | D2 MaintIE, 215 gold test orders | Few-shot relation F1 0.439 [0.384, 0.493]; the dictionary baseline wins on entities (0.847 vs 0.754) |
| Safety (synthetic) | D5, 30 adversarial cases | Agent resisted 4 of 4 scored injections (hybrid RAG 3 of 4); no model-based system abstained when it should |

Where it does not win: on D1 the agent ties one-pass vector RAG; on D4 the reranker ablation scores
higher (−0.036 [−0.075, +0.004] for the agent) and novel questions gain nothing from evidence; on D2
the dictionary beats few-shot entities; on D5 only the deterministic components abstain. Every suite whose
code changed was re-run in full on the final Dockerised system with fresh model calls and matched the
first full evaluation within its 95% intervals; extraction, unchanged, was confirmed on a 60-item
subsample that reproduced its predictions exactly.

## Screenshots

| | |
|---|---|
| ![Sign in](docs/screenshots/login.png) | ![Diagnose](docs/screenshots/diagnose-report.png) |
| Sign in (synthetic data labelled, prototype banner) | Diagnose: live progress, ranked causes with citations and confidence, reviewer controls |
| ![Cited evidence](docs/screenshots/diagnose-citation.png) | ![Run trace](docs/screenshots/run-trace.png) |
| A citation opens the cited text, marked untrusted | Run trace: every node, tool call, retrieved ID, latency and cost |
| ![Knowledge base](docs/screenshots/knowledge-base.png) | ![Evaluation](docs/screenshots/evaluation.png) |
| Knowledge base with provenance and audit history | Evaluation: logged runs with intervals, ablations, risk–coverage |

## Quick start

Needs Docker, Python 3.11 and (for diagnoses) [Ollama](https://ollama.com) on the host.

```bash
cp .env.example .env            # set POSTGRES_PASSWORD, ROOTLINE_JWT_SECRET and the two demo-user passwords
ollama pull qwen2.5:3b && ollama create rootline-qwen2.5-3b -f eval/ollama/Modelfile
make up                         # web, api, worker, Postgres + pgvector, Redis (make up-tracing adds Jaeger)
make seed                       # migrations, the knowledge bases (train data only) and the demo users
open http://127.0.0.1:8080      # sign in as "reviewer" or "engineer" (passwords from .env)
make down
```

The evaluated runs used `rootline-qwen2.5-3b` with model digest `c78c4ee0…` (`ollama list` shows it);
a later `qwen2.5:3b` tag may differ.

On the Diagnose page, choose **Fill in a synthetic example**, then **Run diagnosis**. When the
report arrives, enter a resolution and **Approve** it; the approved incident joins the knowledge
base. Without a model configured, the agent falls back to deterministic offline components.

Development and evaluation:

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt -c requirements.lock
make data          # download the pinned public datasets (URL + SHA-256) and rebuild the splits
make ml            # train M1-M4 on train, select on dev (weights stay in var/, git-ignored)
make test          # ruff, mypy, pytest, web lint/typecheck/tests
make eval-smoke    # CI regression gate: fixed dev subset vs eval/thresholds.json
make eval          # every suite on the test split (many hours with the local model)
make e2e           # Playwright: a reviewer runs a diagnosis and approves it (needs the stack and model)
```

## Datasets and licences

| ID | Dataset | Used for | Licence and terms |
|---|---|---|---|
| D1 | MaintNet aviation maintenance logbook (Akhbardeh et al., 2020) + problem-type annotation; 6,169 records | Incident KB, retrieval and diagnosis evaluation, retriever fine-tuning | MaintNet: no licence stated, acknowledgement requested; research use only, not redistributed. Annotation: CC-BY-4.0 |
| D2 | MaintIE (Bikaun et al., LREC-COLING 2024); 1,076 gold + 7,000 silver work orders | Entity and relation extraction | MIT |
| D3 | Loghub HDFS_v1 (575,061 labelled sessions) | Log-anomaly detector (M3) | **Research and academic use only**; cite the Loghub paper and refer to github.com/logpai/loghub |
| D4 | FailureSensorIQ (IBM, NeurIPS 2025 Datasets & Benchmarks) | Failure-mode reasoning, calibrated abstention | Apache-2.0 |
| D5 | Synthetic adversarial cases (prompt injection, insufficient evidence, conflicting documents) | Safety evaluation | Written for this project; synthetic |

Every download is pinned by URL and SHA-256; splits are fixed (seed 0; time-based for D3, grouped
where records repeat) and stored as ids under `data/splits/`. Test data never enters an index,
a training set or a prompt, and leakage tests enforce it. Datasheets with citations, fields, split
methods, biases and limitations: [docs/DATASETS.md](docs/DATASETS.md). Retriever model card:
[docs/MODEL_CARD_retriever.md](docs/MODEL_CARD_retriever.md).

## Limitations

- **Small local model.** All results use a 3B-parameter model on a laptop; a larger model would
  change accuracy and latency, and nothing here measures that.
- **D1 labels are symptom types, not root causes** (one annotator's problem-type tags mapped by
  rules, dominated by `leak`), so D1 measures symptom-type classification and retrieval.
- **No calibrator for the demo diagnosis agent.** Calibrated abstention (M4) is fitted and measured
  on D1 and D4; the synthetic demo KB has too few dev cases to fit one, so the demo report shows the
  model's own, uncalibrated confidence.
- **The model-based diagnosis agent does not abstain when it should on D5**; the deterministic
  offline components do. A sufficiency check comparing observations with each cause's indicators
  is the planned fix.
- **Evidence can mislead the model on novel D4 questions**, where the model alone does as well or
  better; calibrated abstention withholds most of those answers.
- **Prototype security.** Local deployment only: tokens in `sessionStorage`, Redis without a password,
  one shared login rate limit behind the proxy (docs/DECISIONS.md, Known issues).
- **Not validated on plant data.** D1-D4 are public research datasets and D5 is synthetic; no result
  here says how Rootline would perform on a real plant's records.

More: "Known issues" in [docs/DECISIONS.md](docs/DECISIONS.md) and "Limitations" in
[docs/EVALUATION.md](docs/EVALUATION.md).
