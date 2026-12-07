# Architecture

Rootline is decision support: it suggests causes with cited evidence, abstains when the evidence is
weak, and learns only from incidents a reviewer approved. It never sends a command to a machine.
Design decisions and their alternatives are in `docs/DECISIONS.md` (ADRs); the API is in `docs/API.md`.

## 1. System context

```mermaid
flowchart LR
    eng["Maintenance engineer<br/>(role: engineer)"]
    rev["Reviewer<br/>(role: reviewer)"]
    rl["Rootline<br/>diagnosis, knowledge base,<br/>run traces, evaluation"]
    llm["Model server<br/>(OpenAI-compatible API;<br/>local Ollama by default)"]
    data["Public datasets D1-D4<br/>(downloaded, pinned by SHA-256)"]
    otel["Jaeger<br/>(optional tracing)"]
    plant["Machines"]

    eng -- "incident text, logs, uploads" --> rl
    rl -- "report: causes, citations, confidence, or abstention" --> eng
    rev -- "approve / edit / reject" --> rl
    rl -- "prompts with evidence as untrusted data" --> llm
    data -- "train splits only into indexes" --> rl
    rl -. "OTLP spans" .-> otel
    rl -. "no connection: decision support only" .- plant
```

## 2. Containers

All services run with one `make up` (Docker Compose, `compose.yaml`); ports bind to 127.0.0.1.

```mermaid
flowchart TB
    browser["Browser"]
    subgraph compose["Docker Compose"]
        web["web<br/>nginx + React/TypeScript build<br/>:8080"]
        api["api<br/>FastAPI /api/v1, JWT, SSE,<br/>/metrics · :8000"]
        worker["worker<br/>RQ: ingest, index, train, evaluate"]
        pg[("postgres<br/>Postgres 16 + pgvector (HNSW),<br/>full-text, BM25 tables,<br/>audit log, LangGraph checkpoints")]
        redis[("redis<br/>RQ queue, LLM response cache,<br/>rate-limit counters")]
        jaeger["jaeger<br/>(profile: tracing)"]
    end
    ollama["Ollama on the host<br/>rootline-qwen2.5-3b"]
    vol[["./var volume<br/>trained models, datasets, caches"]]
    res[["./eval/results volume<br/>logged evaluation runs"]]

    browser -- "HTTPS-less local HTTP" --> web
    web -- "/api proxy (buffering off for SSE)" --> api
    api --> pg
    api --> redis
    worker --> pg
    worker --> redis
    api -- "model gateway" --> ollama
    worker -- "model gateway" --> ollama
    api -.-> jaeger
    worker -.-> jaeger
    api --- vol
    worker --- vol
    api --- res
    worker --- res
```

| Service | Responsibility | Code |
|---|---|---|
| web | React + TypeScript + Vite + Tailwind + Recharts client: Diagnose, Knowledge base, Run trace, Evaluation | `web/` |
| api | Versioned REST API, JWT roles, uploads, live progress (server-sent events), Prometheus metrics | `rootline/api/`, `rootline/service.py` |
| worker | Background jobs: ingest a corpus, rebuild indexes, train components, run evaluation suites | `rootline/jobs.py`, `rootline/worker.py` |
| postgres | One store for metadata, vectors, full-text, the audit log and agent checkpoints | `rootline/db/`, `rootline/retrieval/pg.py`, `alembic/` |
| redis | Job queue, model response cache keyed by the request hash, rate-limit counters | `rootline/llm/gateway.py`, `rootline/ratelimit.py` |
| jaeger | OpenTelemetry traces (optional `tracing` profile) | `rootline/observability.py` |

Inside the api and worker:

| Component | What it does | Code |
|---|---|---|
| Retrieval | One `SearchIndex` interface. Hybrid = BM25 (SQL) or Postgres full-text + pgvector (base MiniLM for the synthetic KB; fine-tuned M1 for the D1 corpus), fused with reciprocal rank fusion (k = 60); optional cross-encoder rerank (M2) | `rootline/retrieval/` |
| Diagnosis agent | Bounded LangGraph state machine with a Postgres checkpointer and a human-approval interrupt (section 4) | `rootline/agent/graph.py` |
| Task agent | The same pattern for the real-data tasks D1 and D4: retrieve, answer with cited IDs, deterministic verify, widen and retry, sample, calibrate (M4) | `rootline/agent/task_agent.py` |
| Tools | `analyze_logs` (M3: Drain3 templates + logistic regression on HDFS sessions) | `rootline/agent/tools.py`, `rootline/ml/` |
| Model gateway | Provider-independent client: deadline, retries with exponential backoff, Redis cache, token and cost accounting per run | `rootline/llm/` |
| Safety | Untrusted content wrapped in nonce-tagged blocks, instruction-like lines removed, injection flags | `rootline/agent/safety.py` |
| Observability | JSON logs with run ids, a span per node and tool call, Prometheus counters and histograms | `rootline/observability.py` |

## 3. Diagnose-and-approve sequence

```mermaid
sequenceDiagram
    autonumber
    actor E as Engineer
    actor R as Reviewer
    participant W as web
    participant A as api
    participant G as Agent (LangGraph)
    participant P as Postgres
    participant M as Model (via gateway + Redis cache)

    E->>W: incident text, symptoms, log excerpt, files
    W->>A: POST /api/v1/diagnose/stream (Bearer JWT)
    A->>A: validate role, rate limit, upload type and size
    A->>G: run(incident, run_id)
    loop every node
        G->>P: hybrid retrieval (pgvector + BM25), checkpoint state
        G->>M: diagnose / support check (evidence as untrusted data)
        G-->>A: trace event
        A-->>W: SSE "trace" event (live progress)
    end
    G->>G: verify citations, retry at most 2 times, calibrate
    G->>P: report SUGGESTED or ABSTAINED, run trace, audit entry
    G-->>G: interrupt in await_approval (state checkpointed in Postgres)
    A-->>W: SSE "result" (report with citations and confidence)
    R->>W: Approve with a resolution
    W->>A: POST /api/v1/reports/{id}/approve (reviewer only)
    A->>P: status CONFIRMED, feedback row, trusted incident with provenance, audit entries
    A->>G: resume(run_id, decision) - works after an API restart
    G->>P: close the run
    A-->>W: report CONFIRMED, incident added to the knowledge base
```

An engineer's token gets 403 on approve, edit and reject. A rejected report never becomes evidence.
Suggested and confirmed causes are separate fields, so the agent's suggestion is kept next to the
reviewer's decision.

## 4. Agent state machine

The diagnosis agent (service and D5). Each node is an OpenTelemetry span and a trace entry.

```mermaid
stateDiagram-v2
    [*] --> parse_incident
    parse_incident --> check_missing_info
    check_missing_info --> [*]: fields missing (follow-up questions)
    check_missing_info --> retrieve
    retrieve --> analyze_logs: log excerpt present (once)
    retrieve --> generate_diagnosis
    analyze_logs --> generate_diagnosis
    generate_diagnosis --> verify
    verify --> calibrate: citations retrieved and supported
    verify --> rewrite_query: failed, retries < 2
    verify --> abstain: failed, retries exhausted
    rewrite_query --> retrieve
    calibrate --> finalize: confident
    calibrate --> abstain: below the calibrated threshold
    finalize --> await_approval
    abstain --> await_approval
    await_approval --> [*]: reviewer approves, edits or rejects (interrupt + resume)
```

- `verify` is deterministic first (every cited ID must have been retrieved; instruction-like text
  in a generated cause drops it), then asks the model whether each cited chunk supports the claim.
- `calibrate` records the confidence signals; for D1 and D4 the task agent turns verification pass
  rate, retrieval margin and agreement of 3 samples into P(correct) with a logistic calibrator fitted
  on dev (M4) and abstains below 0.5. No calibrator is fitted for the synthetic KB (K15).
- The graph is bounded: at most 2 retries, one log analysis, one interrupt.

The task agent (D1, D4) uses the same pattern without the approval step:
`retrieve -> answer -> verify -> (widen -> retrieve, at most 2) -> sample -> calibrate`.

## 5. Data model

```mermaid
erDiagram
    users ||..o{ feedback : "reviewer"
    reports ||--o{ feedback : "has"
    reports ||--o| incidents : "approved into"
    agent_runs ||..o| reports : "produces"
    agent_runs ||..o{ documents : "uploads attached"
    kb_corpora ||--o{ kb_chunks : "contains"
    kb_chunks ||--o{ kb_embeddings : "per embedder (pgvector, HNSW)"
    kb_chunks ||--o{ kb_terms : "BM25 term frequencies"
    kb_corpora ||--o{ kb_term_idf : "BM25 idf"

    users { string username PK  string role  string password_hash }
    agent_runs { string run_id PK  string outcome  string status  json trace  int llm_calls  float cost_usd  bool awaiting_approval }
    reports { string report_id PK  string run_id  string status  json report  string provenance }
    feedback { int id PK  string report_id FK  string action  string reviewer  string suggested_cause_id  string confirmed_cause_id }
    incidents { string incident_id PK  string root_cause_id  string resolution  bool trusted  string provenance  string source_report_id FK  bool synthetic }
    documents { int id PK  string doc_type  string sha256  bool in_knowledge_base  string run_id  string provenance }
    audit_log { int id PK  datetime ts  string actor  string action  string entity_type  string entity_id  string provenance }
    kb_corpora { string corpus PK  int n_docs  float avgdl  string provenance }
    kb_chunks { bigint id PK  string corpus FK  string chunk_id  string doc_type  text text  tsvector tsv }
    kb_embeddings { bigint chunk_pk FK  string embedder  vector embedding }
    kb_terms { bigint chunk_pk FK  string term  int tf }
    kb_term_idf { string corpus FK  string term  float idf }
```

- Dotted lines are logical links held in plain string columns (`feedback.reviewer`, `reports.run_id`,
  `documents.run_id`), not foreign keys; solid lines are foreign keys.
- `audit_log` records every write (seed, upload, review, refused review, job) with actor and
  provenance; it refers to entities by type and id rather than by foreign key.
- LangGraph's own checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`) hold the
  paused agent state; RQ jobs and cached model responses live in Redis.
- Corpora: `kb` (synthetic demo KB plus approved incidents), `maintnet-train`, `maintie-train`,
  `hdfs-templates`, `failuresensoriq-train`. Only train splits are indexed (C2); evaluation suites
  write their own corpora (`eval-*`) so approvals in the demo never reach an evaluated index.
- Uploads are stored in `documents` with their hash and run, attached to that incident as untrusted
  text, and never added to a knowledge base.
