# API reference

Generated from the OpenAPI schema by `python scripts/export_api_docs.py`; do not edit by hand.
The running API serves the same schema at `/openapi.json` and interactive docs at `/docs`
(`make up`, then http://127.0.0.1:8000/docs).

- **Base path:** `/api/v1` (versioned); `/health` and `/metrics` (Prometheus text format, not in the
  schema) sit outside it.
- **Auth:** `POST /api/v1/auth/token` with a user name and password returns a JWT; send it as
  `Authorization: Bearer <token>`. Roles: `engineer` (diagnose, read) and `reviewer` (also approve,
  edit, reject). Missing or invalid tokens get 401, a wrong role 403.
- **Limits:** request rate limits per address and per user name (429 with `Retry-After`); uploads are
  checked for type and size (413/415/422).
- **Content:** every document, log and upload is untrusted data. The API returns suggestions for a
  person to check and never runs a machine command. The demo knowledge base is synthetic.

Schema version 0.4.0.

## Endpoints

| Method | Path | Summary |
|---|---|---|
| `GET` | `/health` | Health |
| `POST` | `/api/v1/auth/token` | Token |
| `GET` | `/api/v1/auth/me` | Me |
| `POST` | `/api/v1/diagnose` | Diagnose |
| `POST` | `/api/v1/diagnose/stream` | Diagnose Stream |
| `GET` | `/api/v1/reports` | List Reports |
| `GET` | `/api/v1/reports/{report_id}` | Get Report |
| `POST` | `/api/v1/reports/{report_id}/approve` | Approve |
| `POST` | `/api/v1/reports/{report_id}/edit` | Edit |
| `POST` | `/api/v1/reports/{report_id}/reject` | Reject |
| `GET` | `/api/v1/reports/{report_id}/feedback` | Feedback |
| `GET` | `/api/v1/incidents` | Incidents |
| `GET` | `/api/v1/documents` | Documents |
| `GET` | `/api/v1/search` | Search |
| `GET` | `/api/v1/chunks/{chunk_id}` | Chunk |
| `GET` | `/api/v1/evaluations` | Evaluations |
| `GET` | `/api/v1/evaluations/suites` | Evaluation Suites |
| `GET` | `/api/v1/eval/runs` | Eval Runs |
| `GET` | `/api/v1/eval/runs/{name}` | Eval Run |
| `GET` | `/api/v1/runs` | Runs |
| `GET` | `/api/v1/runs/{run_id}` | Run |
| `GET` | `/api/v1/audit` | Audit |
| `POST` | `/api/v1/jobs` | Create Job |
| `GET` | `/api/v1/jobs/{job_id}` | Get Job |

### `GET /health`

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: object |

### `POST /api/v1/auth/token`

**Request body:** `application/json`: [`TokenRequest`](#tokenrequest)

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`TokenResponse`](#tokenresponse) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/auth/me`

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`Me`](#me) |

### `POST /api/v1/diagnose`

JSON body (IncidentInput), or multipart form with the same fields plus `files` uploads.
Uploaded files are validated (type, size, content) and attached as untrusted text.

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`DiagnoseResult`](#diagnoseresult) |

### `POST /api/v1/diagnose/stream`

The same diagnosis as POST /diagnose, streamed node by node while the agent runs.

| Status | Meaning | Body |
|---|---|---|
| 200 | Server-sent events: `trace` (one per agent node, tool call and check, TraceEvent JSON with run_id), then `result` (DiagnoseResult JSON) or `error` ({status, detail}). | `text/event-stream`: any |

### `GET /api/v1/reports`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `status` | query | string or null | no |  |
| `limit` | query | integer | no |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`IncidentReport`](#incidentreport) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/reports/{report_id}`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `report_id` | path | string | yes |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`IncidentReport`](#incidentreport) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `POST /api/v1/reports/{report_id}/approve`

Confirm the agent's top suggested cause. Creates a trusted incident in the KB.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `report_id` | path | string | yes |  |

**Request body:** `application/json`: [`ApproveRequest`](#approverequest)

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`ReviewResult`](#reviewresult) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `POST /api/v1/reports/{report_id}/edit`

Confirm a cause chosen or corrected by the reviewer. Creates a trusted incident in the KB.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `report_id` | path | string | yes |  |

**Request body:** `application/json`: [`EditRequest`](#editrequest)

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`ReviewResult`](#reviewresult) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `POST /api/v1/reports/{report_id}/reject`

Reject the report. Nothing is added to the knowledge base.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `report_id` | path | string | yes |  |

**Request body:** `application/json`: [`RejectRequest`](#rejectrequest)

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`ReviewResult`](#reviewresult) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/reports/{report_id}/feedback`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `report_id` | path | string | yes |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`FeedbackOut`](#feedbackout) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/incidents`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `q` | query | string or null | no |  |
| `machine_id` | query | string or null | no |  |
| `error_code` | query | string or null | no |  |
| `root_cause_id` | query | string or null | no |  |
| `category` | query | string or null | no |  |
| `trusted` | query | boolean or null | no |  |
| `limit` | query | integer | no |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`IncidentOut`](#incidentout) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/documents`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `doc_type` | query | string or null | no |  |
| `limit` | query | integer | no |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`DocumentOut`](#documentout) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/search`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `q` | query | string | yes |  |
| `k` | query | integer | no |  |
| `doc_type` | query | array of string or null | no |  |
| `retriever` | query | `bm25` \| `vector` \| `hybrid` | no |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`SearchHit`](#searchhit) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/chunks/{chunk_id}`

The KB chunk behind a citation (text, source, section, page).

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `chunk_id` | path | string | yes |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`ChunkOut`](#chunkout) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/evaluations`

Logged evaluation runs from eval/results/ (the only source of reported numbers).

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of object |

### `GET /api/v1/evaluations/suites`

System-comparison runs written by `python -m eval.run` (eval/results/<timestamp>/).

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of object |

### `GET /api/v1/eval/runs`

Logged evaluation runs (eval/results/<suite>_<split>_<time>/), newest first.

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`EvalRunSummary`](#evalrunsummary) |

### `GET /api/v1/eval/runs/{name}`

One logged run: its metrics.json as written by the evaluation (the UI computes no numbers).

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `name` | path | string | yes |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`EvalRun`](#evalrun) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/runs`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `limit` | query | integer | no |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`RunSummary`](#runsummary) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/runs/{run_id}`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `run_id` | path | string | yes |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: [`RunDetail`](#rundetail) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/audit`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `entity_id` | query | string or null | no |  |
| `limit` | query | integer | no |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: array of [`AuditEntry`](#auditentry) |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `POST /api/v1/jobs`

Queue an ingestion, indexing, training or evaluation job for the worker (reviewers only).

**Request body:** `application/json`: [`JobRequest`](#jobrequest)

| Status | Meaning | Body |
|---|---|---|
| 202 | Successful Response | `application/json`: object |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

### `GET /api/v1/jobs/{job_id}`

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `job_id` | path | string | yes |  |

| Status | Meaning | Body |
|---|---|---|
| 200 | Successful Response | `application/json`: object |
| 422 | Validation Error | `application/json`: [`HTTPValidationError`](#httpvalidationerror) |

## Schemas

### ApproveRequest

| Field | Type | Required | Description |
|---|---|---|---|
| `resolution` | string | yes |  |
| `comment` | string | no |  |
| `downtime_min` | integer or null | no |  |

### AuditEntry

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | integer | yes |  |
| `ts` | string or null | no |  |
| `actor` | string | yes |  |
| `action` | string | yes |  |
| `entity_type` | string | yes |  |
| `entity_id` | string | yes |  |
| `provenance` | string or null | no |  |
| `details` | object or null | no |  |

### ChunkOut

| Field | Type | Required | Description |
|---|---|---|---|
| `chunk_id` | string | yes |  |
| `doc_type` | string | yes |  |
| `citation` | [`Citation`](#citation) | yes |  |
| `label` | string | yes |  |
| `text` | string | yes |  |
| `provenance` | string or null | no |  |
| `synthetic` | boolean | no |  |

### Citation

Where a piece of evidence comes from. Always resolvable back to a KB chunk.

| Field | Type | Required | Description |
|---|---|---|---|
| `chunk_id` | string | yes |  |
| `source` | string | yes |  |
| `section` | string or null | no |  |
| `page` | integer or null | no |  |
| `page_end` | integer or null | no |  |
| `title` | string or null | no |  |

### DiagnoseResult

| Field | Type | Required | Description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `outcome` | `NEEDS_INFO` \| `REPORT` | yes |  |
| `follow_up_questions` | array of string | no |  |
| `follow_up_fields` | array of `machine_id` \| `error_code` \| `symptoms` | no |  |
| `report` | [`IncidentReport`](#incidentreport) or null | no |  |
| `retries` | integer | yes |  |
| `latency_ms` | number | yes |  |
| `awaiting_approval` | boolean | no |  |
| `usage` | [`Usage`](#usage) | no |  |
| `synthetic_data` | boolean | no |  |

### DocumentOut

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | integer | yes |  |
| `name` | string | yes |  |
| `doc_id` | string or null | no |  |
| `doc_type` | string or null | no |  |
| `title` | string or null | no |  |
| `revision` | string or null | no |  |
| `published` | string or null | no |  |
| `media_type` | string or null | no |  |
| `size_bytes` | integer or null | no |  |
| `sha256` | string or null | no |  |
| `chunk_ids` | array of string | no |  |
| `in_knowledge_base` | boolean | no |  |
| `run_id` | string or null | no |  |
| `provenance` | string or null | no |  |
| `synthetic` | boolean | no |  |
| `created_at` | string or null | no |  |

### EditRequest

| Field | Type | Required | Description |
|---|---|---|---|
| `resolution` | string | yes |  |
| `comment` | string | no |  |
| `downtime_min` | integer or null | no |  |
| `confirmed_cause_id` | string or null | no |  |
| `confirmed_cause` | string or null | no |  |

### EvalRun

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | yes |  |
| `suite` | string | yes |  |
| `split` | `dev` \| `test` | yes |  |
| `created_at` | string or null | no |  |
| `dataset` | string or null | no |  |
| `git_commit` | string or null | no |  |
| `systems` | object or null | no |  |
| `metrics` | object | yes |  |

### EvalRunSummary

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | yes |  |
| `suite` | string | yes |  |
| `split` | `dev` \| `test` | yes |  |
| `created_at` | string or null | no |  |
| `dataset` | string or null | no |  |
| `git_commit` | string or null | no |  |

### EvidenceSufficiency

One of `SUFFICIENT` \| `PARTIAL` \| `INSUFFICIENT`.

### FeedbackOut

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | integer | yes |  |
| `report_id` | string | yes |  |
| `action` | string | yes |  |
| `reviewer` | string | yes |  |
| `comment` | string or null | no |  |
| `suggested_cause_id` | string or null | no |  |
| `confirmed_cause_id` | string or null | no |  |
| `agreed_with_agent` | boolean or null | no |  |

### HTTPValidationError

| Field | Type | Required | Description |
|---|---|---|---|
| `detail` | array of [`ValidationError`](#validationerror) | no |  |

### IncidentOut

| Field | Type | Required | Description |
|---|---|---|---|
| `incident_id` | string | yes |  |
| `machine_id` | string or null | no |  |
| `error_code` | string or null | no |  |
| `category` | string or null | no |  |
| `date` | string or null | no |  |
| `symptoms` | array of string | no |  |
| `log_excerpt` | string or null | no |  |
| `root_cause_id` | string or null | no |  |
| `root_cause` | string or null | no |  |
| `resolution` | string or null | no |  |
| `downtime_min` | number or null | no |  |
| `trusted` | boolean | yes |  |
| `provenance` | string or null | no |  |
| `source_report_id` | string or null | no |  |
| `synthetic` | boolean | no |  |
| `created_at` | string or null | no |  |

### IncidentReport

| Field | Type | Required | Description |
|---|---|---|---|
| `incident_id` | string | yes |  |
| `run_id` | string or null | no |  |
| `machine_id` | string | yes |  |
| `error_code` | string | yes |  |
| `description` | string | no |  |
| `symptoms` | array of string | no |  |
| `suggested_causes` | array of [`SuggestedCause`](#suggestedcause) | no |  |
| `troubleshooting_steps` | array of [`TroubleshootingStep`](#troubleshootingstep) | no |  |
| `evidence_sufficiency` | [`EvidenceSufficiency`](#evidencesufficiency) | yes |  |
| `status` | [`Status`](#status) | yes |  |
| `abstention_reason` | string or null | no |  |
| `warnings` | array of string | no |  |
| `log_analysis` | [`LogAnalysis`](#loganalysis) or null | no |  |
| `entities` | array of object of string | no |  |
| `calibration` | object or null | no |  |
| `confirmed_cause_id` | string or null | no |  |
| `confirmed_cause` | string or null | no |  |
| `human_resolution` | string or null | no |  |
| `reviewed_by` | string or null | no |  |
| `synthetic_data` | boolean | no |  |
| `timestamp` | string | no |  |

### JobRequest

| Field | Type | Required | Description |
|---|---|---|---|
| `kind` | `ingest` \| `index` \| `train` \| `evaluate` | yes |  |
| `params` | object | no |  |

### LogAnalysis

Output of the analyze_logs tool (M3). Decision support: a score, not a verdict.

| Field | Type | Required | Description |
|---|---|---|---|
| `tool` | `analyze_logs` | no |  |
| `model` | string | yes |  |
| `threshold` | number | yes |  |
| `score` | number | yes |  |
| `anomalous` | boolean | yes |  |
| `lines_analysed` | integer | yes |  |
| `unmatched_lines` | integer | yes |  |
| `sessions` | array of [`SessionAnalysis`](#sessionanalysis) | no |  |
| `anomalous_templates` | array of [`TemplateHit`](#templatehit) | no |  |
| `note` | string | no |  |

### Me

| Field | Type | Required | Description |
|---|---|---|---|
| `username` | string | yes |  |
| `role` | `engineer` \| `reviewer` | yes |  |

### RejectRequest

| Field | Type | Required | Description |
|---|---|---|---|
| `comment` | string | yes |  |

### ReviewResult

| Field | Type | Required | Description |
|---|---|---|---|
| `report` | [`IncidentReport`](#incidentreport) | yes |  |
| `incident` | [`IncidentOut`](#incidentout) or null | no |  |
| `added_to_knowledge_base` | array of string | no |  |

### RunDetail

| Field | Type | Required | Description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `outcome` | string | yes |  |
| `status` | string or null | no |  |
| `report_id` | string or null | no |  |
| `retries` | integer | no |  |
| `latency_ms` | number | no |  |
| `llm_calls` | integer or null | no |  |
| `prompt_tokens` | integer or null | no |  |
| `completion_tokens` | integer or null | no |  |
| `cost_usd` | number or null | no |  |
| `awaiting_approval` | boolean | no |  |
| `created_by` | string or null | no |  |
| `created_at` | string or null | no |  |
| `components` | object | no |  |
| `incident_input` | object | no |  |
| `follow_up_questions` | array of string | no |  |
| `trace` | array of [`TraceEventOut`](#traceeventout) | no |  |
| `uploads` | array of [`DocumentOut`](#documentout) | no |  |

### RunSummary

| Field | Type | Required | Description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `outcome` | string | yes |  |
| `status` | string or null | no |  |
| `report_id` | string or null | no |  |
| `retries` | integer | no |  |
| `latency_ms` | number | no |  |
| `llm_calls` | integer or null | no |  |
| `prompt_tokens` | integer or null | no |  |
| `completion_tokens` | integer or null | no |  |
| `cost_usd` | number or null | no |  |
| `awaiting_approval` | boolean | no |  |
| `created_by` | string or null | no |  |
| `created_at` | string or null | no |  |

### SearchHit

| Field | Type | Required | Description |
|---|---|---|---|
| `chunk_id` | string | yes |  |
| `rank` | integer | yes |  |
| `score` | number | yes |  |
| `retriever` | string | yes |  |
| `doc_type` | string | yes |  |
| `citation` | [`Citation`](#citation) | yes |  |
| `label` | string | yes |  |
| `text` | string | yes |  |

### SessionAnalysis

| Field | Type | Required | Description |
|---|---|---|---|
| `session_id` | string | yes |  |
| `lines` | integer | yes |  |
| `score` | number | yes |  |
| `anomalous` | boolean | yes |  |
| `unmatched_lines` | integer | yes |  |
| `top_templates` | array of [`TemplateHit`](#templatehit) | no |  |

### Status

One of `SUGGESTED` \| `CONFIRMED` \| `REJECTED` \| `ABSTAINED`.

### SuggestedCause

| Field | Type | Required | Description |
|---|---|---|---|
| `cause_id` | string or null | no |  |
| `description` | string | yes |  |
| `citations` | array of [`Citation`](#citation) | yes |  |
| `confidence` | number | yes |  |
| `supported` | boolean | no |  |
| `support_notes` | string | no |  |

### TemplateHit

| Field | Type | Required | Description |
|---|---|---|---|
| `template_id` | integer | yes |  |
| `template` | string | yes |  |
| `count` | integer | yes |  |
| `contribution` | number | yes |  |

### TokenRequest

| Field | Type | Required | Description |
|---|---|---|---|
| `username` | string | yes |  |
| `password` | string | yes |  |

### TokenResponse

| Field | Type | Required | Description |
|---|---|---|---|
| `access_token` | string | yes |  |
| `token_type` | `bearer` | no |  |
| `expires_in` | integer | yes |  |
| `username` | string | yes |  |
| `role` | `engineer` \| `reviewer` | yes |  |

### TraceEventOut

| Field | Type | Required | Description |
|---|---|---|---|
| `seq` | integer | yes |  |
| `ts` | string | yes |  |
| `kind` | string | yes |  |
| `name` | string | yes |  |
| `latency_ms` | number | no |  |
| `data` | object | no |  |

### TroubleshootingStep

| Field | Type | Required | Description |
|---|---|---|---|
| `step` | string | yes |  |
| `citations` | array of [`Citation`](#citation) | no |  |

### Usage

| Field | Type | Required | Description |
|---|---|---|---|
| `llm_calls` | integer | no |  |
| `cached_calls` | integer | no |  |
| `failed_calls` | integer | no |  |
| `prompt_tokens` | integer | no |  |
| `completion_tokens` | integer | no |  |
| `cost_usd` | number | no |  |

### ValidationError

| Field | Type | Required | Description |
|---|---|---|---|
| `loc` | array of string or integer | yes |  |
| `msg` | string | yes |  |
| `type` | string | yes |  |
| `input` | any | no |  |
| `ctx` | object | no |  |
