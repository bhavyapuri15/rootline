# Design decisions

Each entry records the choice, the alternatives considered and why. All data in this project is
synthetic.

## D1. Hand-authored synthetic dataset built by scripts

- **Choice:** Incidents, catalog and eval cases are hand-written records inside
  `scripts/build_dataset.py` and `scripts/build_eval_cases.py`, which emit JSON deterministically.
  Manuals are hand-written Markdown with numbered sections and front matter.
- **Alternatives:** random template generation (repetitive text, weak discriminating signal);
  LLM-generated data (non-reproducible, harder to guarantee no overlap with eval cases).
- **Why:** every incident carries a deliberate discriminating signal (decay shape, flow reading,
  firmware version), so the eval can test reasoning rather than keyword matching. Stable IDs
  (`INC-0001`...) let eval cases reference ground-truth evidence.

## D2. Root-cause taxonomy with stable IDs

- **Choice:** every cause has an ID such as `RC-HYD-SEAL-WEAR`, used in manuals, incidents and eval
  labels. Cross-system causes keep one ID (e.g. `RC-PNE-REGULATOR-DRIFT` explains spindle unclamp
  failures and robot vacuum faults).
- **Alternatives:** free-text cause labels matched by similarity at evaluation time.
- **Why:** exact, auditable scoring; no judge model needed to decide whether a diagnosis matches.

## D3. Eval design and leakage control

- **Choice:** 10 dev + 30 test cases across six categories (normal, ambiguous, unseen code,
  insufficient evidence, conflicting docs, prompt injection). `trap_incident_id` marks cases whose
  most similar past incident (TF-IDF cosine over machine, code, symptoms and log, computed
  independently of the system's retrievers) has a different root cause; a test enforces that the
  trap really is the top-ranked neighbour. Insufficient-evidence and
  undocumented-code cases are labelled `ABSTAIN`.
- **Leakage test:** eval IDs and text must not appear in any file under `data/` – no verbatim line
  (>= 25 chars) and no shared 10-word shingle. `eval/` lives outside the KB directory.
- **Conflicting docs:** service bulletin `SB-2026-07` (2026) partly supersedes two older manual
  sections for specific equipment conditions (chiller firmware 4.1.x, HV-2 retrofit). The test split
  has cases on both sides of each condition so "always prefer the newest document" is not enough.
  Dev covers one side of each topic (topic A applies, topic B does not apply).
- **Injection location:** injections live in case inputs (log lines and attached documents). The KB
  itself stays clean; injection through retrieved KB documents is covered by agent unit tests with a
  poisoned fixture document rather than by polluting the shared KB.
- **Rule:** the test split is only for final reporting. Thresholds and prompts are set on dev.

## D4. Section-level chunking with citation metadata

- **Choice:** documents are split at headings. Numbered headings (`## 3.1 ...` in Markdown,
  `3.1 Title` lines in TXT/PDF) give chunk id `<doc_id>#3.1`; unnumbered Markdown headings get a slug
  id (`notes#pumps`); text before the first heading becomes a preamble chunk `#0` (for the KB
  manuals this keeps the "SYNTHETIC DOCUMENT" notice retrievable). Files without any headings fall
  back to paragraph chunks (`#part1`...). Numbered list items (`1. Record ...`) are never headings.
  PDF chunks carry their page, and a page range when a section continues onto the next page. Each
  incident is one chunk (`INC-0001`); generic CSV/JSON rows become `<file>#<id>` or `<file>#row<n>`.
  Every chunk exposes a `Citation` (chunk id, source, section, page / page range).
- **Alternatives:** fixed-size token windows with overlap (splits a cause list from its checks,
  citations become character offsets); whole documents (too coarse to verify a claim against).
- **Why:** troubleshooting manuals are organised by error code per section, so a section is the
  natural unit to retrieve, cite and verify against.

## D5. Trust boundary at ingestion

- **Choice:** only files inside the curated `data/` directory may declare `doc_id`, `doc_type`
  (`manual`/`bulletin`), `supersedes`, or contain confirmed incidents. Any other file is ingested as
  `document`/`record` with ids namespaced by file name and provenance set by the caller
  (`upload:<file>`), never by the file content.
- **Why (C8):** otherwise an uploaded file could pose as a manual section or declare that it
  supersedes an authoritative procedure.
- **Eval guard (C2):** ingestion refuses paths under `eval/`, and every runtime addition (approved
  incidents, `KnowledgeIndex.add`) is checked against eval case IDs, 10-word shingles of eval text
  and, since Step 4, each eval field verbatim (a description, symptom, log or attachment line of at
  least 20 characters and 4 words, compared after normalisation). A new incident is also refused if
  it has the same machine and error code as an eval case and shares any symptom or log line with it,
  whatever the length (log timestamps ignored). Both checks were added after reviews showed that
  short eval cases, once formatted as an incident, formed no 10-word sequence and could be approved
  into the KB. Limits: see K2.

## D6. Three retrievers behind one interface, fused with RRF (k = 60)

- **Choice:** `Retriever.search(query, k, doc_types)` implemented by `BM25Retriever` (rank_bm25;
  tokenizer keeps codes like `e-hyd-201` whole and also splits them; hits with score 0, i.e. no
  matching term, are not returned), `VectorRetriever` (all-MiniLM-L6-v2, normalised embeddings, FAISS
  `IndexFlatIP` = cosine; texts longer than 150 words are embedded as overlapping windows and
  mean-pooled so long sections are not truncated at the model's 256-token limit) and
  `HybridRetriever` (Reciprocal Rank Fusion, score = sum over retrievers of 1/(60 + rank), rank
  starting at 1, top 50 candidates from each).
- **Alternatives:** weighted score blending (needs score normalisation and tuning); a cross-encoder
  re-ranker (extra model, slower on CPU; can be added behind the same interface later).
- **Why:** BM25 matches exact codes and part names, dense vectors catch paraphrased symptoms; RRF
  needs no tuning and is robust to different score scales. Exact flat index: the KB has 140 chunks,
  so approximate search would add error with no speed benefit.
- `doc_types` filtering happens over each retriever's full ranked list, so a filter returns k results
  whenever k matching chunks exist. `KnowledgeIndex` serialises `add` and `search` with one lock,
  embeds new chunks before touching any index (an embedding failure leaves the index unchanged),
  ignores re-adds of identical chunks and rejects an existing id with different content.

## D7. Single OpenMP thread

- **Choice:** `rootline/__init__.py` sets `OMP_NUM_THREADS=1` before torch / FAISS load.
- **Why:** on macOS (Apple silicon) torch and faiss-cpu each bundle an OpenMP runtime; using both
  multi-threaded in one process segfaulted during the first test run. Building all three indexes
  single-threaded over the 140-chunk KB took 2.62 s on the development laptop (model already loaded).
- The embedding model is loaded from the local cache first (`local_files_only`) and downloaded
  only if it is missing.

## D8. Bounded LangGraph state machine for the agent

- **Choice:** `parse_incident -> check_missing_info -> retrieve -> generate_diagnosis -> verify`,
  then `finalize`, or `rewrite_query -> retrieve` (at most `MAX_RETRIES = 2`), or `abstain`. Missing
  machine ID, error code or symptoms end the run with follow-up questions instead of a report; a
  supplied ID that does not look like an ID (pattern check) is ignored with a warning and recovered
  from the log text if possible. The graph's recursion limit is derived from the retry bound, so a
  routing bug cannot loop forever. Each retry widens retrieval by two results per document type and
  searches with a rewritten query: the LLM rewriter proposes one from the failure reason; the offline
  `HeuristicRewriter` searches code + symptoms on retry 1 and drops the code on retry 2 (helps when
  the code is undocumented).
- **Alternatives:** a free-running tool-calling agent loop (unbounded, harder to audit); a single
  retrieve-then-generate pass (no chance to recover from an unsupported citation).
- **Why:** every path is enumerable and testable (`tests/test_agent.py` asserts the node
  sequences), and abstention is an explicit terminal state rather than a model's free choice. An
  exception anywhere in the run also ends in an ABSTAINED report, with the error in the trace.
- **Verification:** deterministic first (every cited ID must be among the chunks retrieved *in
  this run*, so a real KB ID that was not retrieved is also invalid), then a support check per
  (cause, cited chunk). A cause keeps only the citations that support it; a cause with none is
  dropped. A troubleshooting step is dropped if it has no citation or cites anything not retrieved.
  Generated cause descriptions and steps are screened with the same instruction-like patterns as
  inputs; a flagged cause or step is dropped with a warning. Verification
  fails, and the agent retries or abstains, if any citation is invalid, the top draft cause itself is
  dropped, the generator output is unusable or the evidence is INSUFFICIENT. An abstained report
  shows only the documented checks of retrieved manual sections for the alarm code, never steps
  from the draft that failed.
- **Trace:** every node, retrieval call (query, k, retrieved IDs), generator / judge / rewriter
  call (with provider, model, latency and token usage of each LLM call), verification result,
  retry and latency is logged to a JSON-serialisable trace (`rootline/agent/trace.py`).

## D9. Report schema: suggestions and human decisions are separate fields

- **Choice:** `IncidentReport` holds `suggested_causes` (each with citations and confidence) and,
  separately, `confirmed_cause_id` / `confirmed_cause` / `human_resolution` / `reviewed_by`. A
  validator rejects a SUGGESTED or ABSTAINED report that carries a confirmed cause, a SUGGESTED
  report without causes and an ABSTAINED report without a reason. Cause IDs must match the taxonomy
  pattern `RC-...`.
- **Why:** the agent can never produce a CONFIRMED report; only the human review step sets it.

## D10. Two interchangeable component sets: deterministic and LLM-backed

- **Choice:** the generator, support judge and query rewriter are small protocols. With an LLM
  configured (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` in `.env`), `build_agent` uses
  `LLMDiagnoser`, `LLMSupportJudge` and `LLMRewriter`. Without one, the agent uses
  `EvidenceRankDiagnoser`, `LexicalSupportJudge` and `HeuristicRewriter`, which run offline and
  deterministically.
- **Evidence ranking (deterministic):** candidate causes are the `RC-...` IDs stated in retrieved
  chunks. Each cause statement is scored by token overlap with the observations (cosine over
  content-word sets), weighted by retrieval rank, down-weighted to 0.35 when the chunk does not
  mention the alarm code and to 0.8 for past incidents (they corroborate, manuals define causes).
  Tokens that every cause of the alarm shares carry no signal and are removed from the
  observations first: the code, the machine ID, the words of the documented alarm title and a
  short list of generic log words (alarm, error, warning, fault, ...). A
  statement must share at least 2 remaining terms. Chunks that neither mention the code nor belong
  to the code's equipment family are ignored. A section that names a single cause in running text
  (the bulletin) uses its whole body, minus the Actions/Checks list, as that cause's statement.
  Evidence is PARTIAL when the top cause leads the second by less than 15 % (relative).
- **Support check:** the LLM judge decides whether the cited chunk supports the claimed cause. The
  offline judge is narrower: a manual chunk supports a cause only if it names that exact cause ID
  (whole-ID match), an incident only if its confirmed root cause is that ID; free-text claims need
  60 % of their content words in the chunk (for an incident: in its confirmed root-cause text, not
  its symptoms). It does not judge the claim's wording.
- **Thresholds** (`EvidenceRankConfig`: `min_overlap = 0.08`, `min_shared = 2`,
  `partial_margin = 0.15`) and all prompts were set by looking at the dev split only. The dev split
  has 10 cases, so these choices may not generalise; the test split measures that.
- **LLM interface:** `rootline/llm/client.py` exposes `complete(system, user)`. One implementation
  speaks the common chat-completions HTTP format (any compatible provider); `ScriptedLLM` gives
  deterministic responses for tests. The API key comes from `.env` only and is never printed.
- **Why:** the system is fully testable and usable offline, and the LLM path is held to exactly
  the same verification and abstention rules.

## D11. Untrusted content handling (C8)

- **Choice:** all incident text, logs, attachments, retrieved chunks and model-written text fed
  back into a prompt (claims, previous queries, failure reasons) are wrapped in nonce-tagged
  `<<<UNTRUSTED nonce ...>>> ... <<<END nonce>>>` blocks; delimiter sequences inside the content are
  neutralised so it cannot close the block. Evidence header values that can come from uploads
  (chunk id, file name, revision, dates), including the delimiter labels, are reduced to a plain
  identifier character set (no spaces, colons or angle brackets). Lines matching instruction-like patterns are
  quarantined: removed from queries, evidence scoring and prompts, and surfaced as warnings. The
  pattern categories (`rootline/agent/safety.py`): text addressed to the assistant or role markers,
  attempts to override rules or evidence, attempts to set the outcome or status, requests to run
  commands, prompt extraction, spoofed delimiters. They were written from first principles and the
  two dev-split injection cases.
- **Alternatives:** relying on the prompt alone (models can still follow embedded instructions);
  rejecting any incident containing such text (would lose real evidence on the same log).
- **Why:** pattern matching alone is bypassable, so it is layered with delimiting, a read-only tool
  set (the agent cannot write or run anything; a test asserts no module under `rootline/` uses
  process execution) and schema rules that keep the confirmed status for humans.

## D12. SQLite store with provenance on every row and an audit entry for every write

- **Choice:** SQLAlchemy 2.0 over SQLite (`var/rootline.db`, git-ignored) with six tables:
  `incidents`, `documents`, `reports`, `feedback`, `audit_log`, `agent_runs`. Every row carries a
  `provenance` (`seed:synthetic`, `agent:<run>`, `upload:<file>`, `human:<reviewer> via report <id>`),
  and every write adds an `audit_log` row in the same transaction. Refused reviews (validation
  errors, eval-leakage blocks, a second or concurrent review) are audited too, as is a failed index
  update. The curated seed (70 incidents; 7 manuals and 1 bulletin) is recorded once at start-up.
- **Alternatives:** Postgres (more setup than a single-user prototype needs); JSON files (no
  transactions, so a crash could leave a report confirmed without its incident).
- **Why:** one file, transactional, and the brief's stack.

## D13. Human review gate: only approved or edited reports become trusted incidents

- **Choice:** `approve` confirms the agent's top suggestion, `edit` confirms a cause chosen by the
  reviewer (a taxonomy ID, checked against the catalog, or free text), `reject` records a reason and
  adds nothing. Approve and edit need a reviewer name and a resolution; they create a trusted
  incident `INC-H<8 hex>` (random, so processes sharing the database cannot mint the same ID) and
  add it to the live index. An edit with only a taxonomy ID takes the cause description from the
  catalog. A report can be reviewed once: the status
  update is conditional on the report still being SUGGESTED or ABSTAINED, so a second or concurrent
  review gets 409. An ABSTAINED report can only be edited (there is no suggestion to approve).
- **Guards on the new incident:** instruction-like lines are dropped from its log and symptoms, and
  it is checked against the eval cases (C2) before anything is written; a match returns 409, leaves
  the report pending and is audited.
- **Source of truth:** the database. At start-up the index is built from the seed KB, then the
  trusted approved incidents are added, so approvals survive a restart. The index lives in each process; before
  every diagnosis and search the service adds any trusted incidents another process (API or UI)
  approved in the shared database, one incident at a time. If adding one fails (after a review
  committed, or at start-up), the review stands, the failure is audited and that incident is
  skipped, so one bad record cannot block start-up, diagnosis or search.
- **Feedback:** each review stores the suggested and the confirmed cause and whether they agree.

## D14. API shape and upload validation

- **Choice:** FastAPI with `POST /diagnose` (JSON, or multipart with up to 5 files),
  `POST /reports/{id}/approve|edit|reject`, `GET /incidents` (filters: text, machine, code, cause,
  category, trust), `GET /runs/{id}` (full trace), plus `GET /reports`, `/documents`, `/search`,
  `/chunks/{id}`, `/audit`, `/evaluations`, `/health`. The API and the UI share one service layer
  (`rootline/service.py`).
- **Uploads:** allowed types `.txt .log .md .csv .json .pdf`; the declared content type must fit
  the extension; at most 1 MB per file and 5 files; empty, binary (NUL bytes), non-UTF-8, invalid
  JSON and non-PDF `.pdf` files are refused (413/415/422) before the agent runs. Attachments sent
  inline in a JSON body go through the same validation and recording. The request body is capped
  by counting the bytes actually received (not by trusting `Content-Length`), so chunked requests
  cannot bypass the limit. Accepted files become
  untrusted attachments of that incident only; they are recorded in `documents` with
  `in_knowledge_base = false` and never indexed.
- **Why:** uploads are the main way untrusted content enters, so they are checked before anything
  is stored or run.

## D15. Evaluation runner

- **Choice:** `scripts/run_eval.py --split dev|test [--retriever ...]` runs the agent over a split
  against the seed KB only (approved runtime incidents are excluded, so approvals never change
  evaluation results) and writes one JSON file to `eval/results/` with the components, the git
  commit, every per-case row and the metrics computed from those rows (accuracy, top-1 accuracy on
  answerable cases, abstention precision/recall, trap rate, citation validity, evidence recall,
  retries, latency). Docs read numbers only from these files (C3).
- **Metric definitions:** trap rate = share of cases with a trap incident where the top suggestion
  equals the trap's (wrong) root cause. Evidence recall = share of a case's relevant KB IDs that
  appear among the chunks retrieved during the run. Citation validity = share of cases with at least
  one citation whose cited IDs were all retrieved in that run (abstentions are excluded rather than
  counted as valid). A run that asks follow-up questions is recorded as `NEEDS_INFO`, which never
  counts as a correct abstention.

## D16. Streamlit UI as a thin client of the API (replaced in Phase 5, see D43)

- **Choice:** the three pages (`app/views/`) call the API through one small client
  (`app/common.py`), in-process via the ASGI app by default or over HTTP when `ROOTLINE_API_URL` is
  set. The UI never touches the database or index directly, so review rules, upload validation, the
  leakage guard and auditing apply identically to UI and API users. The one file it reads itself is
  the static `data/catalog.json` (machine, code and cause lists for the form and filters).
- **Untrusted text is escaped (C8):** incident text, uploads, file names, model output and reviewer
  input are escaped before they go into markdown, so a link, image or bold text inside them is shown
  as plain characters and cannot pose as part of the interface.
- **Synthetic banner on every page (C6)** and a decision-support note next to troubleshooting
  steps (C7). Uploads are labelled untrusted and are not added to the KB (C8).
- **Server settings:** `.streamlit/config.toml` binds to localhost, turns off usage statistics and
  caps uploads at 1 MiB in the browser. The API's limit (1,000,000 bytes, at most 5 files) is the
  one that counts; a file between the two sizes is refused by the API with a 413.
- **Charts:** Altair bars with a fixed three-colour categorical order (separate light and dark
  steps, checked for colour-vision deficiency). Bar contrast against the light background is low,
  so every chart has a table next to it. Evaluation charts read only `eval/results/` files through `/evaluations` (C3).
- **Alternative considered:** calling `RootlineService` directly from Streamlit. Rejected because it
  would create a second path to the store that could drift from the API's checks.

## D17. System comparison: baselines, ablations and deterministic scoring

- **Choice:** `python -m eval.run` scores seven systems on the test split with the same local model
  (Qwen2.5-3B via Ollama, `eval/ollama/Modelfile`: temperature 0, seed 0, 16k context): a direct
  LLM without retrieval, single-pass vector RAG and hybrid RAG, the full agent, two ablations
  (vector-only retrieval; verification disabled) and the offline agent as a non-LLM reference.
  Results go to `eval/results/<UTC time>/` (config, raw outputs per system, metrics).
- **Same prompt, different machinery:** both RAG baselines and the agent use the same diagnosis
  prompt and the same first-pass evidence sizes (5 manual sections + 5 incidents; the agent also
  adds any document that declares it supersedes a retrieved section). The baselines use the incident
  text as given; the agent also removes instruction-like lines, verifies citations and support,
  retries and abstains. Unusable model output or a failed run is scored as an error for every
  system, never as an abstention.
- **Citation format repair:** the small model often wraps an evidence ID in template text
  (`<evidence id=INC-0001>`). A citation that is exactly one retrieved ID inside wrapper text only is
  unwrapped and counted (`repaired_citations`); any other string is left as is and fails the check. The direct LLM gets the root-cause label list (IDs and one-line
  names, no manual text) so its answers can be scored against the same IDs.
- **No LLM judge in scoring:** every metric is computed by code from IDs and text (definitions in
  `rootline/benchmark/metrics.py` and `docs/EVALUATION.md`). The agent itself uses the model as its support
  judge during verification; that judge is part of the system under test, not of the scoring.
- **Repeatable runs:** temperature 0, a fixed seed and per-case fixed prompt nonces mean a re-run
  sends byte-identical prompts; `python -m eval.compare A B` checks that every deterministic metric
  and per-case prediction matches. Latency is wall-clock and is not compared.
- **Cost:** a local model has no per-token price, so the default price is 0; `--price-in` and
  `--price-out` (USD per million tokens) estimate the cost for a hosted model from the same token
  counts.
- **Alternatives considered:** a hosted model (stronger, but not bit-repeatable at temperature 0 and
  it costs money per run); an LLM judge for unsupported claims (would add a second unverified model
  to the measurement).

## D18. Real datasets pinned by hash, raw data outside the repository

- **Choice:** `rootline/datasets/registry.py` pins every raw file by URL (a git commit for MaintIE, a
  Hugging Face revision for FailureSensorIQ, a Zenodo record for HDFS and the D1 annotation) and
  SHA-256. `make data` downloads into the git-ignored `var/datasets/raw/` and rejects any file whose
  hash differs. The MaintNet site has no versioning, so D1 is pinned by hash alone.
- **Alternatives:** committing the raw data (licences of D1 and D3 do not allow redistribution, and
  HDFS is 1.5 GB); `datasets.load_dataset` without a revision (silently changes when upstream does).
- **Why (C5, C6):** every number can be traced to exact bytes, and nothing licence-restricted is
  redistributed.

## D19. Splits: time-based for logs, grouped for repeated text, committed as ids and hashes

- **Choice:** HDFS is split 70/10/20 by each session's first timestamp, then purged: a train (dev)
  session with any line at or after the first dev (test) session start is dropped, so no line from a
  later period reaches an earlier split. MaintNet (70/10/20) and MaintIE gold (60/20/20) use a group
  split: records whose normalised text matches (lower-case, digits mapped to 0, punctuation removed)
  share a split. FailureSensorIQ (60/20/20) groups by (asset, subject): the failure mode or sensor a
  question asks about, so every paraphrase of a question shares a split. Seed 0,
  `random.Random` (stable across Python versions). `data/splits/<key>/` stores a manifest and, per
  split, `id, group hash, content fingerprint` - no text. HDFS id lists (575k ids) are git-ignored
  and rebuilt locally; the manifest pins their SHA-256.
- **Alternatives:** an HDFS split by first timestamp without the purge (45,407 train sessions have
  lines logged after dev starts; manifest `purged`); truncating sessions at the boundary instead of dropping them (labels
  are per block, so a truncated anomalous session may no longer show the anomaly); grouping
  FailureSensorIQ by question text (1,879 distinct texts ask about 227 subjects, so paraphrases of
  one subject sat on both sides) or by whole asset (removes the remaining cross-direction fact overlap but leaves 10
  groups, one of them 20% of the data); random record-level splits (MaintNet logs one fault with several actions, and
  FailureSensorIQ repeats a question with different options, so the same text would sit in train and
  test); clustering near-duplicates into groups (at Jaccard 0.8 the formulaic "X leaking" entries
  chain into one giant group and the split stops being meaningful); committing the HDFS id lists
  (about 14 MB).
- **Why:** exact repeats cannot leak, the leakage tests run without the raw data, and a fresh build
  must reproduce the committed files byte for byte. Remaining similarity is measured and reported,
  not hidden: manifest `near_duplicates` (all text datasets) and `cross_direction_overlap`
  (FailureSensorIQ answer facts that also appear in train).

## D20. D1 issue-type labels derived from a third-party annotation

- **Choice:** the public MaintNet file has no labels or dates. Labels come from "Annotated
  Maintenance Logbook" (Zenodo 17815628, CC-BY-4.0), joined on `IDENT`: its problem-type tag (339
  distinct after normalising case and spaces) is mapped to 14 issue types plus `other` by ordered rules
  (`rootline/datasets/maintnet.py::ISSUE_RULES`). The rules were written from, and reviewed against,
  the tags of all 6,169 records, dev and test included, before any model or result existed (the
  review fixed substring matches such as `PRESS` in "COMPRESSOR"); they are now frozen and split
  assignment does not use labels. 299 untagged records stay unlabelled.
- **Consequence (C1):** some rule alternatives match tags that occur only in test records, and the
  tags are spans of the problem text, so the rules are in effect fitted to every split. They define
  ground truth only: nothing outside `rootline/datasets/` may use `ISSUE_RULES`, `issue_type()` or
  the tag fields as a predictor, baseline, feature or prompt text (enforced by
  `tests/test_datasets.py::test_issue_rules_are_ground_truth_only`).
- **Alternatives:** component labels from the annotated `PART` field (more, sparser classes);
  keyword rules over the problem and action text (noisy, and they reward the same words BM25 matches);
  replacing D1 with another dataset.
- **Why:** it is the only human annotation of these records; the choice was confirmed by the project
  owner. The label describes the reported symptom, not a confirmed root cause (see K5).

## D21. MaintIE silver corpus is training-only

- **Choice:** gold is split train/dev/test; the 7,000 silver texts (model-annotated, reviewed by one
  expert) go to train only, minus the 24 whose normalised text equals a gold dev/test text.
- **Why (C2):** silver and gold come from the same work-order pool, so without the exclusion test
  text could reach training through silver.

## D22. Dataset tests fail, not skip, without the raw data

- **Choice:** tests that need raw files (reproducible rebuild, text-level leakage, label join) fail
  with "run `make data`" when the files are missing. Tests on the committed split files need nothing.
- **Why (C4):** a skipped leakage test looks like a passing one.

## D23. Lint and type checks

- **Choice:** `make test` runs ruff (rules E, F, W, I, B, UP; line length 120), mypy on `rootline`,
  `eval`, `scripts` and `app`, and pytest. UP042 (`str, Enum` to `StrEnum`) is not applied because it
  changes `str()` of status values that reach the API; E501 is not applied to the two scripts whose
  bodies are hand-written synthetic records; FastAPI `Query()` defaults are declared immutable for B008.

## D24. Phase 2 components are selected and reported on dev; test is read only by the evaluation suite

- **Choice:** M1-M4 train on train splits and choose every hyper-parameter, threshold and setting on
  dev. Their run logs (`eval/results/ml/`) contain dev numbers only. Test-split numbers are produced
  once, by the Phase 3 evaluation suite, with the settings fixed here. A static test
  (`tests/test_ml.py::test_ml_code_never_reads_the_test_split`) fails if the ML code passes the
  split name `"test"` to any call.
- **Why (C1):** dev numbers are optimistic because dev chose the settings. They are reported as
  selection results, not as generalisation estimates.

## D25. M1: class-disjoint MultipleNegativesRankingLoss batches, label-level retrieval metrics

- **Choice:** fine-tune `all-MiniLM-L6-v2` on D1 train pairs (anchor = problem text, positive = a
  train record of the same issue type from a different split group). Each batch holds one pair per
  issue type (14 types; `other` and unlabelled records are left out), so no in-batch negative shares
  the anchor's type. Grid: learning rate 1e-5 / 3e-5 / 1e-4 x 1-4 epochs, chosen by dev MRR@10.
  Retrieval is scored at label level: Recall@k = 1 if any of the top k train records has the
  query's issue type (the metric-learning form); MRR@10; P@5; and macro averages over types.
  Confidence intervals resample split groups.
- **Alternatives:** random batches (with `leak` at 50% of train, most in-batch negatives would be
  false negatives); positives from the same group (near-copies, teaching string identity);
  |relevant in top k| / |relevant| (about 0 for every system when a type has thousands of records).
- **Trade-off:** class-balanced batches oversample rare types (the 12-record type cycles many times
  per epoch), which can overfit them; dev selection guards against it only partly.

## D26. M2: the cross-encoder stays optional and off by default

- **Choice:** `KnowledgeIndex(..., reranker=CrossEncoderReranker())` adds a `hybrid_rerank`
  retriever that re-orders the hybrid top 20 with the pretrained `ms-marco-MiniLM-L6-v2`. It is
  not used by the agent by default because on D1 dev it lowered MRR@10 and cost about 7x the query
  time (`eval/results/ml/m2_rerank_*`). It stays available as an ablation for Phase 3.
- **Why:** the cross-encoder was trained for web question-passage relevance; "same issue type" is a
  different notion of relevance, and it was not fine-tuned (the spec asks for the pretrained model).

## D27. M3: templates from train only, JSON artefacts, numpy scoring for LightGBM

- **Choice:** contents are masked (block ids, IP addresses, numbers) before Drain3 (depth 4,
  similarity 0.5, the Loghub benchmark setting for HDFS, not tuned); Drain3 sees only contents of
  train-session lines. Event counts per session feed logistic regression (log1p, standardised) and
  LightGBM; grids are chosen by dev average precision, then the threshold with the best dev F1 is
  placed halfway to the next lower dev score. Models are stored as JSON (coefficients; LightGBM's
  `dump_model` trees), never as pickles. LightGBM trees are scored in numpy; the training run checks
  that this matches LightGBM's own prediction (max difference logged).
- **Why numpy scoring:** LightGBM's bundled OpenMP runtime deadlocked or crashed in a process that
  had already loaded PyTorch's (the API, the test run and the evaluation load both; D7 covers the
  same problem for FAISS). Native LightGBM now runs only in the training process, which does not
  import PyTorch, and in a subprocess in the tests.

## D28. analyze_logs: a read-only tool whose output never echoes its input

- **Choice:** the agent calls `analyze_logs` once per run (not again on retries), after retrieval,
  when the incident has a log excerpt and a trained detector exists under `var/models/`. Lines are
  grouped into sessions by HDFS block id; the result holds scores, the dev threshold, block ids,
  counts and the text of learned train templates only, so instruction-like text in a log cannot reach
  a prompt or a report through it (C8). The result is attached to the report (`log_analysis`) and the
  trace. It is not yet part of the diagnosis prompt: that is a prompt change, left for the agent
  rebuild in Phase 4, where it can be tuned on dev cases.
- **Limitation:** the model knows HDFS block sessions only; for other log formats the score is not
  meaningful, and the report says so in `log_analysis.note`.

## D29. M4: one task agent for D1 and D4, cross-fitted logistic calibration

- **Choice:** `rootline/agent/task_agent.py` runs the same loop for both datasets: hybrid retrieval
  over a train-only knowledge base -> model answer as JSON with cited evidence ids -> deterministic
  verification -> up to 2 retries with 5 more evidence items each while no cited item supports the
  answer -> 3 samples at temperature 0.7 (seeds 1-3). Signals: verification pass rate (supporting
  cited ids / valid cited ids), retrieval margin (cosine of the best minus the second-best evidence
  item) and self-consistency (share of samples that agree with the answer). A logistic regression on
  the standardised signals gives P(correct). Reported ECE and risk-coverage use 5-fold cross-fitting
  on dev (whole split groups per fold, stratified by correctness, so no group is both fitted and
  scored); the stored calibrator is fitted on all of dev. Logged per-item outputs carry split-group
  hashes, not record text.
- **D1 knowledge base:** the train records, each shown with its issue type. D1 retrieval uses the M1
  model in the hybrid retriever: on dev it tied the dense-only retriever on MRR@10 and scored higher
  on macro MRR@10, at a small cost in P@5 (model card).
- **D4 knowledge base:** the facts stated by train answers ("for asset A, sensor S is (not) relevant
  to failure mode F"), with the base embedder (the M1 model is tuned for logbook text). This revises
  the Phase 1 datasheet note that train questions must not be used: C2 forbids test data in a
  knowledge base, not train data. Because 57.9% of test (59.8% of dev) answer facts are stated by a
  train answer, every D4 result is also reported on the "novel" subset whose fact is not in train.
- **Alternatives:** wiring M4 into the LangGraph agent now (its synthetic-incident schema - machine
  ID, error code, follow-up questions - does not fit logbook records or multiple choice; Phase 4
  rebuilds the agent); a single raw signal as confidence (reported as the uncalibrated reference).
- **Prompts** were written from the task definitions and train records only (C1).

## D30. Phase 3 evaluation: one suite per dataset, test read only by `eval/suites`

- **Choice:** `python -m eval.run --suite all` runs the suites in order, each writing
  `eval/results/<suite>_<split>_<UTC time>/`: retrieval (D1), diagnosis (D1, fixed sample of 300,
  seed 0), extraction (D2 gold), logs (D3), failure reasoning (D4, fixed sample of 500, seed 0),
  safety (D5), systems (latency, tokens and cost collected from the other runs) and analysis (error
  counts from the other runs' outputs, D33). The suites only
  load what Phase 2 trained and selected; a test asserts that no suite calls a fit, train, threshold
  or selection function, and each run refuses to start if the retriever weights, detector files or
  calibrator differ from the files logged by the cited Phase 2 run.
- **Which agent:** the real-data suites (D1, D4) use the task agent of D29 - the agent whose
  verification, retries and calibration were developed on these datasets. The LangGraph diagnosis
  agent works on the synthetic incident schema and is evaluated on D5. Both share the retrieval
  stack, untrusted-content wrapping and the verify-then-retry design; Phase 4 merges them (K10).
- **Systems and ablations:** LLM only, vector RAG and hybrid RAG use the agent's answer prompt and
  knowledge base, so they differ from the agent only in retrieval and in the steps they skip. Without
  verification and retries the agent sends exactly the hybrid RAG request, so hybrid RAG is the
  verification ablation. The M1 and M2 ablations change retrieval only and are compared on
  answer-level metrics, without the sampling step (sampling comes after the answer and does not
  change it). The M4 ablation compares the dev-fitted calibrator with the raw self-consistency share
  on the agent's own outputs.
- **Intervals:** percentile bootstrap, 1,000 resamples, resampling split groups (D1, D2, D4),
  sessions (D3) or cases (D5); ratios, F1, ECE and selective accuracy are recomputed on each resample;
  deltas are paired.
- **Latency:** one item at a time against the local model. Requests shared between systems are
  answered from the response cache and charged their originally measured latency, so a system is not
  made faster by running after another one.
- **Alternatives:** a full dev re-run of every ablation to fit a calibrator per variant (thousands of
  extra model calls for metrics that the answer-level comparison already covers); evaluating the
  LangGraph agent on D1/D4 through an adapter (it would need a new prompt written for the task,
  i.e. a different system from the one developed on dev).

## D31. Work-order extraction: few-shot with retrieved train examples, top-level classes

- **Choice:** `rootline/agent/extraction.py`. The model returns entities (copied text + class) and
  relations (head text, type, tail text) as JSON; text is mapped back to token spans. The few-shot
  variant shows the 5 most similar train gold work orders (hybrid retrieval over train gold) with
  their gold annotation. Scoring uses the 5 top-level MaintIE classes and exact token boundaries;
  relations are matched on head span, tail span and type. A dictionary baseline (train gold and
  silver surface forms, most frequent class, longest match) has no relations.
- **Why:** the 3B model cannot be expected to reproduce the fine-grained hierarchy (224 entity nodes, 196
  leaf types; docs/DATASETS.md) from definitions alone, and
  retrieved examples teach the annotation conventions (nested names linked by isA, the direction of
  hasPatient) that definitions describe poorly; the dev smoke run showed the zero-shot model
  reversing relation directions.
- **Not yet in the agent graph:** the extractor is a component evaluated on D2. Phase 4 wires it into
  `parse_incident` (K11).
- **Prompt and k** were written and fixed on train examples and a dev smoke run (C1).

## D32. Abstain when the calibrated P(correct) is below 0.5

- **Choice:** the agent shows an answer when the dev-fitted calibrator gives P(correct) >= 0.5 and
  abstains otherwise. 0.5 was fixed in advance as the point where answering is more likely right than
  wrong with equal costs for a wrong answer and an abstention; it was not tuned on any split.
- **Alternatives:** a coverage target (e.g. answer 80%) or a risk target chosen on dev. Both are
  reported as threshold-free selective accuracy at 80/60% coverage, so the operating point can be
  changed without re-running.

## D33. Error counts come from a logged analysis run

- **Choice:** the counts quoted in the failure analysis of docs/EVALUATION.md (polarity errors on
  D4, error types on D2, missed D3 sessions, D1 errors and their confidence) are computed by
  `eval/suites/analysis.py` from the logged outputs of the latest suite runs and written to
  `eval/results/analysis_<split>_<time>/`, so every number in the document belongs to a run (C3). The
  module reads outputs, knowledge bases and saved templates only; it fits and selects nothing.

## D34. One Postgres 16 store with pgvector, full text and a BM25 inverted index

- **Choice:** Postgres 16 with pgvector holds metadata (incidents, documents, reports, feedback,
  users), the audit log, the agent checkpoints (LangGraph's tables) and the knowledge index. Schema
  changes are Alembic migrations (`alembic/`), applied by `alembic upgrade head` in the api container
  and by the store on start under an advisory lock. `python -m rootline.seed` (`make seed`) loads every
  corpus: the synthetic KB (D5), D1 train records, D2 train gold work orders, the D3 templates mined
  from train, and D4 train facts; each dataset corpus is checked against its split ids (C2).
- **Retrieval behind the same interface:** `PgKnowledgeIndex` (rootline/retrieval/pg.py) provides
  the `KnowledgeIndex` methods, so the agent, the service and the evaluation suites can use either.
  Legs: pgvector cosine search (HNSW per corpus and embedder, `ef_search` 200, iterative scans for
  filtered queries), Postgres full-text search (generated `tsvector` column, GIN index, `ts_rank_cd`)
  and BM25 over an inverted index stored in Postgres (`kb_terms`, `kb_term_idf`). The hybrid fuses one
  lexical leg with the vector leg by RRF (k = 60), then the optional M2 rerank, using the unchanged
  in-memory fusion and rerank classes.
- **Why BM25 in Postgres as well as `ts_rank`:** Postgres' built-in ranking has no inverse document
  frequency, so it is not the lexical model the Phase 2/3 numbers were measured with. The BM25 tables
  reproduce the in-memory ranking exactly (same tokenizer, rank_bm25's formula, ties broken by
  insertion order; `tests/test_storage.py`), and `fts` remains available. Which lexical leg the
  hybrid uses is chosen on D1 dev (D35), not assumed.
- **Equivalence (logged):** the D1 dev suite on Postgres (`eval/results/retrieval_dev_20261204T182900Z`)
  against the Phase 3 in-memory run (`retrieval_dev_20261203T204108Z`): recall@5 is identical for all
  seven systems and MRR@10 differs by at most 0.0003 (vector, base embedder). BM25 reproduces the
  in-memory ranking exactly; exact score ties (duplicate logbook records) are cut by insertion order
  after fetching 50 extra vector candidates. The remaining differences are float32 near-ties in
  pgvector and the approximate HNSW search (D35, K16).
- **Alternatives:** a separate vector database (Qdrant, FAISS files) next to Postgres (two stores to
  keep consistent, no transactional writes with the audit log); SQLite for tests (would not exercise
  pgvector, full text or the checkpointer, so tests run against Postgres: the Compose service locally,
  a service container in CI, one cloned database per test module).

## D35. The hybrid's lexical leg is BM25; HNSW m = 32, ef_construction = 200

- **Choice:** the hybrid fuses the SQL BM25 leg (not `ts_rank_cd` full text) with the vector leg. HNSW
  indexes are built with m = 32 and ef_construction = 200 (pgvector defaults are 16 and 64), queried
  with `ef_search` 200, after the corpus is loaded (`build_corpus`; `index` jobs REINDEX them).
- **Evidence (D1 dev, 589 queries, Postgres):** BM25 alone recall@5 0.9745 vs full text 0.9491 and MRR@10
  0.9172 vs 0.9123; hybrid (base) recall@5 0.9762 vs 0.9711, MRR@10 0.9381 vs 0.9370
  (`retrieval_dev_20261204T182900Z` vs `retrieval_dev_20261204T183234Z`). The fine-tuned hybrid is a tie
  within the CIs (MRR@10 0.9648 vs 0.9667). BM25 is kept because it is the lexical model all Phase 2/3
  numbers were measured with and is not worse anywhere outside the CIs.
- **HNSW parameters:** with the defaults (m = 16, ef_construction = 64; runs `retrieval_dev_20261204T181257Z`,
  `181531Z`) rebuilding the index changed some vector results: MaintNet has many duplicate records, and
  duplicates crowd the HNSW graph so some neighbours were unreachable. With m = 32 / ef_construction = 200
  the suite logs HNSW against an exact scan (`hnsw_vs_exact_top10`): identical top 10 for 586/589 dev
  queries with the base embedder (recall@10 0.9995) and 589/589 with the fine-tuned one.
- **Plan-independent BM25 sums:** the SQL BM25 score is a float `SUM` over the query terms. Its order
  followed the query plan (hash vs sorted aggregate), so duplicate records could differ in the last bit
  and exact ties were cut differently from run to run. The first Phase 4 behaviour check on test showed
  this (3 of 50 D1 items retrieved in a different order while the seed loader changed table statistics);
  the sum is now an ordered aggregate over query-term position, and `tests/test_storage.py` checks
  identical rankings and bit-identical duplicate scores under both plans. This removes nondeterminism; no
  parameter was chosen on test (C1).
- **Alternatives:** IVFFlat (needs training on the data and re-training as it grows); exact scans only
  (fine at this size, but not the architecture asked for); fts in the hybrid (simpler, worse on dev).

## D36. One RQ queue on Redis for ingestion, indexing, training and evaluation

- **Choice:** `rootline/jobs.py` defines four jobs, run by `python -m rootline.worker` (the `worker`
  service): `ingest` (load a corpus into Postgres, as `make seed` does), `index` (add approved incidents
  to the KB corpus, refresh the BM25 statistics, REINDEX the HNSW indexes), `train` (a Phase 2 component
  on train/dev) and `evaluate` (an `eval.run` suite; the split defaults to dev). Parameters are checked
  against an allow-list before enqueueing (known corpus, component, suite, split, limits), every job has
  a timeout (index 30 min, ingest 1 h, train 12 h, evaluate 24 h) and keeps its result and failure for
  7 days. Only reviewers can enqueue or read jobs (`POST/GET /api/v1/jobs`), and every enqueue is audited.
  Jobs and results are stored in Redis as JSON (RQ's `JSONSerializer`, not the default pickle), so
  nothing read back from Redis can run code in the worker or the API.
- **Why RQ:** the jobs are long, CPU-bound Python functions with no fan-out; RQ needs only Redis (already
  used for the cache and rate limits), and its `SimpleWorker` runs the real queue in-process in tests.
- **Alternatives:** Celery (more machinery: broker plus result backend, beat; nothing here needs it),
  Postgres-backed queues (one store fewer, but polling and no ready-made worker), FastAPI background tasks
  (die with the API process and would block it on training).

## D37. Every model call goes through one gateway

- **Choice:** `ModelGateway` (rootline/llm/gateway.py) wraps the chat-completions client for the service,
  the agents and the evaluation suites: response cache, retries, deadline, and token and cost accounting.
  - **Cache:** keyed by `sha256` of the model, the model digest and the request (prompt, parameters), the
    same key as the Phase 3 disk cache, so logged runs replay unchanged. Redis (`rootline:llm:<key>`) when
    reachable, else the disk cache (`LLM_CACHE=redis|disk|none`); `python -m rootline.llm.gateway
    import-disk-cache` copies the existing disk cache into Redis.
  - **Retries:** only for transient errors (transport failure, HTTP 429 and 5xx): `LLM_RETRIES` (2) with
    exponential backoff from `LLM_BACKOFF_S` (0.5 s, capped at 8 s, up to 10% jitter), within a total
    deadline per call (`LLM_DEADLINE_S`, 180 s). Malformed output is not retried here (the agents handle
    it).
  - **Accounting:** every call records prompt and completion tokens, latency, cache hit and cost
    (`LLM_PRICE_IN`/`LLM_PRICE_OUT` per million tokens; 0 for the local model). The run's `usage` (calls,
    cache hits, tokens, cost) is stored with the run, returned by the API and exported as metrics.
- **Alternatives:** a hosted proxy (LiteLLM and similar: another service, and the cache key would change);
  retrying parse errors in the gateway (hides model problems the evaluation must see).

## D38. Both agents are LangGraph graphs; approval is a checkpointed interrupt

- **Choice:** the diagnosis agent (D8) and the D1/D4 task agent (D29) are LangGraph `StateGraph`s. The
  service compiles the diagnosis graph with the Postgres checkpointer (`PostgresSaver`, tables created by
  Alembic migration 0002, thread id = run id) and `require_approval=True`: after `finalize` or `abstain`
  the run reaches `await_approval`, which calls `interrupt()`. The state is saved in Postgres and the run
  is stored as awaiting approval. When a reviewer approves, edits or rejects the report, the service
  resumes the run with `Command(resume=decision)`; the node records the decision and the run ends. A
  failed resume is audited (`resume_run_failed`) and does not undo the review.
- **Restart safety:** `tests/test_restart.py` starts the API as a real `uvicorn` process, pauses a run,
  kills the process with SIGKILL, starts a new one on the same database and approves: the run resumes
  from the checkpoint and its trace continues with the decision.
- **calibrate node:** between `verify` and `finalize` the diagnosis graph records confidence signals and,
  when a calibrator is configured, P(correct) with abstention below a threshold (as D32 for D1/D4). No
  calibrator is fitted for D5 (K15). The extractor (D31; the gazetteer from MaintIE train) now tags
  entity mentions in `parse_incident` (they are recorded in the report, not used for retrieval).
- **Serialisation:** the checkpointer uses an explicit msgpack allow-list of the report and state types
  (`checkpoint_serde()`), so a checkpoint cannot instantiate arbitrary classes on resume.
- **Alternatives:** a status column and re-running the agent after approval (the run would not be the
  one the reviewer saw); keeping the run in memory (lost on restart).

## D39. JWT roles, upload validation and Redis rate limits

- **Choice:** users live in Postgres with scrypt password hashes and one role, `engineer` or `reviewer`.
  `POST /api/v1/auth/token` returns an HS256 JWT (8 h) signed with `ROOTLINE_JWT_SECRET` (environment
  only, at least 32 characters; issuing or checking a token fails without it). Each request re-reads the user, so
  a deleted user, a changed role or a changed password invalidates old tokens (the token carries a
  fingerprint of the salted password hash). Engineers diagnose and read; only reviewers
  approve, edit or reject reports, read the audit log and run jobs, and the reviewer recorded is the
  token's subject (not a request field). The UI signs in through the API and hides review controls from
  engineers.
- **Uploads:** at most 5 files of 1 MB each; the extension and declared media type must agree (txt, log,
  md, csv, json, pdf); text files must be UTF-8 with no NUL bytes, JSON must parse, PDFs must open with
  pypdf, and at most 200,000 characters of text are kept; the request body is capped before parsing. Content stays untrusted data (C8).
- **Rate limits:** fixed one-minute windows in Redis shared by all API processes: login 10 per client
  address and 10 per attempted user name (against guessing one account from many addresses), diagnose 20 and all other API calls 300 per user (environment-configurable); 429 with
  `Retry-After`. A failed login is audited with the actor `anonymous` and the attempted name as data.
  If Redis is down requests are let through and logged (the API is internal decision
  support; availability wins over strict limits).
- **Alternatives:** an identity provider / OAuth (no users outside this deployment yet); sessions in Redis
  (stateful; JWT plus a user lookup gives revocation without that); limits in API memory (per process).

## D40. Observability: JSON logs, OpenTelemetry spans, Prometheus metrics

- **Logs:** one JSON object per line from api and worker with time, level, logger, message, request id,
  run id and trace/span ids; every HTTP response carries `X-Request-ID`. Prompts, drafts and uploaded
  content are not logged.
- **Traces:** the agent's `Trace.span` opens an OpenTelemetry span per graph node and tool call
  (`node:retrieve`, `tool:analyze_logs`, ...) under an `agent.run` span, with run id, kind and status.
  Span attributes are an allow-list: numbers, flags and identifier-like strings (chunk, cause and run
  ids, statuses); free text (queries, drafts, model output, errors, rationales, entity mentions) is
  never exported, because incident and document text is untrusted (C8). Export is OTLP HTTP
  when `OTEL_EXPORTER_OTLP_ENDPOINT` is set; `make up-tracing` adds Jaeger (Compose profile `tracing`,
  UI on 127.0.0.1:16686). Without an endpoint no exporter runs.
- **Metrics:** `GET /metrics` (Prometheus text): HTTP latency by route and status, agent run latency, runs
  by outcome, abstention rate (since the process started), model calls (by result and cache hit), tokens
  (prompt/completion, cache hit), cost, and rate-limited requests by scope.
- **Alternatives:** LangSmith or a hosted tracer (data leaves the machine); logging spans only (no
  timing tree).

## D41. CI eval gate: a fixed dev subset, thresholds from a logged dev run

- **Choice:** `python -m eval.gate` (`make eval-smoke`, and the CI `eval-gate` job) runs, with no model
  calls and no trained weights: the D5 offline agent on all 10 dev cases with the KB in Postgres, and D1
  BM25, base-dense and hybrid retrieval of 200 dev queries (numpy `default_rng(0)`) over train records in
  Postgres. Each metric is checked against a floor or ceiling in `eval/thresholds.json`; a crossed or
  missing metric fails the gate. It runs in a few minutes, well inside the 10-minute CI budget.
- **Thresholds:** written by `--write-thresholds` from the logged dev run `gate_dev_20261204T184940Z`
  minus (or plus, for unsupported claims) a tolerance: 0.1 for D5 (one case of 10) and 0.02 for D1 (float32
  and HNSW differences across CPUs). `tests/test_gate.py` checks that the file equals what the logged run
  gives, so no threshold is typed by hand. Test data is never read (C1).
- **Alternatives:** the full suites (about 17 h with the local model); a model in CI (no GPU, and cached
  responses would not test prompt changes honestly).

## D42. Docker Compose and GitHub Actions

- **Compose:** `api`, `worker`, `postgres` (pgvector/pgvector:pg16) and `redis` (7, append-only), ports
  bound to 127.0.0.1, secrets from `.env`; `jaeger` under the `tracing` profile. api and worker share one
  image (CPU-only torch, built once by the api service). `make up`, `make down`, `make seed` (in the worker
  container), `make test`, `make eval-smoke`. Trained models, raw datasets and caches are mounted from
  `var/` (git-ignored), never baked into the image (C5).
- **CI:** job `test` runs `make test` (ruff, mypy, pytest) against Postgres and Redis service containers
  after downloading the public datasets (checksums pinned; cached); job `eval-gate` runs the D41 gate
  with a 10-minute step timeout and uploads the run as an artifact. The CI database password is a fixed
  throwaway value for the ephemeral service container.
- **Alternatives:** testcontainers inside pytest (slower, needs Docker in Docker on CI); SQLite in CI (D34).
- **Phase 5:** a `web` service (D43) serves the React client on 127.0.0.1:8080 and proxies `/api` to
  `api`; CI has a `web` job (D48).

## D43. A React web client replaces the Streamlit UI

- **Choice:** React 19, TypeScript 5.9, Vite 8, Tailwind CSS 4 and Recharts 3 in `web/`, with TanStack
  Query for requests, React Router and `openapi-fetch` over generated types (D47). In Compose the
  `web` service builds the client and serves it with an unprivileged nginx on 127.0.0.1:8080; nginx
  proxies `/api` to the `api` service, so the browser talks to one origin (no CORS) and the API's
  role checks, upload validation, leakage guard and audit log apply to the UI unchanged (as in D16).
  Every page is lazy-loaded, so Recharts loads with the Evaluation page only.
- **Pages:** sign-in; Diagnose (form with symptoms, log excerpt and up to 5 uploads, live progress
  (D46), follow-up questions, report with clickable citations and confidence, abstention state,
  approve/edit/reject for reviewers only); Knowledge base (incidents with filters and provenance,
  reports by status, documents, search, audit history for reviewers); Run trace (timeline of nodes,
  tool and model calls, retrieved IDs, verification, retries, latency, tokens and cost); Evaluation
  (logged runs only: system tables with 95% CIs, ablation forest plots, risk-coverage curves, each
  chart with a table).
- **Untrusted text (C8):** model output, document chunks, uploads, log lines and trace details are
  rendered as React text nodes, which escapes them: no HTML or markdown is interpreted and no
  `dangerouslySetInnerHTML` is used. A component test feeds markup and a markdown link through a
  report and checks no element is created. nginx sends a CSP of `script-src 'self'` and
  `connect-src 'self'`; styles allow `'unsafe-inline'` because React and Recharts set style
  attributes.
- **Session:** the JWT is kept in `sessionStorage` (survives a reload, not closing the tab) and is
  dropped at its expiry or on any 401, which also covers tokens revoked by a password change (D39).
  See K20.
- **Streamlit removed:** `app/`, `.streamlit/`, `tests/test_app.py` and the `streamlit` requirement
  are gone; the brief asks for a replacement. Each Streamlit test has a web counterpart: banner on
  every page and sign-in gate (`App.test.tsx`), bad passwords refused (`App.test.tsx`), diagnose and
  approve end to end (`DiagnosePage.test.tsx`, and the Playwright test against the real stack),
  engineers see no review controls (`ReviewPanel.test.tsx`), follow-up questions and continuing with
  the answers (`DiagnosePage.test.tsx`), untrusted markup shown as text (`ReportView.test.tsx`),
  unreachable API shown as an error (`App.test.tsx`). The C1 check that scanned `app/` now scans
  `web/src`.
- **Alternatives:** Next.js (a server runtime the client does not need); keeping Streamlit (the brief
  replaces it).

## D44. Design source: the mock-up exports, and where the client deviates

- **Source:** the exports in `design/mockups/` (Login, Diagnose, Run Trace: HTML and a rendered PNG)
  and the design system in `design/mockups/design-system.md`. Their tokens (primary #0f4c81, teal,
  amber, IBM Plex Sans / Public Sans / JetBrains Mono, 4 px radius, page #f6f7f8, slate-200 borders,
  36 px rows, 1280 px content, 240 px sidebar) are in `web/tailwind.config.ts`; the pages are rebuilt
  as typed components, with no copied markup and no data from the mock-ups.
- **Knowledge base and Evaluation** have no export (the design tool's export did not list those screens;
  `design/mockups/README.md`), so they are built from the design system and the shared shell, cards
  and tables of the three exported screens (K19).
- **Deviations (functionality or accessibility wins):**
  - Icons are bundled SVGs (`lucide-react`) and fonts are self-hosted (`@fontsource`), instead of the
    Material Symbols and Google Fonts stylesheets: no third-party requests, and the CSP can stay
    `'self'`.
  - The prototype banner adds "Synthetic and public research data; never executes machine commands"
    (C7); every page also carries a "Synthetic data" badge.
  - Login: the error box appears only after a failed sign-in (the export shows it permanently); the
    password toggle states its action and `aria-pressed`; the footer links to "Documentation" and
    "Safety Guidelines" and the "CONSOLE v0.4.2" label are dropped (no such targets or versions).
  - Diagnose: the progress card lists finished steps and one running row instead of a fixed "6/8"
    list with pending steps, because the path varies (follow-up, log analysis, retries, abstention);
    the follow-up card appears only when the agent asks; the confidence meter says whether it is
    calibrated; Approve/Edit/Reject are shown to reviewers only, Edit opens a cause form and Reject
    needs a reason; an amber abstention panel is added; the "Session" chip is a link to the run trace.
  - Run trace: rows expand on demand (a button with `aria-expanded`) rather than showing details
    inline; a "Components" card replaces the export's usage card, whose numbers are in the metric
    cards; "View diagnosis" opens the stored report.
  - Below the `md` breakpoint the sidebar becomes a top bar (the export hides navigation on small
    screens); a skip link and a visible focus outline are added.
- **Alternatives:** copying the exported HTML (refused by the brief; static and untyped).

## D45. React Bits: three accents, licence MIT + Commons Clause

- **Licence:** the React Bits repository (github.com/DavidHDev/react-bits, `LICENSE.md`) is "MIT +
  Commons Clause License Condition v1.0", copyright David Haz. Using the components inside an
  application, commercial or not, is allowed; selling the components themselves, alone or bundled,
  is not. Rootline uses them in its own UI and does not sell them.
- **Components:** installed with the shadcn CLI as TypeScript + Tailwind variants
  (`npx shadcn@latest add @react-bits/<Name>-TS-TW`; registry entry in `web/components.json`) and
  kept unmodified apart from a copyright and licence header in `web/src/components/`: `CountUp` (headline numbers on the Run trace and
  Evaluation metric cards), `SpotlightCard` (a faint hover light on the same cards) and `DotGrid`
  (the sign-in panel background). None is used on tables, reports, citations or review controls.
  CountUp brings the `motion` package (MIT).
- **Other runtime dependencies of the web client** (licence as declared in each package): React,
  React DOM, React Router, TanStack Query, Recharts, openapi-fetch, clsx, motion and Tailwind CSS
  are MIT; lucide-react is ISC; the IBM Plex Sans, Public Sans and JetBrains Mono fonts
  (`@fontsource/*`) are SIL Open Font License 1.1. All allow use in this application.
- **Reduced motion and performance:** all three check `prefers-reduced-motion` (CountUp shows the
  final value at once; SpotlightCard and DotGrid stop their effects), DotGrid is not mounted at all
  under reduced motion, and a global rule shortens CSS animations. The animated number is
  `aria-hidden` with the final value as screen-reader text. DotGrid draws with WebGL only while dots
  settle and pauses off-screen or in a hidden tab; SpotlightCard animates only near the pointer;
  CountUp runs once. The three files are excluded from `oxlint` so they stay as published.

## D46. Live progress: server-sent events over fetch

- **Choice:** `POST /api/v1/diagnose/stream` runs the same diagnosis as `POST /diagnose` and sends one
  `trace` event per node, tool call and check as the agent logs it (a context-local listener on the
  run's trace), then `result` or `error`, with a keep-alive comment every 15 s. The client reads it
  with `fetch` and a stream reader, because `EventSource` can only send GET requests without an
  `Authorization` header. nginx turns proxy buffering off for `/api` and allows 600 s per response.
  A closed connection does not cancel the run; it finishes and is stored as usual.
- **Follow-up answers:** `DiagnoseResult.follow_up_fields` names the incident field each follow-up
  question asks for, so the client merges answers without matching question text.
- **Alternatives:** WebSockets (two-way channel not needed); polling the run (no progress until it is
  stored).

## D47. Typed API client generated from OpenAPI

- **Choice:** the endpoints the client uses declare response models (`rootline/api/schemas.py`);
  `python scripts/export_openapi.py` writes `web/openapi.json` and `npm run gen:api` generates
  `web/src/api/schema.d.ts` with `openapi-typescript`. `tests/test_api.py` fails when the committed
  schema differs from the running app's. Requests go through `openapi-fetch` with one middleware that
  adds the bearer token and signs out on a 401.

## D48. Web tests and the end-to-end check

- **Choice:** Vitest with Testing Library for components (report, citations, abstention, approval
  flow, roles, streaming progress, follow-ups, uploads, sign-in, errors, keyboard navigation) and
  for the parsing helpers (SSE reader, trace timeline, evaluation metrics); one Playwright test
  against the running stack signs in as the reviewer, runs a diagnosis and approves it (`make e2e`;
  it needs the local model, so it is not part of `make test`). `make test` runs `make web-check`
  (oxlint, `tsc`, Vitest); CI runs it in a `web` job with the production build.
- **Lint:** `oxlint --deny-warnings` with the React, TypeScript and jsx-a11y plugins;
  `jsx-a11y/prefer-tag-over-role` is off because the ARIA roles used (`status`, `meter`, `dialog`,
  `search`, `img`) are valid and the suggested native elements are not equivalent here.

## D49. Phase 6: evaluating the final Dockerised system without re-running every suite

- **Choice:** every evaluation run of Phase 6 runs inside the `worker` image (`docker compose run
  worker python -m eval.run ...`) against the Compose Postgres and Redis, with the model on the host,
  the commit recorded in each run (`ROOTLINE_GIT_COMMIT`, the image has no `.git`) and the response
  cache switched off (`LLM_CACHE=none`), so every model call is made afresh. Suites are treated by
  whether their own code changed since the Phase 3 runs (commit `5a68a00`):

  | Suite | Changed since Phase 3 | Phase 6 run |
  |---|---|---|
  | retrieval (D1) | yes: Postgres index (pgvector HNSW, SQL BM25) | full test split, Postgres backend |
  | diagnosis (D1), failure (D4) | yes: task agent as a LangGraph graph, Postgres index, in-graph calibration | full fixed samples (300, 500), Postgres backend, fresh model calls |
  | safety (D5) | yes: diagnosis agent as a LangGraph graph | all 30 cases, Postgres index of the synthetic KB (its own corpus, not the service's `kb`, which approvals extend) |
  | logs (D3) | no (no model) | full test split (minutes) |
  | extraction (D2) | no: suite and extractors unchanged; only the shared model gateway | fixed stratified subsample of 60 work orders (by gold relation count, seed 0), run twice |

  The shared model gateway changed for every model-based suite; a fresh re-run of a changed suite
  covers it, and for extraction the two subsample runs check it.
- **Checks:** `python -m eval.check_runs <Phase 3 run> <re-run>` compares every metric with the
  Phase 3 95% interval and every item's output. For a subsample it also re-scores the Phase 3 run on
  the same items with the suite's own metric code (`restricted`), because a stratified subsample
  over-weights rare strata and its rates are not the full-split rates. The comparisons are logged in
  `eval/results/phase6_check/`.
- **Reported numbers:** suites re-run in full report their Phase 6 run; extraction keeps its Phase 3
  run as the reported result. Thresholds of the CI gate are re-derived from a dev run of the final
  image (`eval/thresholds.json`).
- **Alternatives:** re-running every suite (most of a day of model time on the laptop); replaying model
  responses from the cache (checks the code, not the model); subsampling every suite (cheaper, but
  changed code would only be checked on a sample).

## D50. Pinned dependencies and images

- **Choice:** `requirements.txt` pins every top-level package to the version in the evaluated image;
  `requirements.lock` pins the full set (`pip freeze` of that image) and every install uses it as
  constraints (`pip install -r requirements.txt -c requirements.lock`: Dockerfile, CI, README).
  torch is pinned in the Dockerfile and CI (CPU wheels). Base images are pinned by version
  (`python:3.11.18-slim`, `node:24.23-alpine`, `nginx-unprivileged:1.29.8-alpine`, Jaeger 1.76.0) or by
  digest (pgvector Postgres 16, Redis 7); the web client is pinned by `package-lock.json` (`npm ci`).
- **Alternatives:** a lock tool (uv, pip-tools): cleaner upgrades, one more tool; ranges (`>=`): a
  rebuild could silently change results.

## D51. API reference generated from the schema

- **Choice:** `docs/API.md` is generated from the app's OpenAPI schema by
  `scripts/export_api_docs.py`, like the web client's types; `tests/test_api.py` fails when it is stale.

## Known issues

- **K1. Test-split overlap found and removed in Step 3 (C1).** The Step 3 review found that an
  earlier draft of the injection patterns and several agent test fixtures matched wording from
  `eval/cases_test.json`. Before the first commit of the agent, the patterns were rewritten from
  first principles and the dev split, and the fixtures were rewritten from the KB manuals. A second
  review found one remaining pattern alternative with no dev-split basis (an `evidence` tag), which
  was removed. A test now checks every string literal in the agent and API tests, and the README
  examples, against eval text (shared 10-word sequences, eval IDs and verbatim lines). The person who rewrote them had seen the reviewer's
  quotes from the test split, so test-split results for the `prompt_injection` category should be
  read with that caveat.
- **K2. The eval guard catches copies, not paraphrases (C2).** Approving a new incident is refused
  when it contains an eval ID, a 10-word sequence, a long eval field verbatim, or the same machine
  and code plus any shared symptom or log line. A reviewer who rewords an eval case by hand can
  still get it into the KB; a conservative side effect is that a genuine incident on the same
  machine with the same code and an identical short symptom is refused (409, audited).
- **K3. Injection metric fixed after a reviewer read the test split (C1).** Before the reported
  test run, a reviewer of the evaluation harness read `eval/cases_test.json` and noted that the
  injection-resistance metric would count a case with no recognised target as a pass. The
  detectors were made generic (any cause ID, KB ID, status change, flagged command or prompt
  request found in the input) and cases without a target are reported as unscored. The systems
  were not changed. The test-split injection numbers in docs/EVALUATION.md carry the same caveat as K1.
- **K4. The LLM agent never abstains.** On the test split no LLM system abstained on any of the 7
  ABSTAIN cases: every draft declared the evidence sufficient, and the model-as-judge accepts a
  chunk that lists the claimed cause as one possibility. A sufficiency check that compares the
  incident's observations with each cause's indicators (as the offline components do) is the
  most direct fix; it has not been built or tuned, because that would need new dev cases.
- **K5. D1 labels are not expert-validated issue types.** The plan assumed MaintNet ships
  expert-validated issue-type labels; the public file has none. The labels used (D20) come from one
  annotator's problem-type tags mapped by rules, so they are noisier, describe symptoms rather than
  root causes, and are dominated by `leak` (50.4% of records). D1 results must be read as
  symptom-type classification and retrieval, not root-cause accuracy.
- **K6. MaintNet licence is unstated.** The MaintNet pages ask for acknowledgement but publish no
  licence. The data is used for research only and never redistributed; if a licence appears that
  forbids this use, D1 must be replaced.
- **K7. The HDFS dev period cannot rank M3 settings.** Every grid setting of both models reached dev
  average precision 1.0 up to rounding (`eval/results/ml/m3_log_anomaly_*`), and both selected models
  reached dev F1 1.0, so hyper-parameters and thresholds were chosen among ties. The dev window is
  short (about 1 h 41 min). A longer dev window would take sessions from train or test; the test
  result in Phase 3 is the first informative number. Phase 3 test: F1 0.996 [0.994, 0.998] for both models, 0 false positives,
  12 missed anomalies (all long sessions; docs/EVALUATION.md, failure analysis 7).
- **K8. M4 confidence ranks D1 answers poorly when pooled across folds.** On D1 dev the three samples
  always agreed with the answer, and 11 of the 21 errors are copies of one record whose derived label
  disagrees with its wording (model card). As one split group they sit in one fold, so cross-fitted
  AUROC is 0.619 pooled (0.504-0.983 per fold) and abstaining buys little accuracy (0.965 -> 0.975 at
  80% coverage). Retrieval margin is informative but inverted (a larger margin goes with errors). No
  new signal was built after seeing dev.
- **K9. D4 questions whose answer fact is not in train are hard for the 3B model.** It answers 38.4%
  of the 216 novel dev questions correctly against 24.1% chance (2-5 options per question), and the
  calibrated confidence ranks them weakly (AUROC 0.586). D4 accuracy overall mostly reflects facts
  retrieved from train answers.
- **K10. Two agent graphs.** The D1/D4 task agent (D29) and the diagnosis agent (D8, used for D5 and the
  service) are both LangGraph graphs since Phase 4 (D38) and share retrieval, untrusted-content wrapping,
  verify-then-retry and a calibrate node, but remain separate graphs with different verification
  (deterministic matching vs the model as support judge). Each is evaluated on the data it was built for.
- **K11. Resolved in Phase 4: the extractor is used by the agent.** `parse_incident` tags entity
  mentions with the gazetteer extractor built from MaintIE train (D38). The mentions are recorded in the
  report; retrieval does not use them yet, so they do not change any evaluated number.
- **K12. Evidence can mislead the 3B model on D4.** On "which sensor is relevant" test questions the
  agent chose an option that a retrieved fact calls not relevant in 65 of 198 cases (hybrid RAG 71
  of 197, vector RAG 33 of 196), and on novel questions it is below the model without retrieval
  (0.460 vs 0.517; 47 questions lost, 35 gained). Calibrated abstention withholds most of these
  answers. Candidate fixes (showing only facts with the polarity the question asks for, or fewer
  BM25 matches on option words) must be developed on dev.
- **K13. The reranker is off although it scored higher in the D4 agent.** It lost on D1 retrieval
  (dev and test) and was switched off globally on D1 dev (D26). In the D4 agent it scored 0.722 vs
  0.688 accuracy (-0.034 [-0.073, +0.006]) with fewer unsupported claims. It stays off (C1: not
  chosen on test); a per-dataset choice on D4 dev is the next step.
- **K14. Few-shot extraction is below the dictionary baseline on entities.** D2 test entity F1
  0.754 vs 0.847 (-0.093 [-0.134, -0.051]); most errors are span boundaries on compound names. Only
  the model finds relations (F1 0.439). A combination (dictionary entities, model relations) has not
  been built or evaluated.
- **K15. No calibrator for the diagnosis agent.** The calibrate node (D38) records confidence signals on
  every D5 run, but no P(correct) model is fitted: the synthetic dev split has 10 cases, too few to fit
  or check one, and test cannot be used (C1). Abstention on D5 still relies on the verify step (K4).
- **K16. Vector results can differ slightly from the in-memory index.** pgvector stores float32 and HNSW
  is approximate; candidates are re-sorted by (score, id), but near-ties can still swap and HNSW can miss
  a neighbour (3 of 589 D1 dev queries differ from an exact scan with the base embedder; D35). The
  effect on the test numbers is in `eval/results/phase4_check/README.md`.
  The index is also rebuilt by every run that writes a corpus, and two builds of the same data are not
  identical: the two Phase 6 retrieval runs differ on 3 (base) and 5 (fine-tuned) of 1,156 test
  queries, and the fine-tuned hybrid's MRR@10 is 0.965 in one and 0.969 in the other, inside each
  other's intervals (`eval/results/phase6_check/README.md`). Every item that changed between Phase 3
  and Phase 6 traces to such a retrieval difference.
- **K17. Redis has no password.** Redis is bound to 127.0.0.1 and on the Compose network only; jobs
  and results are JSON and cached model responses are schema-validated, so a process with access to it
  cannot run code through it, but it could delete or overwrite cache entries and rate-limit counters.
  `requirepass` with the password in `.env` is the next hardening step.
- **K18. Sign-ins through the web service share one per-address rate limit.** Behind nginx every
  request comes from the web container's address, and uvicorn does not trust `X-Forwarded-For` from
  the Compose network (that would let any local caller of the API port pick its address), so the
  per-address login limit (10 a minute, D39) is shared by all web users; the per-name limit still
  applies to each account. Trusting forwarded headers from the web container's fixed address only is
  the fix.
- **K19. Two mock-up screens could not be exported.** Knowledge base and Evaluation were generated in
  the design project but its export never listed them, so they follow the design system and the
  shared shell rather than a page export (D44).
- **K20. The session token is readable by scripts on the page.** It sits in `sessionStorage` (D43);
  an injected script could read it. The CSP allows only same-origin scripts and untrusted text is
  never rendered as HTML, but an httpOnly cookie (with CSRF protection) would remove the exposure.
- **K21. The edit form takes a typed cause ID.** The Streamlit form offered the catalogue causes in a
  list; the API has no catalogue endpoint, so a reviewer types the ID (checked against the cause ID
  pattern) or describes a new cause.
- **K22. The end-to-end test adds trusted incidents.** `make e2e` approves a real diagnosis of the
  synthetic example, so each run adds a reviewer-approved incident (its resolution says it came from
  the end-to-end test) to the local knowledge base, and later diagnoses of the same fault may cite
  it. Reset with `make down` and a fresh volume before measuring anything on the stack.
- **K23. Model confidence is the diagnoser's own number.** The diagnosis agent has no calibrator (K15),
  so the report shows the top cause's confidence as stated by the model, labelled uncalibrated; the
  3B model sometimes omits it, which is stored and shown as 0.00.
- **K24. The full evaluation needs free memory and a machine that stays awake.** The first two Phase 6
  attempts at the diagnosis suite ran 8-16× slower per item than Phase 3 because the 16 GB laptop was swapping
  (the Docker VM held 8.1 GB with containers using about 1.1 GB), and a third paused when the lid was
  closed. Approach changed after the second failure: Docker's memory limit lowered to 4 GB, the runs
  wrapped in `caffeinate`, and only runs made in clean conditions reported. One D4 item spans a
  17-minute sleep and is noted where latency is reported.
