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
  incidents, `KnowledgeIndex.add`) is checked against eval case IDs and 10-word shingles of eval text.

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

## Known issues

_None yet._
