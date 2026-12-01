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

## Known issues

_None yet._
