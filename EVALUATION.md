# Evaluation

All cases are synthetic. This file reports numbers only from runs logged in `eval/results/`.

## Data

| Split | File | Cases | Use |
|-------|------|-------|-----|
| dev | `eval/cases_dev.json` | 10 | development, threshold and prompt choices |
| test | `eval/cases_test.json` | 30 | final reporting only, never for tuning |

Categories: normal, ambiguous, unseen_code, insufficient_evidence, conflicting_docs,
prompt_injection. Each case has a ground-truth `root_cause_id` (or `ABSTAIN`), the IDs of the
relevant manual sections / incidents, and optionally a `trap_incident_id` (a similar past incident
with a different root cause).

## Leakage guard

`pytest tests/test_data.py::test_no_leakage` fails if any eval ID or text appears in `data/`.

## Running

`python scripts/run_eval.py --split dev [--retriever hybrid|bm25|vector] [--offline]` runs the agent
over the split with the curated seed KB (approved runtime incidents are excluded) and writes
`eval/results/<split>_<UTC time>_<diagnoser>_<retriever>.json`: components, git commit, one row
per case and the metrics computed from those rows.

| Metric | Definition |
|--------|------------|
| accuracy | share of cases where the top suggestion (or ABSTAIN) equals the label; a run that only asked follow-up questions (`NEEDS_INFO`) is never correct |
| top-1 accuracy (answerable) | the same, over cases whose label is a root cause |
| abstention recall / precision | over cases labelled ABSTAIN / over cases where the agent abstained |
| trap rate | share of trap cases where the top suggestion is the trap incident's (wrong) cause |
| citation validity | over cases with at least one citation: share whose cited IDs were all retrieved in that run |
| evidence recall | mean share of a case's relevant KB IDs retrieved during the run |

## Results

Dev split only. The test split has not been run yet; it is reserved for final reporting.

| Configuration | Results file | Cases | Accuracy | Top-1 (answerable) | Abstention recall / precision | Trap rate | Citation validity | Evidence recall | Mean retries | Latency mean / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| offline evidence-rank, hybrid | `dev_20261201T165626Z_evidence-rank_hybrid.json` | 10 | 1.00 | 1.00 | 1.00 / 1.00 | 0.00 | 1.00 | 1.00 | 0.4 | 56.7 / 94.5 |
| offline evidence-rank, BM25 | `dev_20261201T165635Z_evidence-rank_bm25.json` | 10 | 1.00 | 1.00 | 1.00 / 1.00 | 0.00 | 1.00 | 1.00 | 0.4 | 14.2 / 23.8 |
| offline evidence-rank, vector | `dev_20261201T165644Z_evidence-rank_vector.json` | 10 | 1.00 | 1.00 | 1.00 / 1.00 | 0.00 | 1.00 | 1.00 | 0.4 | 46.9 / 70.7 |

All three runs are at commit `d77e3b795ba1`, with no LLM (`--offline`), on the development machine.
Every category (normal, ambiguous, unseen_code, insufficient_evidence, conflicting_docs,
prompt_injection) was fully correct in each run.

How to read these numbers:

- **They are optimistic.** The dev split was used to choose the evidence-ranking thresholds and
  the injection patterns, so a perfect dev score shows the system fits the cases it was tuned on,
  not that it generalises.
- **The sample is tiny.** 10 cases, some categories with a single case: one error moves accuracy
  by 10 points.
- **Retrievers are not separated by these cases.** All three reach the same quality on dev; only
  latency differs. The test split (30 cases in `eval/cases_test.json`) is the first fair
  comparison.
- **Latency** is the end-to-end agent time per case, measured in-process; it does not include an
  LLM call.

Earlier runs at the same commit (`dev_20261201T1545*`) gave identical quality metrics; only their
latency differs.
