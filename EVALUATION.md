# Evaluation

All cases are synthetic. No results have been recorded yet: this file reports numbers only from
runs logged in `eval/results/`.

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

_No runs recorded yet._
