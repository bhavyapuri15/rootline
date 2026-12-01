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

## Results

_No runs recorded yet._
