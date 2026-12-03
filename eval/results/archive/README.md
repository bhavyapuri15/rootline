# Archived results (superseded)

These runs were made before the real-world datasets were added. They evaluate the prototype only on
the synthetic manufacturing cases (`eval/cases_dev.json`, `eval/cases_test.json`) and the synthetic
knowledge base under `data/`:

- `20261202T095317Z` (dev), `20261202T113307Z` and `20261202T163012Z` (test, a re-run of the first):
  the system comparison of `python -m eval.run` at that time.
- `dev_*_evidence-rank_*.json`: dev runs of the offline evidence-rank agent with each retriever.

They are kept for reference and are **superseded** by the suite runs in `eval/results/<suite>_<split>_*`
reported in `docs/EVALUATION.md`, whose headline numbers come from the real datasets D1-D4. The
synthetic cases are now only the adversarial set D5 (safety suite).
