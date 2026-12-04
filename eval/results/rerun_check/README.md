# Re-run check of the Phase 3 test runs

Three suites were run a second time, from commit `5a68a00` plus the not-yet-committed analysis
module (which these suites do not use; hence the different code fingerprints), with every model call
answered from the response cache:

| Re-run | Reported run |
|---|---|
| `retrieval_test_20261204T142802Z` | `../retrieval_test_20261203T205207Z` |
| `logs_test_20261204T142814Z` | `../logs_test_20261204T064108Z` |
| `diagnosis_test_20261204T144433Z` | `../diagnosis_test_20261204T001106Z` |

Every value in `metrics.json` (412, 50 and 565 values; latency and cache-hit counts excluded) and every
diagnosis answer and citation list in `outputs/` equals the reported run. These runs sit in a
sub-directory so that the suites' "latest run" lookup keeps reading the reported runs.
