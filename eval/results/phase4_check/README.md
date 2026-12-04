# Phase 4 behaviour check (test split, Postgres + Redis stack)

The full evaluation takes about 17 h with the local model, so it was not re-run. Instead, on the
Phase 4 stack (Postgres 16 + pgvector index, model gateway with the Redis response cache, LangGraph
task agent):

- the retrieval suite (D1, all 1,156 test queries, no model) on the Postgres index,
- the logs suite (D3, all 115,012 test sessions, no model),
- a fixed stratified subsample of 50 diagnosis items (D1 issue type; by gold label, seed 0, drawn
  from the 300-item Phase 3 sample) for all six systems on the Postgres index.

Each re-run is compared with its Phase 3 run by `python -m eval.check_runs <phase 3 run> <re-run>`;
the output is in `comparison_<re-run>.json`. The gate run `gate_dev_*` is `make eval-smoke` (dev only).
All data is public research data (D1, D3). No parameter, threshold or prompt was chosen with these
test runs (C1). One code change was prompted by this check: the BM25 determinism fix in point 3, which
removes plan-dependent tie-breaking, chooses nothing, and is tested on synthetic records.

| Suite | Phase 3 run | Re-run | Metrics inside the Phase 3 95% CI | Items |
|---|---|---|---|---|
| retrieval | `retrieval_test_20261203T205207Z` | `retrieval_test_20261204T191223Z` | 65 / 65 | 6 of 7 systems identical on all 1,156 queries; hybrid (base) differs on 2 |
| logs | `logs_test_20261204T064108Z` | `logs_test_20261204T185940Z` | 7 / 7 | the same 24 misclassified sessions; F1 0.9964 for both models, as in Phase 3 |
| diagnosis, 50-item subsample | `diagnosis_test_20261204T001106Z` | `diagnosis_test_20261204T191327Z` | 41 / 48 (see below) | 300 / 300 item rows identical (6 systems x 50 items); 453 / 453 model calls served from the cache |

## Differences and causes

1. **Retrieval, hybrid with the base embedder: 2 of 1,156 queries** (ids 104037, 104872); MRR@10
   0.9203 -> 0.9208 (Phase 3 CI [0.8754, 0.9503]), recall@5 unchanged at 0.9472. Cause: HNSW is
   approximate. For both queries the exhaustive Postgres scan returns the same 50 vector candidates as
   the in-memory index, while HNSW misses one of them, which shifts the reciprocal-rank sums. The
   vector leg's own top 10 is unchanged (HNSW equals the exact scan on 1,153 / 1,156 queries with the
   base embedder and 1,156 / 1,156 with the fine-tuned one; `hnsw_vs_exact_top10` in the run's
   metrics). See docs/DECISIONS.md D35 and K16. The retrieval run made before the BM25 fix in point 3
   (`retrieval_test_20261204T185924Z`) gives the same result: 65 / 65 metrics, the same 2 queries.
2. **Diagnosis subsample: 7 metrics outside the Phase 3 intervals, with identical items.** The
   subsample is stratified by label, so rare labels are over-represented and a rate over 50 items is
   not the rate over 300. On the same 50 ids, Phase 3 and the re-run give the same answers, citations
   and unsupported-claim flags for every system. For example, hybrid RAG has 1 unsupported claim among
   the 50 items in both runs (rate 0.02), and 1 among the 300 in Phase 3 (0.0033, CI [0, 0.012]). The
   same holds for vector RAG's unsupported-claim rate, the deltas built from these rates and from
   agent vs rerank accuracy (agent 49/50, rerank 46/50 in both runs), and the agent's ECE on 50 items.
   Accuracy on the subsample is inside the Phase 3 interval for every system (agent 0.98 vs Phase 3
   0.9667 [0.9356, 0.9881]).
3. **Found and fixed during the check: BM25 ties depended on the Postgres query plan.** The first
   diagnosis re-run (`diagnosis_test_20261204T190057Z`, comparison file kept) retrieved 3 of the 50
   hybrid-RAG items in a different order. The answers and correctness were unchanged, but the
   citations differed. The SQL BM25 score is a float sum over query terms whose order followed the plan
   (hash vs sorted aggregate; the seed loader was changing table statistics at the time), so exact ties
   between duplicate records broke differently. The sum now runs in query-term order
   (`rootline/retrieval/pg.py`, test `test_bm25_ranking_does_not_depend_on_the_query_plan`). After the
   fix, the re-runs above are identical to Phase 3 on every diagnosis item, and every model call hit the
   response cache, so every prompt was byte-identical to Phase 3.

No difference changes a Phase 3 conclusion.
