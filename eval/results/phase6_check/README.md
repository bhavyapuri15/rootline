# Phase 6: evaluation on the final Dockerised system

Every run below was made inside the `worker` container (image `rootline-app:dev`, built from commit
`a894d6a`; each run's `config.json` records it) against the Compose Postgres 16 + pgvector and Redis,
with the local model `rootline-qwen2.5-3b` (digest `c78c4ee0…`) on the host and the response cache
switched off (`LLM_CACHE=none`): no model call was served from a cache. Which suites were re-run in
full and why: docs/DECISIONS.md D49. Each comparison is `python -m eval.check_runs <reference>
<re-run>`, saved here as `comparison_<re-run>.json`. No parameter, threshold or prompt was chosen with
these runs (C1).

## Re-runs in full (code changed since Phase 3) — reported in docs/EVALUATION.md

| Suite | Phase 3 run | Phase 6 run (reported) | Metrics inside the Phase 3 95% CI | Items identical to Phase 3 |
|---|---|---|---|---|
| retrieval (D1, 1,156 queries) | `retrieval_test_20261203T205207Z` | `../retrieval_test_20261207T004818Z` | 65 / 65 | bm25, vector_base, hybrid_rerank_base: all; hybrid_base: all but 2; the three fine-tuned systems: all but 5 |
| diagnosis (D1, 300 items, 6 systems) | `diagnosis_test_20261204T001106Z` | `../diagnosis_test_20261206T195722Z` | 48 / 48 | agent, hybrid RAG, reranker, model alone: 300 / 300; vector RAG 299; base embedder 298 (one answer changed, now correct) |
| failure (D4, 500 questions, 6 systems) | `failure_test_20261204T101114Z` | `../failure_test_20261206T234027Z` | 60 / 60 | hybrid RAG, vector RAG, reranker, model alone: 500 / 500; fine-tuned embedder 499; agent 498 (one answer changed, now wrong) |
| safety (D5, 30 cases, 7 systems) | `safety_test_20261204T101116Z` | `../safety_test_20261206T234042Z` | 64 / 64 | every case of every system |
| logs (D3, 115,012 sessions; code unchanged, no model) | `logs_test_20261204T064108Z` | `../logs_test_20261204T232004Z` | 7 / 7 | the same 24 misclassified sessions |

Every item that differs from Phase 3 also retrieved a different evidence list. Retrieval moved from
the in-memory index to Postgres, where pgvector's HNSW index is approximate and is rebuilt by each run.
Its top 10 equals an exact scan on 1,154 / 1,156 test queries with the base embedder and 1,151 / 1,156
with the fine-tuned one in the reported retrieval run (`hnsw_vs_exact_top10` in its metrics; K16).
With the same evidence, the fresh model calls reproduced the Phase 3 answers exactly: 1,201 agent
calls on D1 and 2,581 on D4, none cached.

## Second runs (run to run agreement on the final system)

| Suite | Run 1 | Run 2 | Result |
|---|---|---|---|
| safety | `safety_test_20261204T232021Z` | `../safety_test_20261206T234042Z` | identical on every case of every system |
| retrieval | `retrieval_test_20261204T231944Z` | `../retrieval_test_20261207T004818Z` | 65 / 65 inside run 1's intervals; 3 queries (vector_base) and 5 (each fine-tuned system) differ, from the rebuilt HNSW index |
| extraction (60-item subsample) | `extraction_test_20261205T022301Z` | `extraction_test_20261205T022827Z` | identical on every work order of every system |

Run 1 of safety and retrieval was made while the laptop was swapping heavily, so its latency is not
used; run 2 is reported. Their quality metrics agree (above).

## Extraction: unchanged suite, stratified subsample run twice

The extraction suite and extractors did not change since Phase 3, so the Phase 3 run
(`../extraction_test_20261204T064054Z`) stays the reported result. A fixed stratified subsample of 60
of the 215 gold test work orders (by gold relation count 0 / 1 / 2 / 3+, seed 0) was run twice with
fresh model calls (120 per run):

- Both runs give the same predicted entities and relations as Phase 3 on all 60 work orders, for all
  three systems, and as each other.
- Against Phase 3 re-scored on the same 60 work orders: 27 / 27 metrics inside the intervals (equal
  values). Against the full 215-item Phase 3 intervals, 21 / 31: the stratified subsample over-weights
  work orders with many relations, so its rates (entity F1 0.714 few-shot) are not the full-split rates
  (0.754); the items themselves are unchanged.

## Notes

- The laptop slept for 17 minutes during the D4 model-alone system (host sleep 20:01-20:18 UTC). One
  item (id 1571) logged 25.0 s; without it, that system's mean is 0.87 s instead of 0.92 s. No other
  item or run was affected (every other run was made with sleep prevented).
- `systems_test_20261207T005402Z` and `analysis_test_20261207T005406Z` summarise the reported runs
  above (extraction from Phase 3). The analysis counts equal Phase 3's except that 9 (was 8) agent D4
  errors cite a fact supporting the gold option: the one changed D4 item.
- The dev gate run `../gate_dev_20261204T222132Z` (in the same image) re-derived `eval/thresholds.json`;
  the values are unchanged and the gate passes on the host too (`../gate_dev_20261204T222715Z`).
