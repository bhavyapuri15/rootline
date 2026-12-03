# Model card: Rootline D1 retriever (M1)

A sentence-embedding model fine-tuned to retrieve past aviation maintenance logbook records that
describe the same kind of problem as a new one. It is part of Rootline, a decision-support
prototype: it ranks evidence for a human, it does not decide anything.

All numbers below are from the dev split and come from logged runs: M1 = `eval/results/ml/m1_retriever_20261203T200144Z/`,
M2 ablation = `eval/results/ml/m2_rerank_20261203T200323Z/`. **Dev chose the learning rate and epoch count, so dev
numbers are optimistic.** Test-split results are produced only by the evaluation suite (Phase 3).

## Model details

| | |
|---|---|
| Base model | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0), 384-dim, mean pooling, cosine similarity |
| Fine-tuning | MultipleNegativesRankingLoss (scale 20, cosine), AdamW, weight decay 0.01, linear schedule with 10% warm-up, max 128 word pieces, seed 0, CPU |
| Selected | learning rate 1e-4, 2 epochs (586 steps of 14 pairs), chosen by dev MRR@10 from 1e-5 / 3e-5 / 1e-4 x 1-4 epochs; 1e-4 is the largest rate in the grid, so a larger one was not tried |
| Code | `rootline/ml/retriever.py`; `make ml-retriever` reproduces it: an earlier run from not-yet-committed code (`m1_retriever_20261203T165813Z`) gave the same dev numbers; the run config logs the SHA-256 of the saved weights |
| Weights | `var/models/retriever-maintnet/` (git-ignored, not distributed) |

### Training pairs

- Anchor: the problem text of a D1 train record. Positive: the full text ("Problem: ... Action: ...")
  of another train record with the same issue type and a different split group (a different
  normalised problem text), so a pair is never a copy of itself.
- Every batch holds exactly one pair per issue type, so the other 13 positives in the batch, used as
  negatives, always have a different type (no false negatives). This also balances the classes:
  `leak` is half of train but one pair in 14 per batch.
- 4,098 train records of 14 issue types take part (`other` and the 207 unlabelled train records are
  left out). One epoch = 293 batches = 4,102 pairs.

## Intended use

- Ranking past logbook records (problem + action) for a new problem description, as evidence for
  an engineer or for the Rootline agent, which cites the records it uses.
- Domain: free-text maintenance logbook entries of general-aviation piston aircraft in English
  logbook shorthand (D1, MaintNet).

**Out of scope:** making or approving maintenance decisions; other languages; other equipment or
record styles without re-evaluation (the D4 sensor facts use the base model for this reason);
safety-critical use of any kind.

## Training and evaluation data

D1 (MaintNet logbook + Zenodo problem-type annotation; datasheet in `docs/DATASETS.md`). Group
split by normalised problem text: train 4,317 records, dev 618, test 1,234. Issue types are derived
from one annotator's problem-type tags by fixed rules (D20); they describe the symptom type, not a
verified root cause (K5).

- **Corpus:** all 4,317 train records. **Queries:** the 589 dev records whose issue type is not
  `other` (unlabelled dev records have no answer), from 202 split groups.
- **Relevance:** a corpus record is relevant when it has the query's issue type.

## Metrics

- **Recall@k:** 1 if any of the top k records has the query's issue type, else 0, averaged over
  queries (the metric-learning form; with hundreds of relevant records per type,
  |relevant in top k| / |relevant| would be near 0 for every system).
- **MRR@10:** 1 / rank of the first relevant record in the top 10 (0 if none). **P@5:** share of the
  top 5 that is relevant.
- **Macro:** each metric averaged per issue type, then over the 13 types present in dev. `leak` is
  392 of the 589 queries, so the plain average mostly measures `leak`.
- **95% CIs:** percentile bootstrap, 1,000 resamples, resampling split groups (records of one group
  are near-duplicates and not independent). Deltas use a paired bootstrap.

## Results (dev)

Dense retrieval, base model vs fine-tuned:

| Metric | Base | Fine-tuned | Delta (95% CI) |
|---|---|---|---|
| Recall@1 | 0.900 [0.820, 0.947] | 0.961 [0.908, 0.990] | +0.061 [+0.030, +0.113] |
| Recall@5 | 0.983 [0.963, 0.996] | 0.971 [0.921, 0.997] | -0.012 [-0.063, +0.021] |
| Recall@10 | 0.988 [0.971, 0.998] | 0.971 [0.921, 0.997] | -0.017 [-0.068, +0.016] |
| MRR@10 | 0.931 [0.876, 0.965] | 0.966 [0.912, 0.993] | +0.034 [+0.013, +0.070] |
| P@5 | 0.894 [0.817, 0.939] | 0.962 [0.909, 0.990] | +0.069 [+0.038, +0.122] |
| Macro MRR@10 | 0.784 | 0.898 | |
| Macro P@5 | 0.631 | 0.897 | |
| Macro Recall@5 | 0.927 | 0.931 | |

Fine-tuning puts a same-type record first more often (Recall@1, MRR@10, P@5 all improve, with
intervals above 0) and helps most on the less frequent types (macro MRR@10 +0.114). It does **not**
improve Recall@5 or Recall@10: 17 of 589 dev queries have no same-type record in the top 10 after
fine-tuning, against 7 before; the changes are within their intervals.

Retrieval pipelines (M2 ablation, same queries and corpus):

| System | Recall@5 | Recall@10 | MRR@10 | P@5 | Macro MRR@10 | ms / query |
|---|---|---|---|---|---|---|
| BM25 | 0.975 | 0.986 | 0.917 | 0.873 | 0.770 | 1.4 |
| Dense, base | 0.983 | 0.988 | 0.931 | 0.894 | 0.784 | 5.5 |
| Hybrid (BM25 + dense, RRF k=60), base | 0.976 | 0.983 | 0.938 | 0.901 | 0.809 | 8.2 |
| Hybrid, base + cross-encoder rerank | 0.975 | 0.983 | 0.928 | 0.903 | 0.779 | 53.6 |
| Dense, fine-tuned | 0.971 | 0.971 | 0.966 | 0.962 | 0.898 | 4.6 |
| Hybrid, fine-tuned | 0.971 | 0.971 | 0.965 | 0.954 | 0.913 | 7.2 |
| Hybrid, fine-tuned + cross-encoder rerank | 0.976 | 0.992 | 0.935 | 0.922 | 0.805 | 53.8 |

- Fine-tuned hybrid vs base hybrid: MRR@10 +0.027 [-0.015, +0.074], P@5 +0.053 [+0.011, +0.109].
- The pretrained cross-encoder (`ms-marco-MiniLM-L6-v2`, reranking the hybrid top 20) **lowers**
  MRR@10 on the fine-tuned hybrid by 0.029 [0.013, 0.058] and costs about 7x the query time (6.6x
  on the base hybrid, 7.5x on the fine-tuned one), so it is off by default (D26). It was trained for web question-answer relevance, not "same issue type".
- Rootline uses the fine-tuned model inside the hybrid retriever for D1: it ties dense-only on
  MRR@10 (-0.001 [-0.009, +0.006]) and has the higher macro MRR@10 (0.913 vs 0.898), at a cost in
  P@5 (-0.008 [-0.017, -0.002]; macro P@5 0.854 vs 0.897).
- Latency: mean wall-clock per query on the development laptop's CPU, queries timed one at a time,
  including query encoding, after one warm-up query per system; indicative only (the laptop was
  shared with other work). An earlier run (`m2_rerank_20261203T193918Z`) gave identical quality
  metrics.

## Limitations and biases

- **Derived labels.** Relevance comes from rule-mapped annotation tags (K5). The rules were written
  with every tag in view, test included, so they are used as ground truth only. Fine-tuning teaches
  the model these labels, including their mistakes.
- **A visible label artefact.** `no_start_or_shutdown` Recall@5 fell from 0.89 to 0.21 (19 dev
  queries). 11 of them are copies of one repeated entry saying that a cylinder needs to be changed
  because it failed, labelled no-start because its tag contains the word "failed"; its wording reads
  like `service_due`, and the M4 agent, retrieving with this model, answered `service_due` for all 11
  copies (`eval/results/ml/m4_calibration_maintnet_*`). The rules were not changed after seeing this
  (C1).
- **Few rare-type queries.** Several types have 1-16 dev queries, so per-type numbers are noisy;
  class-balanced batches oversample the 12-record `noise_smell_smoke` type, which can overfit it.
- **Near-duplicates.** Logbooks repeat the same entry for several cylinders; grouped splits keep
  exact repeats apart, but 699 of 1,234 test records have a near-duplicate in train
  (`docs/DATASETS.md`), so absolute scores overstate performance on genuinely new problems.
- **Selection on dev.** The reported fine-tuned numbers are those of the configuration that won on
  dev; expect lower numbers on test.
- **Narrow domain.** One operator's piston-aircraft logbook; no evidence about other fleets,
  turbine aircraft or industrial equipment.

## Licence and data use

The base model is Apache-2.0. MaintNet publishes no licence (K6) and the annotation is CC-BY-4.0, so
the fine-tuned weights are kept local for research use and are not redistributed. Cite MaintNet
(Akhbardeh et al., 2020), the annotation (Zenodo 17815628) and Sentence-BERT (Reimers and Gurevych,
2019) when using this work.
