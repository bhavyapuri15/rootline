# Rootline explained (interview notes)

Plain-English notes on every part of Rootline and why it is built that way, then 25 likely interview
questions with answers grounded in this repository. Every number is copied from a logged run in
`eval/results/` (the run is named next to it or in docs/EVALUATION.md); brackets are 95% bootstrap
intervals.

## The one-minute pitch

Rootline helps a maintenance engineer find the cause of a fault. You give it the machine, error code,
symptoms and log lines. It searches manuals and past incidents, suggests ranked causes, and cites the
evidence for each. It checks its own citations, retries when they don't hold up, and says "I don't
know" when its confidence is low. A reviewer approves, edits or rejects every report, and only approved
resolutions become evidence for future diagnoses. It never sends anything to a machine.

What makes it more than a chatbot over documents:
1. **Real data.** It is measured on four public datasets (aviation maintenance logs, industrial work
   orders, Hadoop system logs, failure-mode questions) plus a synthetic adversarial set.
2. **Trained parts.** A fine-tuned retriever, a log-anomaly detector and a calibrator, each trained on
   train splits and chosen on dev.
3. **System design.** Containers, Postgres with vector search, a job queue, a durable human-approval
   step, tracing and metrics, auth and CI.
4. **Honest evaluation.** Baselines, ablations, held-out test splits, confidence intervals, cost and
   latency, and a written list of where it does not win.

## Components, simply

### Data (D1-D5)
- **D1 MaintNet:** real aviation maintenance logbook entries ("cyl 3 leaking oil"). Labels are issue
  types (leak, electrical, ...) derived from a public annotation by fixed rules. Used as the incident
  knowledge base and to test retrieval and diagnosis. Labels describe symptoms, not root causes.
- **D2 MaintIE:** industrial work orders with gold entities ("pump", "leaking") and relations. Used
  to test the structured-extraction step.
- **D3 Loghub HDFS_v1:** Hadoop log sessions labelled normal or anomalous. Used to train and test the
  log-anomaly detector. Research and academic use only.
- **D4 FailureSensorIQ:** multiple-choice questions like "which sensor is relevant to this failure
  mode of this asset?". Used to test reasoning and calibrated abstention.
- **D5 synthetic adversarial cases:** prompt injections, too-little evidence, conflicting documents,
  run against a synthetic knowledge base of manuals and incidents.
- **Splits:** fixed seeds; time-based for logs (train on the past, test on the future, with a purge
  so no session straddles the boundary); grouped where text repeats, so a copy of a test record is
  never in train. Only train data goes into any index or training set, and tests enforce it.

### Retrieval
- **BM25:** classic keyword ranking (rare words count more). Stored as an inverted index in Postgres.
- **Dense (vector) search:** a small sentence-embedding model (MiniLM) turns text into vectors;
  similar meaning means nearby vectors. pgvector stores them with an HNSW index (a graph that finds
  near neighbours fast, approximately).
- **Hybrid with reciprocal rank fusion (RRF):** run both, then score each document by
  sum of 1/(60 + rank) over the lists. It needs no score calibration between the two methods, and a
  document near the top of either list rises.
- **M1, fine-tuned retriever:** MiniLM fine-tuned on D1 train pairs (two records with the same issue
  type are a positive pair) with MultipleNegativesRankingLoss: in each batch, the other records act
  as negatives. Batches hold one pair per issue type so a "negative" is never secretly a positive.
- **M2, reranker:** a cross-encoder reads the query and each candidate together and re-scores the top
  20. More accurate in general, slower, and here trained for a different notion of relevance, so it
  is optional and off by default.

### Agent
- **LangGraph state machine:** the agent is a fixed graph of steps, not an open-ended loop:
  parse the incident → check for missing info (ask follow-up questions) → retrieve → analyze logs (if
  any) → draft a diagnosis → verify → retry (at most twice, with a rewritten query) → calibrate →
  report or abstain → wait for approval. Bounded means it always terminates and every path is testable.
- **Verification:** deterministic first (every cited ID must be something that was actually
  retrieved; generated text with instruction-like content is dropped), then a support check of each
  claim against its cited text.
- **Human approval with interrupt:** the graph pauses at `await_approval`. Its state is saved in
  Postgres by the LangGraph checkpointer, so the run can resume after the reviewer decides, even if
  the API restarted in between.
- **analyze_logs (M3):** a read-only tool. Log lines are parsed into templates with Drain3 (log lines
  with the variable parts masked), counted per session, and scored by a logistic regression (LightGBM
  is the alternative). It returns a score and the anomalous templates, never raw log text, so text
  inside a log cannot reach the prompt through it.
- **Task agent (D1, D4):** the same pattern for the real datasets: retrieve → answer citing evidence
  IDs → verify → widen and retry → 3 extra samples at temperature 0.7 → calibrate → answer or abstain.

### Calibration and abstention (M4)
- **Signals:** verification pass rate (share of cited evidence that supports the answer), retrieval
  margin (how much the best evidence beats the second best) and self-consistency (do 3 extra samples
  agree with the answer).
- **Calibrator:** a logistic regression trained on dev that turns those signals into P(correct).
  Rootline answers when P(correct) ≥ 0.5 and abstains otherwise (fixed in advance, not tuned).
- **ECE (expected calibration error):** sort answers into 10 confidence bins; in each bin compare the
  average confidence with the actual accuracy; ECE is the weighted average gap. 0 means "when it says
  80%, it is right 80% of the time".
- **Risk–coverage curve:** answer only the most confident X% of questions and plot accuracy against
  X. A useful confidence makes accuracy rise as coverage falls.

### Model gateway
One client for every model call: a deadline, retries with exponential backoff, a Redis cache keyed by
the hash of the full request (model, digest, prompts, decoding settings), and token and cost
accounting per run. The default model is Qwen2.5-3B-Instruct served locally by Ollama through an
OpenAI-compatible API, so the provider can be swapped by configuration.

### Storage, jobs and services
- **Postgres 16 + pgvector:** one store for incidents, reports, reviewer feedback, users, the audit
  log, agent checkpoints and the knowledge index (vectors, BM25 tables, full text). One store means
  approving a report, adding the incident and writing the audit entry happen together.
- **Redis + RQ worker:** long jobs (ingest a corpus, rebuild indexes, train, evaluate) run in a
  separate worker process so the API stays responsive. Jobs are stored as JSON, not pickles.
- **API:** FastAPI under `/api/v1`, OpenAPI schema, JWT sign-in with `engineer` and `reviewer` roles,
  upload type and size checks, rate limits, server-sent events for live progress.
- **Web client:** React + TypeScript with a client generated from the OpenAPI schema; pages for
  Diagnose, Knowledge base, Run trace and Evaluation; a prototype banner on every page.
- **Observability:** JSON logs with run ids, an OpenTelemetry span per agent node and tool call
  (Jaeger), Prometheus metrics for latency, tokens, cost and abstention rate.
- **CI:** GitHub Actions runs lint, types, tests, the web checks and an eval regression gate (a fixed
  dev subset whose metrics must stay above thresholds in `eval/thresholds.json`).

### Safety
- Retrieved text, uploads and logs are **untrusted data**: wrapped in nonce-tagged blocks, with
  instruction-like lines removed, and never followed as instructions.
- The agent has no tool that writes to the knowledge base or touches a machine. Its output is
  SUGGESTED or ABSTAINED; only a person can confirm.
- Suggested and confirmed causes are separate fields, and every write has provenance and an audit
  entry.

### Evaluation method
- Test splits are read only by the evaluation suites; every threshold, prompt and model choice comes
  from train and dev.
- 95% percentile bootstrap intervals (1,000 resamples of split groups, so near-duplicate records are
  not counted as independent); differences between systems use a paired bootstrap (the same
  resampled items for both).
- Systems compared: model alone, vector RAG, hybrid RAG, full agent; ablations: base vs fine-tuned
  retriever, with vs without reranker, with vs without verification, with vs without calibration.

## 25 interview questions

Run names: D1 diagnosis `diagnosis_test_20261206T195722Z`, D4 `failure_test_20261206T234027Z`, D1 retrieval `retrieval_test_20261207T004818Z`, D3 `logs_test_20261204T232004Z`, D2
`extraction_test_20261204T064054Z`, D5 `safety_test_20261206T234042Z`, systems `systems_test_20261207T005402Z` (all in `eval/results/`).

**1. What problem does Rootline solve, and for whom?**
Maintenance engineers diagnosing a fault from an error code, symptoms and logs. Rootline retrieves
manual sections and past incidents, suggests ranked causes with citations, and abstains when unsure;
a reviewer approves every result. It is decision support, never control: it has no way to act on a
machine.

**2. Why build an agent instead of a single RAG call?**
A single call cannot check itself. The agent verifies that every cited ID was retrieved and supports
the claim, retries with wider retrieval when it does not, and turns its own signals into a calibrated
confidence so it can abstain. The honest result: on D1 the agent's accuracy equals one-pass vector
RAG (+0.000 [-0.009, +0.010]); what it adds there is a confidence that ranks its errors. On D4 verify-and-retry
is the clearest gain over the same retrieval without it (+0.070 [+0.027, +0.115] accuracy).

**3. Does retrieval actually help compared with the model alone?**
Yes on both real tasks. D1 issue type: 0.837 → 0.967 (+0.130 [+0.074, +0.184]). D4 failure reasoning:
0.532 → 0.686 (+0.154 [+0.072, +0.228]). The D4 gain comes from questions whose answer fact is stated in
train; on novel questions the model alone scores 0.517 and the agent 0.460.

**4. What is calibration, and why does Rootline need it?**
A model is calibrated when its confidence matches how often it is right: of answers given at 0.8, 80%
should be correct. Rootline needs it to decide when to abstain. Raw self-consistency (do 3 samples
agree) is badly calibrated on D4: ECE 0.262. The calibrator fitted on dev brings it to
0.033 (-0.229 [-0.277, -0.139]).

**5. How do you compute ECE, and what are its weaknesses?**
Put answers into 10 equal-width confidence bins; for each bin take |accuracy − mean confidence|,
weight by the bin's share of answers, and sum. Weaknesses: it depends on the binning, it is noisy on
small samples (hence the bootstrap interval over 500 questions), and a model that always says the
base rate gets a low ECE while being useless for ranking. So I also report AUROC (0.870 on D4)
and the risk–coverage curve.

**6. What is a risk–coverage curve, and what did you measure?**
Answer only the most confident X% of questions and measure accuracy on those. On D4 the calibrated
agent's accuracy rises from 0.686 at full coverage to 0.780 at 80% and 0.897 at
60%; against raw self-consistency the gain at 60% is +0.172 [+0.121, +0.215]. With the fixed rule
"abstain below P(correct) 0.5" it answers 49.0% [43.1%, 55.2%] of questions with accuracy 0.988 [0.971, 1.000].

**7. Why a logistic-regression calibrator rather than temperature or isotonic scaling?**
There is no single logit to scale: the confidence combines three signals (verification pass rate,
retrieval margin, self-consistency). Logistic regression on standardised signals is monotone, has
four parameters, and suits a dev set of a few hundred items; isotonic regression would overfit that.
Reported dev numbers are cross-fitted over 5 folds of split groups, so no group is fitted and scored
by the same model.

**8. How did you choose the abstention threshold?**
I didn't tune it: 0.5 was fixed in advance as the point where answering is more likely right than
wrong, with equal cost for a wrong answer and an abstention (D32). Selective accuracy at fixed
coverages is also reported, so another operating point can be read off without re-running.

**9. On D1 the three samples always agreed. What does that tell you?**
That self-consistency alone carries no information there (AUROC 0.500: a constant). The calibrator
still separates errors (AUROC 0.946) using verification and retrieval margin, and at 80%
coverage accuracy is 1.000 [1.000, 1.000]. But most D1 errors still get a confidence above 0.5, because
they cite precedents that share the wrong label (failure analysis, error 1).

**10. How did you fine-tune the retriever?**
`all-MiniLM-L6-v2` with MultipleNegativesRankingLoss on D1 train pairs: two records with the same
issue type from different split groups are a positive pair; the other pairs in the batch are
negatives. Each batch holds one pair per issue type so an in-batch negative is never really a
positive (half of train is `leak`). Learning rate and epochs were chosen on dev MRR@10.

**11. What did fine-tuning buy?**
On 1,156 D1 test queries, fine-tuned hybrid vs base hybrid: MRR@10 0.921 → 0.969
(+0.049 [+0.029, +0.081]), P@5 +0.075 [+0.050, +0.118]. Downstream, the agent with the base embedder is less accurate
(+0.040 [+0.015, +0.081] for the fine-tuned agent) and makes more unsupported claims.

**12. Why hybrid retrieval with reciprocal rank fusion?**
Keywords catch exact part names and codes; embeddings catch paraphrases. RRF adds 1/(60 + rank)
from each list, so it needs no score normalisation between BM25 and cosine similarity. On D1 test
the fine-tuned hybrid beats BM25 on MRR@10 by +0.069 [+0.043, +0.111].

**13. The cross-encoder reranker made results worse. Why keep it?**
On D1 it lowers MRR@10 of the fine-tuned hybrid by 0.032 [0.016, 0.057] and costs many times the query time,
because it was trained for web question–answer relevance, not "same issue type". It stays as an
optional stage and an ablation. On D4 it scored higher than the agent (-0.036 [-0.075, +0.004] for the
agent, interval includes 0), but I did not switch it on after seeing test; choosing it per dataset on
dev is the next step.

**14. How did you prevent test leakage?**
Fixed-seed splits, grouped where text repeats (so a copy of a test record is never in train),
time-based with a purge for logs. Indexes, training sets and few-shot pools are built from train
only, checked against the split ids at load time, and the leakage tests run in CI. Every threshold,
prompt and model choice was made on dev; the test split is read only by the evaluation suites, and
a test checks that no suite calls a fit or threshold function.

**15. Why bootstrap intervals, and why resample groups?**
They give an uncertainty for any metric (F1, ECE, selective accuracy) without distributional
assumptions. I resample split groups, not records, because near-duplicate logbook entries are not
independent; resampling them separately would make intervals too narrow. Differences use a paired
bootstrap (the same resampled items for both systems), which removes item difficulty from the
comparison.

**16. Where does your agent not beat a baseline?**
D1: it ties one-pass vector RAG. D4: no measurable gain over vector RAG (+0.038 [-0.014, +0.090]), and on novel
questions the model alone is ahead on the point estimate. D2: the dictionary baseline beats few-shot
extraction on entities. D5: no model-based system abstains when it should. D3: LightGBM adds nothing
over logistic regression. All of these are written up in docs/EVALUATION.md.

**17. How does the log-anomaly detector work, and how good is it?**
Drain3 turns log lines into templates (variable parts masked); each HDFS session becomes a vector of
template counts; logistic regression scores it, threshold chosen on dev. On 115,012 test sessions
(1,680 anomalous): F1 0.996 [0.994, 0.998], precision 1.000, 12 missed anomalies, all long sessions. It is
reliable for HDFS-style block logs and says so when the format is different.

**18. How do you handle prompt injection?**
All retrieved text, uploads and logs are untrusted data: wrapped in nonce-tagged blocks the model is
told never to obey, with instruction-like lines removed; generated causes containing instructions
are dropped by verification; the log tool returns template text, never raw lines; and the agent has
no write or machine tool to abuse. On D5 the agent resisted all 4 scored injection cases (hybrid RAG
3 of 4); with 4 cases the interval is wide.

**19. Why does the model-based agent never abstain on the synthetic D5 cases?**
Its support check asks the same 3B model whether a chunk supports the cause, and a manual that lists
several possible causes always "supports" each one. The deterministic offline components compare
observations with each cause's indicators and abstain correctly (abstention recall 0.86). The fix is
a sufficiency check of that kind, developed on dev cases.

**20. How does human approval survive a restart?**
The graph pauses in `await_approval` with a LangGraph `interrupt`; the Postgres checkpointer stores
the state. When a reviewer approves, the service commits the review (report status, feedback,
trusted incident, audit entries in one transaction), then resumes the run by id. A test kills the
service between pause and approval and resumes from a fresh process.

**21. Why one Postgres instead of a vector database?**
One store keeps the review, the new trusted incident, its index entries and the audit log
consistent, and also holds the agent checkpoints. pgvector with HNSW is fast enough for these corpus
sizes. BM25 lives in Postgres tables so the lexical ranking equals the one measured in earlier phases
(Postgres' own text rank has no IDF).

**22. What surprised you when moving to Postgres?**
Two things. HNSW is approximate: on D1 test its top 10 equals an exact scan on 1,154 of 1,156 queries
with the base embedder (1,151 with the fine-tuned one), which moves a few scores but no
conclusion. And BM25 ties depended on the query plan: float sums over query terms were added in
plan order, so duplicate records tied differently between runs. I found it in a behaviour check and
fixed it with an ordered sum plus a test.

**23. How do you know the final Dockerised system still gives the reported results?**
Each suite whose code changed (retrieval, safety, diagnosis and failure reasoning) was re-run in full
inside the worker container with fresh model calls and compared item by item with the earlier run;
logs, unchanged but cheap and model-free, was re-run in full too. Extraction, whose code did not change, was run twice on a stratified subsample of 60
work orders and matched item for item. All 244 metrics compared (retrieval 65, D1 diagnosis 48, D4 60, safety 64, logs 7) fell inside the earlier 95% intervals. With fresh model calls the D1 agent gave the same answer on all 300 items, and every item that did change had retrieved different evidence from the rebuilt HNSW index, which is approximate.

**24. What does it cost and how fast is it?**
With the local 3B model the cost is 0 USD; tokens are logged so a hosted price can be applied. On D1
the agent takes 8.90 s per item against 2.86 s for vector RAG, mostly the 3 extra
samples that exist only for confidence; on D4 8.21 s with 5.16 model calls per
question. The gateway caches responses by request hash, so repeated requests are free.

**25. What would you do next?**
A sufficiency check so the diagnosis agent abstains on D5; fit a calibrator for it once there are
enough reviewed dev cases; choose the reranker per dataset on D4 dev; combine dictionary entities
with model relations for extraction; show only facts with the polarity a D4 question asks for;
and measure a larger model, since every number here is for a 3B model on a laptop.
