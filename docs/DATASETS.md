# Datasets

Rootline's headline results come from four public real-world datasets (D1-D4). The synthetic
manufacturing set under `data/manuals/`, `data/incidents.json`, `data/catalog.json` and `eval/` is
kept for the end-to-end demo and as the adversarial set D5; it is synthetic and labelled as such
everywhere. `data/splits/` holds only ids and hashes of the real datasets.

| ID | Dataset | Used for | Ground truth | Licence |
|---|---|---|---|---|
| D1 | MaintNet aviation logbook + problem-type annotation | incident KB, retrieval and diagnosis eval, retriever fine-tuning | issue type (derived, see below) | MaintNet: none stated, attribution requested; annotation: CC-BY-4.0 |
| D2 | MaintIE | structured-extraction eval | gold entities and relations | MIT |
| D3 | Loghub HDFS_v1 | log-anomaly detector | session anomaly labels | Loghub: research or academic use only |
| D4 | FailureSensorIQ (single-correct MCQA) | failure-mode reasoning, calibrated abstention | correct option | Apache-2.0 |
| D5 | Synthetic adversarial cases (`eval/cases_*.json`) | prompt injection, insufficient evidence, conflicting docs | reviewed labels | synthetic, this repo |

Every number below is reproducible: dataset statistics are in each manifest's `source_stats`,
split statistics in its `splits`, `near_duplicates`, `purged` and `cross_direction_overlap` fields,
all written by `python -m rootline.datasets split` from the pinned raw files.

## How to get the data

```bash
make data          # download every pinned file into var/datasets/raw/, verify its SHA-256, run the checks
make data-check    # verify pins, rebuild every split in memory, compare with data/splits/, run leakage checks
```

Raw files are never committed (`var/` is git-ignored). A file whose SHA-256 differs from its pin is
rejected (renamed `*.rejected`) instead of used. Pins live in `rootline/datasets/registry.py`;
`tests/test_datasets.py` checks that this document lists the same hashes.

| Dataset | File | Pinned URL | SHA-256 |
|---|---|---|---|
| D1 | `maintnet_aviation_dataset_deidentified.csv` | https://people.rit.edu/fa3019/technical/data/maintnet_aviation_dataset_deidentified.csv | `a70daa27ba9c44a68617d69be1352be7fde003145ca142cbe0b7b51e197c6c3a` |
| D1 | `annotated_maintenance_logbook.csv` | https://zenodo.org/records/17815628/files/Annotated%20Maintenance%20logbook.csv?download=1 | `36f0611aa5a244b6be3000da460d4b4e48327a8692a50c1dd40126d659c5ab81` |
| D2 | `gold_release.json` | https://raw.githubusercontent.com/nlp-tlp/maintie/825e7710e4129598da997276a38b3cb40b200bc2/data/gold_release.json | `ef811cf4ffd0c90e6a13b1369e24e9d1d08f9a294d873ab4fb1a580096d7d6e0` |
| D2 | `silver_release.json` | https://raw.githubusercontent.com/nlp-tlp/maintie/825e7710e4129598da997276a38b3cb40b200bc2/data/silver_release.json | `af8f785e5c03fdaefeb9b94dad7d24cbd030c2fa4b53ee452069d035f4bf4877` |
| D2 | `scheme.json` | https://raw.githubusercontent.com/nlp-tlp/maintie/825e7710e4129598da997276a38b3cb40b200bc2/data/scheme.json | `0352bd240953829105d3017caf72dbf008e9c2ceee201add1ade22d818b582c0` |
| D3 | `HDFS_v1.zip` | https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1 | `04f919f2185821f23f045dca611a7586429bdabc601bd7b43f30005f8e289b01` |
| D4 | `all.jsonl` | https://huggingface.co/datasets/ibm-research/FailureSensorIQ/resolve/5f9a736201916597345285bb6e712e3b8f4f0cfe/failuresensoriq_standard/all.jsonl | `bdc032ab8d73d136372c9ae69276360eb3d85af4d8bfd72ac43bd40d05267898` |

The MaintNet site does not version its file, so D1 is pinned by hash only (downloaded 2026-12-03);
if the site changes the file, `make data` fails rather than silently using different data. The
HDFS_v1.zip MD5 matches the checksum Zenodo publishes (`76a24b4d9a6164d543fb275f89773260`).

### Pretrained models

Downloaded from the Hugging Face hub into its local cache (not into the repository), pinned to a
commit in `rootline/config.py`. Weights trained from them stay under the git-ignored `var/models/`.

| Model | Used for | Pinned revision | Licence |
|-------|----------|-----------------|---------|
| `sentence-transformers/all-MiniLM-L6-v2` | dense retrieval; base of the M1 fine-tuned retriever | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0 |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | M2 optional reranker | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 |

## Splits

Every dataset is split into train/dev/test with seed 0 by `python -m rootline.datasets split`.
`data/splits/<key>/` holds a `manifest.json` (method, ratios, source hashes, statistics, SHA-256 of
each split file) and one file per split. Split files contain record ids, a group hash and a content
fingerprint only - no dataset text - so they cannot leak content into the knowledge base, and most
leakage tests run without the raw data. The HDFS id lists (575k ids) are git-ignored, rebuilt by
`make data`, and pinned by their hashes in the committed manifest.

- **Time-based** where timestamps exist (D3), with a purge so no earlier split contains a line from
  a later period.
- **Group split** where records repeat (D1, D2, D4): records with the same group key always share a
  split. Groups are shuffled with `random.Random(0)` and test, then dev, are filled to their target
  size. Text is normalised by lower-casing, mapping digits to 0 and removing punctuation.

**Rules (C1, C2).** Thresholds, hyperparameters, prompts and calibration are chosen on train/dev
only. Dev and test ids never enter a knowledge base, an index or a training set: training and
indexing code must call `rootline.datasets.assert_train_only`, which raises on any dev/test or
unknown id.

**Leakage checks** (`tests/test_datasets.py`, `make data-check`):
- ids, group hashes and content fingerprints are disjoint across splits, and every split file matches
  its manifest hash (no raw data needed);
- a fresh build from the raw files reproduces the committed files byte for byte;
- no field of any dev or test record (MaintNet problem and action, MaintIE text, FailureSensorIQ
  question, HDFS block id) occurs in the knowledge-base sources under `data/` (every file type the
  ingestion reads, dotfiles excluded): as a whole line, JSON string or table cell of at least 3
  words, as a phrase of at least 4 words, or through a shared 8-word sequence. A field that is
  identical to a field of a train record (common for short actions such as "removed & replaced
  gasket") is not counted, because it may legitimately reach the KB through the train record;
- no normalised record text appears in more than one split;
- HDFS: no train (dev) session has a line logged at or after the first dev (test) session starts.

Each check is shown to fire on planted leaks (a test problem in a manual, as an incident symptom
and in a table cell, a dev action, a test question without its options, ten words of a test
question, a test work order, a test HDFS block id, overlapping ids/groups/fingerprints, an edited
split file) and to stay quiet on the real `data/`, on fields shared with train and on binary files.

**Near-duplicates.** Exact repeats are grouped, but maintenance text is formulaic, so dev/test
records can still have a similar train record. Each manifest records how many dev/test records have
a train record whose text has token-set Jaccard >= 0.8 (digits ignored; the group text for D1 and
D2, the question text for D4). These are distinct
records, not copies, and are kept; evaluations should also report results on the test records
without such a neighbour.

---

## D1. MaintNet aviation maintenance logbook

- **Source.** MaintNet (Akhbardeh, Desell, Zampieri), deidentified logbook of a general-aviation
  maintenance program (University of North Dakota aviation program), shared by MaintNet with
  permission: https://people.rit.edu/fa3019/MaintNet/data_aviation.html. Issue labels from
  "Annotated Maintenance Logbook", Zenodo record 17815628 (published 2025-12-04), a third-party
  annotation of the same records.
- **Licence.** MaintNet publishes no explicit licence; its pages ask users to acknowledge MaintNet
  and the resource owner. Used here for research only and not redistributed. The annotation is
  CC-BY-4.0.
- **Citation.** Akhbardeh, F., Desell, T., Zampieri, M. (2020). MaintNet: A Collaborative
  Open-Source Library for Predictive Maintenance Language Resources. COLING 2020: System
  Demonstrations, pp. 7-11. Akhbardeh, F., Desell, T., Zampieri, M. (2020). NLP Tools for
  Predictive Maintenance Records in MaintNet. AACL-IJCNLP 2020: System Demonstrations, pp. 26-32.
  Naghdipour, A. (2025). Annotated Maintenance Logbook [Data set]. Zenodo.
  https://doi.org/10.5281/zenodo.17815628
- **Size.** 6,169 records (2012-2017 per the source page); 3,591 distinct problem texts (trimmed);
  3,017 groups after normalisation.
- **Fields.** `IDENT` (record id), `PROBLEM`, `ACTION` (upper-case free text). From the annotation,
  joined on `IDENT`: `TAGEDPROBLEM` (problem-type tag; 339 distinct after trimming, upper-casing and
  collapsing spaces) and `PART`.
- **Ground truth.** The source has no issue-type labels, so the label is derived: the annotated
  problem-type tag is mapped onto 14 issue types plus `other` by ordered rules
  (`rootline/datasets/maintnet.py::ISSUE_RULES`, first match wins). The rules were written and
  reviewed against the tags of all 6,169 records - dev and test tags included - before any model or
  result existed; they are frozen and the split assignment does not use them. Because the tags are
  spans of the problem text, the rules and tags define ground truth only and must never be used as a
  predictor, baseline, feature or prompt text (enforced by a test). 5,870 records (95.2%) are
  labelled; the 299 untagged records keep `issue_type = None` and are excluded from label-based
  metrics.
- **Split.** Group split by normalised problem text, 70/10/20: train 4,317, dev 618, test 1,234.
  No time-based split is possible because the file has no dates.
- **Known biases and limitations.**
  - Labels come from one annotator and a rule mapping, not from expert validation as assumed in the
    original plan. They describe the reported symptom (leak, crack, loose ...), not a confirmed root
    cause.
  - Strong class imbalance: `leak` is 3,112 records (50.4%); four classes have fewer than 60. Dev is
    63% `leak` because a few large leak groups landed there. Report a majority-class baseline and
    macro-averaged metrics.
  - Upstream truncation: problems are cut at 60 characters (405 records hit the limit) and actions at
    55.
  - One fleet, one maintenance program, piston-engine general aviation: little variety in equipment.
  - Near-duplicates: 699 of 1,234 test records (and 421 of 618 dev) have a train record at Jaccard
    >= 0.8, e.g. the same leak on another cylinder.

## D2. MaintIE

- **Source.** https://github.com/nlp-tlp/maintie at commit `825e7710e4129598da997276a38b3cb40b200bc2`.
- **Licence.** MIT.
- **Citation.** Bikaun, T. K., French, T., Stewart, M., Liu, W., Hodkiewicz, M. (2024). MaintIE: A
  Fine-Grained Annotation Schema and Benchmark for Information Extraction from Maintenance Short
  Texts. LREC-COLING 2024, pp. 10939-10951. https://aclanthology.org/2024.lrec-main.954
- **Size.** Gold: 1,076 work-order texts, 3,397 entities, 2,341 relations, 155 entity types used; the
  scheme has 224 entity nodes of which 196 are leaf types. Silver: 7,000 texts (6,884 distinct once
  the `<id>` placeholder is removed), 22,122 entities and 15,200 relations over the 5 top-level
  classes.
- **Fields.** `text`, `tokens` (most texts start with an `<id>` placeholder, removed from `text`),
  `entities` (token span + hierarchical type such as `PhysicalObject/SensingObject/...`),
  `relations` (head/tail entity index + type: contains, hasPart, hasParticipant/hasAgent,
  hasParticipant/hasPatient, hasProperty, isA).
- **Ground truth.** Gold entities and relations (multi-annotator). Silver annotations are
  model-produced and reviewed by one domain expert, so they are used for training only.
- **Split.** Gold: group split by normalised text, 60/20/20: train 646 gold, dev 215, test 215.
  Silver: train only; 24 silver texts equal to a gold dev/test text are excluded, leaving 6,976.
  Train total 7,622.
- **Known biases and limitations.** Very short texts (4.99 words on average in gold, without the
  placeholder) with frequent abbreviations and misspellings. 24 of 215 test texts have a
  near-duplicate in train. The MaintIE experiments use datasets built by their own
  `create_datasets.py`, so numbers here are not directly comparable with the paper.

## D3. Loghub HDFS_v1

- **Source.** Loghub (https://github.com/logpai/loghub), file `HDFS_v1.zip` from Zenodo record
  8196385 (DOI 10.5281/zenodo.8196385).
- **Licence.** The Loghub repository licence: freely available for research or academic work only;
  any use or distribution must refer to https://github.com/logpai/loghub and cite the Loghub paper.
  The Zenodo record is tagged CC-BY-4.0; Rootline follows the stricter repository licence, uses the
  data for research only and redistributes nothing from it.
- **Citation.** Xu, W., Huang, L., Fox, A., Patterson, D., Jordan, M. (2009). Detecting Large-Scale
  System Problems by Mining Console Logs. SOSP 2009. Zhu, J., He, S., He, P., Liu, J., Lyu, M. R.
  (2023). Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. ISSRE 2023.
- **Size.** `HDFS.log`: 11,175,629 lines (1,577,982,906 bytes) from 2008-11-09 20:35:18 to
  2008-11-11 11:16:28 (about 38.7 hours). 575,061 block sessions, 16,838 labelled anomalous (2.93%).
- **Fields.** Raw log lines (`yyMMdd HHmmss pid level component: message`); `anomaly_label.csv`
  (`BlockId`, `Label` = Normal/Anomaly). A session is every line mentioning one block id.
- **Ground truth.** Session labels from the dataset authors ("manually labeled through
  handcrafted rules", per the Loghub README).
- **Split.** Sessions ordered by first timestamp (ties by block id) and cut 70/10/20; dev starts at
  2008-11-11 06:00:46 and test at 07:42:33. Then a purge: a train session with any line at or after
  the dev start, or a dev session with any line at or after the test start, is dropped (45,407 train
  and 29,023 dev sessions, listed in `purged.txt`). Kept: train 357,136 (3.27% anomalous), dev
  28,483 (2.24%), test 115,012 (1.46%).
- **Known biases and limitations.**
  - Generated in a private cloud running benchmark workloads over about 38.7 hours, not production or
    industrial equipment.
  - The anomaly rate drifts over time (train 3.27%, dev 2.24%, test 1.46%), so a time split is
    harder than the random splits common in the literature, and precision on test is more sensitive
    to false positives.
  - The purge removes long-running sessions from train and dev but not from test (purged dev
    sessions are 4.84% anomalous), so train and dev under-represent long sessions.
  - Labels are per block, not per line. The zip's `preprocessed/HDFS.log_templates.csv` was mined
    from the whole log, test period included; it is not extracted or used, and templates are learned
    from train sessions only.

## D4. FailureSensorIQ

- **Source.** https://huggingface.co/datasets/ibm-research/FailureSensorIQ at revision
  `5f9a736201916597345285bb6e712e3b8f4f0cfe`, config `single_true_multi_choice_qa`
  (`failuresensoriq_standard/all.jsonl`).
- **Licence.** Apache-2.0.
- **Citation.** Constantinides, C., Patel, D., Lin, S., Guerrero, C., Patil, S. D., Kalagnanam, J.
  (2025). FailureSensorIQ: A Multi-Choice QA Dataset for Understanding Sensor Relationships and
  Failure Modes. NeurIPS 2025 Datasets and Benchmarks Track. https://arxiv.org/abs/2506.03278
- **Size.** 2,667 single-correct questions over 10 assets (power transformer 544 ... pump 152);
  1,879 distinct question texts about 227 subjects. Options per question: 5 (1,525), 4 (389), 3
  (266), 2 (487).
- **Fields.** `id`, `question`, `options`, `option_ids`, `correct` (one true), `asset_name`,
  `relevancy` (relevant/irrelevant sensors for a failure mode, or failure modes for a sensor),
  `question_type` (`mcp1_positive` 923, `mcp1_negative` 1,744).
- **Ground truth.** The single correct option, generated by the authors from ISO standards.
- **Split.** Group split by (asset, subject), 60/20/20: train 1,598, dev 537, test 532. The subject
  is the failure mode or sensor a question asks about, found by matching the asset's option
  vocabulary of the other question kind; every question resolves to exactly one subject, so all
  paraphrases of a question share a split.
- **Known biases and limitations.**
  - Facts cross directions: 308 of 532 test questions (57.9%; dev 321 of 537) have an answer fact
    (asset, failure mode, sensor, relevant or not) that is also the answer of a train question asked
    the other way round. Removing that would require splitting by whole asset (power transformer
    alone is 20% of the data). A knowledge base built from train answers therefore holds the answer
    fact for those questions, so every result that uses one is also reported on the other questions
    (the "novel" subset), where the knowledge base cannot hold the answer.
  - Template-generated wording: all questions follow a few dozen wording templates, so 425 of 532
    test questions (and 460 of 537 dev) have a train question at Jaccard >= 0.8 on the question text,
    although about a different subject.
  - Ground truth reflects ISO documents rather than field data; 2-option questions have a 50% chance
    baseline.
