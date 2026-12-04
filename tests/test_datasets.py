"""Real-world datasets D1-D4: pins, deterministic splits and leakage (C2).

The first group runs on the committed split files only. The second group needs the raw data
(`make data`) and fails, rather than skips, when it is missing.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

import pytest

from rootline.config import DATA_DIR, ROOT
from rootline.datasets import DatasetLeakageError, assert_train_only, held_out_ids
from rootline.datasets.build import BUILDERS, check_split, verify_file
from rootline.datasets.leakage import split_problems, text_problems
from rootline.datasets.maintnet import ISSUE_TYPES, issue_type
from rootline.datasets.registry import SOURCES
from rootline.datasets.splits import (
    SPLITS,
    SPLITS_DIR,
    Record,
    group_split,
    load_manifest,
    normalise,
    read_split_ids,
    read_split_rows,
    time_split,
)

CSV_KEYS = ("maintnet", "maintie", "failuresensoriq")
ALL_KEYS = (*CSV_KEYS, "hdfs_v1")


# --- split algorithms ---------------------------------------------------------------------------

def _records(n_groups: int = 200) -> list[Record]:
    return [Record(id=f"r{g}-{i}", group_key=f"g{g}", content=f"text {g} {i}") for g in range(n_groups)
            for i in range(1 + g % 4)]


def test_group_split_keeps_groups_together_and_is_deterministic():
    recs = _records()
    a = group_split(recs, (0.7, 0.1, 0.2))
    assert a == group_split(recs, (0.7, 0.1, 0.2))
    assert a != group_split(recs, (0.7, 0.1, 0.2), seed=1)
    by_group: dict[str, set[str]] = {}
    for r in recs:
        by_group.setdefault(r.group_key, set()).add(a[r.id])
    assert all(len(s) == 1 for s in by_group.values())
    share = {s: sum(v == s for v in a.values()) / len(recs) for s in SPLITS}
    assert abs(share["test"] - 0.2) < 0.03 and abs(share["dev"] - 0.1) < 0.03


def test_time_split_is_chronological():
    recs = [Record(id=f"b{i}", group_key=f"b{i}", content="", order_key=(i * 7919) % 1000) for i in range(1000)]
    a = time_split(recs, (0.7, 0.1, 0.2))
    latest = {s: max(r.order_key for r in recs if a[r.id] == s) for s in SPLITS}
    earliest = {s: min(r.order_key for r in recs if a[r.id] == s) for s in SPLITS}
    assert latest["train"] < earliest["dev"] and latest["dev"] < earliest["test"]
    assert [sum(v == s for v in a.values()) for s in SPLITS] == [700, 100, 200]


def test_normalise_groups_repeats_that_differ_only_in_numbers_and_punctuation():
    assert normalise("#2 INTAKE IS LEAKING.") == normalise("#3 intake is leaking")
    assert normalise("ROCKER COVER") != normalise("ROCKER BOX COVER")


def test_issue_type_rules():
    assert issue_type("LEAKING") == "leak"
    assert issue_type("COMPRESSION PROBLEM, LEAKING") == "compression"   # first rule wins
    assert issue_type("RUN ROUGH & VIBRATING") == "rough_running"
    assert issue_type("NEED TO BE SECURED") == "loose_or_unsecured"
    assert issue_type("WOULDN'T START") == "no_start_or_shutdown"
    assert issue_type("COMPRESSOR ROTOR 1") == "other"                   # not "PRESS"
    assert issue_type("HIGH OIL PRESS") == "abnormal_indication"
    assert issue_type("NO THREADS SHOWING") == "installation_error"       # not "READS"
    assert issue_type("DROP OUT OF STANDARDS") == "service_due"
    assert issue_type("NOT HITTING FULL RICH") == "rough_running"
    assert issue_type("POWER LOOSE ,  ROUGH VIBRA") == "rough_running"
    assert issue_type(None) is None and issue_type("  ") is None
    assert len(set(ISSUE_TYPES)) == len(ISSUE_TYPES)


# --- committed split files ----------------------------------------------------------------------

@pytest.mark.parametrize("key", CSV_KEYS)
def test_committed_splits_are_disjoint(key):
    assert split_problems(key) == []


@pytest.mark.parametrize("key", ALL_KEYS)
def test_manifest_counts_and_pins(key):
    m = load_manifest(key)
    assert m["dataset"] == SOURCES[key].dataset and m["seed"] == 0
    assert sum(m["splits"][s]["records"] for s in SPLITS) == m["records"]
    assert m["source_files"] == {f.name: f.sha256 for f in SOURCES[key].files}
    for s in SPLITS:
        if key == "maintie":       # ratios apply to gold; silver only adds to train
            share = sum(c for lab, c in m["splits"][s]["labels"].items() if lab != "silver") / m["gold_records"]
        elif key == "hdfs_v1":     # ratios apply before the purge (checked separately)
            purged = m["purged"].get(s, {"sessions": 0})["sessions"]
            share = (m["splits"][s]["records"] + purged) / m["labelled_sessions"]
        else:
            share = m["splits"][s]["records"] / m["records"]
        assert abs(share - m["ratios"][s]) < 0.03, (key, s, share)


def test_eval_sample_sizes_fit_their_test_splits():
    # spec section 5: diagnosis uses a fixed 300-record D1 test sample, failure reasoning 500 D4 questions
    assert load_manifest("maintnet")["splits"]["test"]["records"] >= 300
    assert load_manifest("failuresensoriq")["splits"]["test"]["records"] >= 500


@pytest.mark.parametrize("key", CSV_KEYS)
def test_split_files_hold_ids_and_hashes_only(key):
    for s in SPLITS:
        path = SPLITS_DIR / key / f"{s}.csv"
        with path.open(newline="") as fh:
            reader = csv.reader(fh)
            assert next(reader) == ["id", "group", "fingerprint"]
            for row in reader:
                assert re.fullmatch(r"[\w-]+", row[0]) and re.fullmatch(r"[0-9a-f]{12}", row[1])
                assert re.fullmatch(r"[0-9a-f]{16}", row[2])


def test_hdfs_id_lists_are_not_committed():
    ignored = (ROOT / ".gitignore").read_text()
    assert "data/splits/hdfs_v1/*.txt" in ignored
    assert set(load_manifest("hdfs_v1")["files"]) == {"train.txt", "dev.txt", "test.txt", "purged.txt"}


def test_hdfs_purge_keeps_earlier_splits_in_the_past():
    m = load_manifest("hdfs_v1")
    rng, starts = m["kept_time_range"], m["split_starts"]
    assert rng["train"][1] < starts["dev"] and rng["dev"][1] < starts["test"]
    kept = sum(m["splits"][s]["records"] for s in SPLITS)
    assert kept + sum(v["sessions"] for v in m["purged"].values()) == m["labelled_sessions"]


def test_issue_rules_are_ground_truth_only():
    """The rules saw every tag, test included (C1): nothing outside rootline/datasets may use them,
    or the annotated tags, to predict, score as a baseline, build features or write prompts."""
    offenders = []
    ui = [p for p in (ROOT / "web" / "src").rglob("*.ts*") if p.name != "schema.d.ts"]   # the web client
    assert ui
    for path in [p for d in ("rootline", "eval", "scripts") for p in (ROOT / d).rglob("*.py")] + ui:
        if (ROOT / "rootline" / "datasets") in path.parents:
            continue
        text = path.read_text(encoding="utf-8")
        for name in ("ISSUE_RULES", "issue_type(", "problem_tag", "TAGEDPROBLEM", "datasets.maintnet import"):
            if name in text:
                offenders.append(f"{path.relative_to(ROOT)}: {name}")
    assert offenders == []


def test_maintie_silver_is_train_only():
    m = load_manifest("maintie")
    held = held_out_ids("maintie")
    assert not any(i.startswith("silver-") for i in held)
    assert m["silver_records"] + len(m["excluded_silver"]) == 7000
    assert not set(m["excluded_silver"]) & set(read_split_ids("maintie", "train"))


def test_assert_train_only_guard():
    train = read_split_ids("maintnet", "train")
    assert_train_only("maintnet", train[:50])
    with pytest.raises(DatasetLeakageError, match="dev/test"):
        assert_train_only("maintnet", [*train[:5], read_split_ids("maintnet", "test")[0]])
    with pytest.raises(DatasetLeakageError, match="dev/test"):
        assert_train_only("failuresensoriq", read_split_ids("failuresensoriq", "dev")[:1])
    with pytest.raises(DatasetLeakageError, match="unknown"):
        assert_train_only("maintnet", ["not-an-id"])


def _copy_splits(key: str, tmp_path: Path) -> Path:
    shutil.copytree(SPLITS_DIR / key, tmp_path / key)
    return tmp_path


def _rewrite(root: Path, key: str, split: str, rows: list[dict[str, str]]) -> None:
    import hashlib

    path = root / key / f"{split}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "group", "fingerprint"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    m = json.loads((root / key / "manifest.json").read_text())
    m["files"][f"{split}.csv"] = hashlib.sha256(path.read_bytes()).hexdigest()
    m["splits"][split]["records"] = len(rows)
    (root / key / "manifest.json").write_text(json.dumps(m))


@pytest.mark.parametrize("column", ["id", "group", "fingerprint"])
def test_leakage_check_catches_planted_overlap(tmp_path, column):
    root = _copy_splits("maintnet", tmp_path)
    train = read_split_rows("maintnet", "train", root)
    test = read_split_rows("maintnet", "test", root)
    planted = {"id": "planted", "group": "000000000000", "fingerprint": "0000000000000000"}
    planted[column] = train[0][column]
    _rewrite(root, "maintnet", "test", [*test, planted])
    problems = split_problems("maintnet", root)
    assert any(f"{column} {train[0][column]} in both train and test" in p for p in problems)


def test_leakage_check_catches_edited_split_file(tmp_path):
    root = _copy_splits("failuresensoriq", tmp_path)
    path = root / "failuresensoriq" / "test.csv"
    path.write_text(path.read_text() + "999999,aaaaaaaaaaaa,bbbbbbbbbbbbbbbb\n")
    assert split_problems("failuresensoriq", root) == ["failuresensoriq: test.csv does not match its manifest hash"]


def test_knowledge_base_loader_ignores_split_files():
    from rootline.retrieval import load_knowledge_base

    assert (DATA_DIR / "splits").is_dir()
    sources = {c.source for c in load_knowledge_base()}
    assert not any("splits" in s for s in sources)


def test_registry_pins_every_file():
    for src in SOURCES.values():
        assert src.licence and src.citation and src.version
        for f in src.files:
            assert re.fullmatch(r"[0-9a-f]{64}", f.sha256) and f.size > 0
            assert f.url.startswith("https://")
    assert "825e7710e4129598da997276a38b3cb40b200bc2" in SOURCES["maintie"].files[0].url
    assert "/resolve/5f9a736201916597345285bb6e712e3b8f4f0cfe/" in SOURCES["failuresensoriq"].files[0].url
    assert "/records/8196385/" in SOURCES["hdfs_v1"].files[0].url


def test_datasheets_match_registry():
    doc = (ROOT / "docs" / "DATASETS.md").read_text()
    for src in SOURCES.values():
        assert f"## {src.dataset}" in doc, src.key
        for f in src.files:
            assert f.sha256 in doc, f.name
        m = load_manifest(src.key)
        for s in SPLITS:
            assert f"{m['splits'][s]['records']:,}" in doc, (src.key, s)


def test_readme_states_loghub_research_use():
    readme = (ROOT / "README.md").read_text().lower()
    assert "loghub" in readme and "research" in readme and "academic" in readme


# --- needs the raw data (`make data`) -------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_data():
    missing = [f"{s.key}/{f.name}" for s in SOURCES.values() for f in s.files if not (s.raw_dir / f.name).exists()]
    if missing:
        pytest.fail(f"raw datasets missing ({', '.join(missing)}): run `make data`")
    for src in SOURCES.values():
        for f in src.files:
            verify_file(src, f)


@pytest.mark.parametrize("key", ALL_KEYS)
def test_splits_rebuild_identically_from_raw_data(raw_data, key):
    assert check_split(key, BUILDERS[key]()) == []


def test_hdfs_split_files_are_disjoint(raw_data):
    assert check_split("hdfs_v1", BUILDERS["hdfs_v1"]()) == []   # writes the git-ignored id lists if missing
    assert split_problems("hdfs_v1") == []


@pytest.mark.parametrize("key", ALL_KEYS)
def test_no_test_text_in_knowledge_base_or_other_splits(raw_data, key):
    assert text_problems(key) == []


def _kb_with(tmp_path: Path, manual: str = "", incident_symptom: str = "") -> Path:
    kb = tmp_path / "data"
    (kb / "manuals").mkdir(parents=True)
    (kb / "manuals" / "notes.md").write_text(f"# Notes\n\n## 1.1 Checks\n\nSee also: {manual}\n")
    incidents = [{"incident_id": "X-1", "symptoms": [incident_symptom or "none"], "root_cause_id": "RC-X"}]
    (kb / "incidents.json").write_text(json.dumps({"incidents": incidents}, indent=2))
    return kb


def test_text_check_is_clean_on_a_kb_without_dataset_text(raw_data, tmp_path):
    assert text_problems("maintnet", _kb_with(tmp_path)) == []


def _held_out(key: str, split: str) -> set[str]:
    return set(read_split_ids(key, split))


def _train_fields(key: str) -> set[str]:
    from rootline.datasets.leakage import _fields

    train = set(read_split_ids(key, "train"))
    return {normalise(f) for i, fs in _fields(key).items() if i in train for f in fs}


def _maintnet_pick(split: str, attr: str, words: int):
    from rootline.datasets import maintnet

    ids, train = _held_out("maintnet", split), _train_fields("maintnet")
    return next(r for r in maintnet.load() if r.ident in ids and len(getattr(r, attr).split()) == words
                and normalise(getattr(r, attr)) not in train)


def test_text_check_catches_a_test_problem_in_a_manual(raw_data, tmp_path):
    rec = _maintnet_pick("test", "problem", 6)
    found = text_problems("maintnet", _kb_with(tmp_path, manual=rec.problem))
    assert any("1 test record" in p and rec.ident in p for p in found), found


def test_text_check_catches_a_test_problem_as_incident_symptom(raw_data, tmp_path):
    rec = _maintnet_pick("test", "problem", 3)
    found = text_problems("maintnet", _kb_with(tmp_path, incident_symptom=rec.problem))
    assert any("test record" in p and rec.ident in p for p in found), found


def test_text_check_catches_a_problem_in_a_table_cell(raw_data, tmp_path):
    rec = _maintnet_pick("test", "problem", 3)
    found = text_problems("maintnet", _kb_with(tmp_path, manual=f"\n\n| {rec.problem} | replace |\n"))
    assert any("test record" in p and rec.ident in p for p in found), found


def test_text_check_catches_a_dev_record(raw_data, tmp_path):
    rec = _maintnet_pick("dev", "action", 5)
    found = text_problems("maintnet", _kb_with(tmp_path, manual=rec.action))
    assert any("dev record" in p and rec.ident in p for p in found), found


def test_text_check_ignores_fields_shared_with_train(raw_data, tmp_path):
    from rootline.datasets import maintnet

    train, test_ids = _train_fields("maintnet"), _held_out("maintnet", "test")
    rec = next(r for r in maintnet.load() if r.ident in test_ids and normalise(r.action) in train
               and len(r.action.split()) >= 4 and normalise(r.problem) not in train)
    assert text_problems("maintnet", _kb_with(tmp_path, manual=rec.action)) == []


def test_text_check_ignores_binary_and_dot_files(raw_data, tmp_path):
    kb = _kb_with(tmp_path)
    (kb / ".DS_Store").write_bytes(bytes(range(256)))
    (kb / "manuals" / "photo.bin").write_bytes(b"\xff\xfe\x00")
    assert text_problems("maintnet", kb) == []


def _fsiq_unique_question(min_words: int):
    """A test question whose wording occurs only once, so a hit can only come from the plant."""
    from collections import Counter

    from rootline.datasets import failuresensoriq

    qs = failuresensoriq.load()
    counts = Counter(normalise(q.question) for q in qs)
    ids = _held_out("failuresensoriq", "test")
    return next(q for q in qs if q.id in ids and counts[normalise(q.question)] == 1
                and len(q.question.split()) >= min_words)


def test_text_check_catches_a_test_question_without_options(raw_data, tmp_path):
    from rootline.datasets.leakage import _fields, _KBIndex

    q = _fsiq_unique_question(8)
    kb = _kb_with(tmp_path, manual=q.question)
    assert any("test record" in p for p in text_problems("failuresensoriq", kb))
    assert _KBIndex(kb).contains(_fields("failuresensoriq")[q.id][0])


def test_text_check_catches_a_partly_copied_question(raw_data, tmp_path):
    from rootline.datasets.leakage import _fields, _KBIndex

    q = _fsiq_unique_question(16)
    words = q.question.split()
    kb = _kb_with(tmp_path, manual="Reworded: " + " ".join(words[4:14]))
    assert text_problems("failuresensoriq", kb)
    assert _KBIndex(kb).contains(_fields("failuresensoriq")[q.id][0])


def test_text_check_catches_a_test_work_order(raw_data, tmp_path):
    from rootline.datasets import maintie

    test_ids, train = _held_out("maintie", "test"), _train_fields("maintie")
    o = next(o for o in maintie.load_gold() if o.id in test_ids and len(o.text.split()) >= 4
             and normalise(o.text) not in train)
    found = text_problems("maintie", _kb_with(tmp_path, manual=o.text))
    assert any("test record" in p and o.id in p for p in found), found


def test_hdfs_check_catches_a_test_block_in_the_kb(raw_data, tmp_path):
    block = read_split_ids("hdfs_v1", "test")[0]
    found = text_problems("hdfs_v1", _kb_with(tmp_path, manual=f"seen {block} fail"))
    assert any("dev/test block" in p for p in found), found


def test_failuresensoriq_questions_resolve_to_one_subject(raw_data):
    from rootline.datasets import failuresensoriq

    qs = failuresensoriq.load()
    assert all(q.subject for q in qs)
    split_of = {i: s for s in SPLITS for i in read_split_ids("failuresensoriq", s)}
    by_subject: dict[tuple[str, str], set[str]] = {}
    for q in qs:
        by_subject.setdefault((q.asset, q.subject), set()).add(split_of[q.id])
    assert all(len(v) == 1 for v in by_subject.values())


def test_maintnet_annotation_joins_every_record(raw_data):
    from rootline.datasets import maintnet

    recs = maintnet.load()
    assert len(recs) == 6169 and len({r.ident for r in recs}) == 6169
    labelled = [r for r in recs if r.issue_type is not None]
    assert len(labelled) / len(recs) > 0.9
    assert {r.issue_type for r in labelled} <= set(ISSUE_TYPES)
