"""D4 - FailureSensorIQ single-correct multiple-choice questions (2,667).

Each question is about one subject of one asset: a failure mode (options are sensors) or a sensor
(options are failure modes). The same subject is asked many times in different wordings and with
different option sets, so the split groups by (asset, subject): every question about "electric
motor / rotor windings fault" lands in one split.

The subject is found without parsing the question wordings: within an asset, failure modes
are the options of the sensor-to-failure-mode questions and sensors are the options of the
failure-mode-to-sensor questions, so the subject is the longest such term that occurs in the
question. Every question resolves to exactly one subject (checked in `load`).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from rootline.datasets.registry import FAILURESENSORIQ
from rootline.datasets.splits import Record, normalise


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    options: list[str]
    option_ids: list[str]
    answer: str                 # option id of the single correct option
    asset: str
    relevancy: str              # e.g. relevant_sensors_for_failure_mode
    question_type: str          # mcp1_positive | mcp1_negative
    subject: str = ""           # normalised failure mode or sensor the question is about

    @property
    def asks_for_sensor(self) -> bool:
        return self.relevancy.endswith("sensors_for_failure_mode")

    @property
    def answer_text(self) -> str:
        return self.options[self.option_ids.index(self.answer)]


def _read() -> list[Question]:
    out = []
    with (FAILURESENSORIQ.raw_dir / "all.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            correct = [oid for oid, ok in zip(r["option_ids"], r["correct"], strict=True) if ok]
            if len(correct) != 1:
                raise ValueError(f"question {r['id']} has {len(correct)} correct options")
            out.append(Question(id=str(r["id"]), question=r["question"], options=r["options"],
                                option_ids=r["option_ids"], answer=correct[0], asset=r["asset_name"],
                                relevancy=r["relevancy"], question_type=r["question_type"]))
    return out


def _subject(q: Question, vocab: dict[tuple[str, bool], set[str]]) -> str:
    """Longest vocabulary term of the opposite kind that occurs in the question as whole words."""
    text = f" {normalise(q.question)} "
    hits = [v for v in vocab[(q.asset, not q.asks_for_sensor)] if v and f" {v} " in text]
    hits = [h for h in hits if not any(h != o and f" {h} " in f" {o} " for o in hits)]
    if len(hits) != 1:
        raise ValueError(f"question {q.id}: expected one subject, found {hits}")
    return hits[0]


def load() -> list[Question]:
    qs = _read()
    # (asset, True) -> sensor names; (asset, False) -> failure-mode names
    vocab: dict[tuple[str, bool], set[str]] = defaultdict(set)
    for q in qs:
        vocab[(q.asset, q.asks_for_sensor)].update(normalise(o) for o in q.options)
    return [Question(**{**q.__dict__, "subject": _subject(q, vocab)}) for q in qs]


def split_records(questions: list[Question]) -> list[Record]:
    return [Record(id=q.id, group_key=f"{q.asset} | {q.subject}",
                   content=normalise(q.question + " " + " | ".join(q.options)), label=q.asset,
                   similarity_text=normalise(q.question))
            for q in questions]


def fact(q: Question) -> tuple[str, str, str, bool]:
    """(asset, failure mode, sensor, relevant) stated by a question's correct answer. `relevant` is
    False for the mcp1_negative questions, whose answer is the option that is *not* relevant."""
    answer = normalise(q.answer_text)
    fm, sensor = (q.subject, answer) if q.asks_for_sensor else (answer, q.subject)
    return (q.asset, fm, sensor, q.question_type == "mcp1_positive")


def cross_direction_overlap(questions: list[Question], assignment: dict[str, str]) -> dict[str, Any]:
    """Held-out questions whose answer fact also appears as the answer of a train question (asked
    from the other direction, since same-subject questions share a split). Reported, not removed."""
    train_facts = {fact(q) for q in questions if assignment[q.id] == "train"}
    out: dict[str, Any] = {}
    for split in ("dev", "test"):
        rows = [q for q in questions if assignment[q.id] == split]
        out[split] = {"records": len(rows), "answer_fact_in_train": sum(fact(q) in train_facts for q in rows)}
    return out


def stats(questions: list[Question]) -> dict[str, Any]:
    return {
        "questions": len(questions),
        "distinct_question_texts": len({q.question for q in questions}),
        "subjects": len({(q.asset, q.subject) for q in questions}),
        "assets": dict(sorted(Counter(q.asset for q in questions).items(), key=lambda kv: (-kv[1], kv[0]))),
        "options_per_question": {str(k): v for k, v in sorted(Counter(len(q.options) for q in questions).items())},
        "question_type": dict(sorted(Counter(q.question_type for q in questions).items())),
        "relevancy": dict(sorted(Counter(q.relevancy for q in questions).items())),
    }
