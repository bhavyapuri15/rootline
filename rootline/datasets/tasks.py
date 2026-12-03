"""Per-split access to the labelled records that the ML components train on and are evaluated on.

Labels returned here are ground truth only: training targets on the train split and answers to
score against on dev. Code that trains a model, builds an index or fills a knowledge base from
these records must call `rootline.datasets.leakage.assert_train_only` on the ids it uses (C2).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from rootline.datasets import failuresensoriq, maintnet
from rootline.datasets.failuresensoriq import Question
from rootline.datasets.splits import normalise, read_split_ids


@dataclass(frozen=True)
class IssueRecord:
    """One D1 logbook record. `group` is the split group (normalised problem text)."""

    id: str
    problem: str
    action: str
    issue_type: str | None

    @property
    def group(self) -> str:
        return normalise(self.problem)

    @property
    def text(self) -> str:
        return f"Problem: {self.problem}\nAction: {self.action}"


@lru_cache(maxsize=1)
def _maintnet() -> dict[str, IssueRecord]:
    return {r.ident: IssueRecord(r.ident, r.problem, r.action, r.issue_type) for r in maintnet.load()}


def maintnet_records(split: str) -> list[IssueRecord]:
    by_id = _maintnet()
    return [by_id[i] for i in read_split_ids("maintnet", split)]


def issue_types() -> tuple[str, ...]:
    """The fixed D1 taxonomy, `other` last."""
    return maintnet.ISSUE_TYPES


@lru_cache(maxsize=1)
def _fsiq() -> dict[str, Question]:
    return {q.id: q for q in failuresensoriq.load()}


def fsiq_questions(split: str) -> list[Question]:
    by_id = _fsiq()
    return [by_id[i] for i in read_split_ids("failuresensoriq", split)]


def fsiq_fact(q: Question) -> tuple[str, str, str, bool]:
    return failuresensoriq.fact(q)
