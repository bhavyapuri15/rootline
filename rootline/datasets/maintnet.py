"""D1 - MaintNet aviation maintenance logbook joined with its problem-type annotation.

The public MaintNet file has IDENT, PROBLEM and ACTION only (no labels, no dates). Issue-type
labels come from a third-party annotation of the same 6,169 records (Zenodo 17815628), which tags
each record's problem type (TAGEDPROBLEM, 339 distinct after normalising case and spaces).
ISSUE_RULES maps those strings onto a fixed taxonomy. The rules were written and reviewed against
the full tag vocabulary of all 6,169 records - dev and test tags included - before any model or
result existed, and are never adjusted from model results (C1). Split assignment does not use
labels. Records without a tag stay unlabelled.

Because the rules saw every tag, and the tags are spans of the PROBLEM text, ISSUE_RULES,
issue_type() and the tag fields define ground truth only. They must never be used as a predictor, baseline,
feature or prompt text (tests/test_datasets.py enforces this outside rootline/datasets/).
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rootline.datasets.registry import MAINTNET
from rootline.datasets.splits import Record, normalise

# Ordered: the first matching rule wins, so compound tags such as "COMPRESSION PROBLEM, LEAKING"
# take the more specific type.
ISSUE_RULES: tuple[tuple[str, str], ...] = (
    ("compression", r"COMPRESSION"),
    ("leak", r"LEAK|SEEP|WEEP|OIL FOUND|OIL COLLECTING|POOL OF OIL|PUDDLE|NOT SEALING|NEED TO BE SEALED"),
    ("crack", r"CRACK|SPLIT|\bHOLES?\b"),
    ("loose_or_unsecured", r"(?<!POWER )LOOSE|UNSECURE|INSECURE|SECUR|BACKED OFF|NOT ATTACHED|REATTACH|DISCONNECT|"
                           r"NOT CONNECTED|NOT HOOKED|HOOOKED|FELL OFF|COMING OFF|COME OUT|SLOPPY|FREE PLAY|"
                           r"TIGHTEN|UNSEATED|UNSUPPORTED|PLUG OUT|END PLAY|\bLASH\b|SAFETIED|SAFETY WIRE"),
    ("missing", r"MISSING|\bGONE\b|^LOST$|^REMOVED$"),
    ("wear_or_chafing", r"WORN|WEAR|CHAF|RUB|FRETT|GALL|SCORED|SPALL|ELONGAT|ENLARG|DETERIOR|WALLARD|ABRASION|"
                        r"EATING INTO|HITTING (?:MOUNT|CLAMP)|CONTACT"),
    ("broken_or_damaged", r"BROKEN|DAMAGE|TORN|TEAR|SHEAR|BENT|DENT|GOUGE|NICK|STRIPPED|KINK|RIPPED|MELT|"
                          r"APART|\bDING\b|CORRODED|RUST|STUCK|CUT OFF|SQUEEZED|CANNED|MARK"),
    ("contamination", r"METAL FOUND|FERROUS|DIRTY|CLOGGED|BLOCKED|GRASS|FUZZ|PRESERVATIVE|CLEAN|BLOWN OUT|"
                      r"FOREIGN OBJECT"),
    ("rough_running", r"ROUGH|VIBRA|SHAK|POWER LOSS|LOSE POWER|POWER LOOSE|SPUTTER|COUGH|HESITAT|SURG|KICKS|"
                      r"KNOCK|FIRED|BOUNCE|NOT ENOUGH POWER|MAKE POWER|FULL POWER|STRUGGLE|CHOKE|LEANING|"
                      r"FULL RICH"),
    ("no_start_or_shutdown", r"START|QUIT|DIED|\bDIE\b|SHUT DOWN|KILLED|DEAD|STOPPAGE|INOPERABLE|FAILED|"
                             r"WOULDN'T LATCH|STAY OPEN|NOT ACTIVATE"),
    ("abnormal_indication", r"RPM|PRM|OVERSPE|OVER ?RIDE|TEMP|\bPRESS|FLUCTUAT|INDICAT|\bREADS?\b|JUMPS|\bRED\b|"
                            r"DROPS|DROPPED|HIGH|\bLOW\b|VOLTS|SPEED|HOVER|NO RISE|WARNING|ZERO|WARM|WEAK|"
                            r"RUN @|RUN COLD|COLD & SHOCK"),
    ("noise_smell_smoke", r"NOISE|\bTAP\b|CLICK|SOUND|SMOK|SMELL|FUMES|\bFIRE\b"),
    ("installation_error", r"INSTALL|POSITION|MISROUT|ROUTING|OUT OF PLACE|ALIGN|TOO CLOSE|TOO LONG|TOO LARGE|"
                           r"WRONG|\bGAP\b|EXTRA|NO THREADS|NO TORQUE SEAL"),
    ("service_due", r"NEED|EQUIRES|TIMED OUT|OVERHAUL|STANDARDS|\bBAD\b|DRAIN|ZIP TIES|DUCT TAPE|"
                    r"C CLIP|WRENCH|SCREW|SEAL FOUND|COVERED|TIGHT"),
)
_COMPILED = tuple((label, re.compile(p)) for label, p in ISSUE_RULES)
OTHER = "other"
ISSUE_TYPES = tuple(label for label, _ in ISSUE_RULES) + (OTHER,)


def issue_type(tag: str | None) -> str | None:
    """Map an annotated problem-type tag to the issue taxonomy (None when untagged)."""
    if tag is None or not tag.strip():
        return None
    t = " ".join(tag.upper().split())
    for label, rx in _COMPILED:
        if rx.search(t):
            return label
    return OTHER


@dataclass(frozen=True)
class MaintNetRecord:
    ident: str
    problem: str
    action: str
    problem_tag: str | None
    part: str | None
    issue_type: str | None

    @property
    def text(self) -> str:
        return f"Problem: {self.problem}\nAction: {self.action}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load() -> list[MaintNetRecord]:
    raw = MAINTNET.raw_dir
    base = _read_csv(raw / MAINTNET.files[0].name)
    ann = {r["IDENT"]: r for r in _read_csv(raw / MAINTNET.files[1].name)}
    if len(ann) != len(base) or set(ann) != {r["IDENT"] for r in base}:
        raise ValueError("MaintNet annotation does not cover exactly the MaintNet records")
    out = []
    for r in base:
        a = ann[r["IDENT"]]
        tag = (a.get("TAGEDPROBLEM") or "").strip() or None
        out.append(MaintNetRecord(ident=r["IDENT"], problem=r["PROBLEM"].strip(), action=r["ACTION"].strip(),
                                  problem_tag=tag, part=(a.get("PART") or "").strip() or None,
                                  issue_type=issue_type(tag)))
    return out


def split_records(records: list[MaintNetRecord]) -> list[Record]:
    """Group = normalised problem text: repeated problems (one fault logged with several actions,
    or the same fault on another cylinder) stay in one split."""
    return [Record(id=r.ident, group_key=normalise(r.problem), content=normalise(r.text), label=r.issue_type)
            for r in records]


def stats(records: list[MaintNetRecord]) -> dict[str, Any]:
    labels = Counter(r.issue_type for r in records if r.issue_type is not None)
    return {
        "records": len(records),
        "distinct_problem_texts": len({r.problem for r in records}),
        "distinct_problem_tags": len({" ".join(r.problem_tag.upper().split()) for r in records if r.problem_tag}),
        "labelled": sum(labels.values()),
        "unlabelled": sum(r.issue_type is None for r in records),
        "issue_types": dict(sorted(labels.items(), key=lambda kv: (-kv[1], kv[0]))),
        "max_problem_chars": max(len(r.problem) for r in records),
        "max_action_chars": max(len(r.action) for r in records),
        "problems_at_max_length": sum(len(r.problem) == max(len(x.problem) for x in records) for r in records),
    }
