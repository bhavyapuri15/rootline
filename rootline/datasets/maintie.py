"""D2 - MaintIE: maintenance work orders with entity and relation annotations.

gold   1,076 texts, multi-annotator fine-grained annotation -> split train/dev/test (group split)
silver 7,000 texts, model-annotated and expert-reviewed       -> training only

A silver text whose normalised form equals a gold dev/test text is excluded, so test text cannot
reach training through the silver corpus (C2).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from rootline.datasets.registry import MAINTIE
from rootline.datasets.splits import Record, normalise


@dataclass(frozen=True)
class WorkOrder:
    id: str                      # gold-0000 / silver-0000 (position in the release file)
    corpus: str                  # gold | silver
    text: str                    # without the "<id>" placeholder token
    tokens: list[str]
    entities: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)


def _load(name: str, corpus: str) -> list[WorkOrder]:
    rows = json.loads((MAINTIE.raw_dir / name).read_text(encoding="utf-8"))
    return [WorkOrder(id=f"{corpus}-{i:04d}", corpus=corpus,
                      text=" ".join(t for t in r["tokens"] if t != "<id>"), tokens=r["tokens"],
                      entities=r["entities"], relations=r["relations"]) for i, r in enumerate(rows)]


def load_gold() -> list[WorkOrder]:
    return _load("gold_release.json", "gold")


def load_silver() -> list[WorkOrder]:
    return _load("silver_release.json", "silver")


def top_level(entity_type: str) -> str:
    return entity_type.split("/")[0]


def split_records(orders: list[WorkOrder]) -> list[Record]:
    """Group = normalised text: gold texts that are equal after normalisation share a split."""
    return [Record(id=o.id, group_key=normalise(o.text), content=normalise(o.text),
                   label=o.corpus if o.corpus == "silver" else _dominant(o)) for o in orders]


def _dominant(o: WorkOrder) -> str:
    """Most frequent top-level entity class, used only to report label balance per split."""
    if not o.entities:
        return "<none>"
    counts: dict[str, int] = {}
    for e in o.entities:
        k = top_level(e["type"])
        counts[k] = counts.get(k, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _scheme_nodes() -> tuple[int, int]:
    """(all entity nodes, leaf entity nodes) of the MaintIE scheme."""
    scheme = json.loads((MAINTIE.raw_dir / "scheme.json").read_text(encoding="utf-8"))

    def walk(nodes: list[dict[str, Any]]) -> tuple[int, int]:
        total = leaves = 0
        for n in nodes:
            t, lv = walk(n.get("children", []))
            total, leaves = total + 1 + t, leaves + lv + (0 if n.get("children") else 1)
        return total, leaves

    return walk(scheme["entity"])


def stats(gold: list[WorkOrder], silver: list[WorkOrder]) -> dict[str, Any]:
    nodes, leaves = _scheme_nodes()

    def corpus(orders: list[WorkOrder]) -> dict[str, Any]:
        words = [len(o.text.split()) for o in orders]
        return {"texts": len(orders), "distinct_texts": len({o.text for o in orders}),
                "entities": sum(len(o.entities) for o in orders),
                "relations": sum(len(o.relations) for o in orders),
                "entity_types_used": len({e["type"] for o in orders for e in o.entities}),
                "relation_types": sorted({r["type"] for o in orders for r in o.relations}),
                "mean_tokens_without_id": round(sum(words) / len(words), 2),
                "top_level_entities": dict(sorted(Counter(top_level(e["type"]) for o in orders
                                                          for e in o.entities).items()))}

    return {"scheme_entity_nodes": nodes, "scheme_leaf_entity_types": leaves,
            "gold": corpus(gold), "silver": corpus(silver)}
