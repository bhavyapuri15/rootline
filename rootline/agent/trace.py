"""Execution trace: every node, tool call, retrieval, verification result, retry and latency."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class TraceEvent(BaseModel):
    seq: int
    ts: str
    kind: str                     # node | tool | llm | verify | retry | decision
    name: str
    latency_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class Trace:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.events: list[TraceEvent] = []
        self._t0 = time.perf_counter()

    def log(self, kind: str, name: str, latency_ms: float = 0.0, **data: Any) -> TraceEvent:
        ev = TraceEvent(seq=len(self.events) + 1, ts=datetime.now(UTC).isoformat(), kind=kind,
                        name=name, latency_ms=round(latency_ms, 3), data=data)
        self.events.append(ev)
        return ev

    @contextmanager
    def span(self, kind: str, name: str, **data: Any) -> Iterator[dict[str, Any]]:
        """Time a block; the yielded dict can be filled with details recorded on exit."""
        details: dict[str, Any] = dict(data)
        start = time.perf_counter()
        try:
            yield details
        except Exception as exc:
            details["error"] = f"{type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            self.log(kind, name, (time.perf_counter() - start) * 1000, **details)

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def of_kind(self, kind: str) -> list[TraceEvent]:
        return [e for e in self.events if e.kind == kind]

    def to_list(self) -> list[dict[str, Any]]:
        return [e.model_dump() for e in self.events]
