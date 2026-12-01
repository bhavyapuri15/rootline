"""Core retrieval data types."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Where a piece of evidence comes from. Always resolvable back to a KB chunk."""

    chunk_id: str
    source: str
    section: str | None = None
    page: int | None = None
    page_end: int | None = None
    title: str | None = None

    def label(self) -> str:
        where = []
        if self.section:
            where.append(f"section {self.section}")
        if self.page is not None and self.page_end not in (None, self.page):
            where.append(f"pages {self.page}-{self.page_end}")
        elif self.page is not None:
            where.append(f"page {self.page}")
        return f"{self.source}" + (f" ({', '.join(where)})" if where else "")


class Chunk(BaseModel):
    chunk_id: str
    text: str
    source: str                      # file name or document id
    doc_type: str                    # manual | bulletin | incident | document | record
    section: str | None = None
    page: int | None = None
    page_end: int | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation(self) -> Citation:
        return Citation(chunk_id=self.chunk_id, source=self.source, section=self.section,
                        page=self.page, page_end=self.page_end, title=self.title)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int                        # 1-based
    retriever: str

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def citation(self) -> Citation:
        return self.chunk.citation
