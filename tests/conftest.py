from __future__ import annotations

import pytest

from rootline.retrieval import KnowledgeIndex, load_knowledge_base


@pytest.fixture(scope="session")
def kb_chunks():
    return load_knowledge_base()


@pytest.fixture(scope="session")
def kb_index(kb_chunks):
    """Shared index over the default KB. Tests must not mutate it (use a fresh index instead)."""
    return KnowledgeIndex(kb_chunks)
