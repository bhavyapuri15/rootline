from __future__ import annotations

import pytest

from rootline.retrieval import KnowledgeIndex, load_knowledge_base


@pytest.fixture(autouse=True)
def no_configured_llm(monkeypatch):
    """Tests never call a model configured in a developer's .env; they use ScriptedLLM or the offline
    components explicitly."""
    for var in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(scope="session")
def kb_chunks():
    return load_knowledge_base()


@pytest.fixture(scope="session")
def kb_index(kb_chunks):
    """Shared index over the default KB. Tests must not mutate it (use a fresh index instead)."""
    return KnowledgeIndex(kb_chunks)
