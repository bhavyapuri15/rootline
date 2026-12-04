from __future__ import annotations

import os
import secrets

import pytest

# a per-session signing key unless the environment (CI, .env) provides one
os.environ.setdefault("ROOTLINE_JWT_SECRET", secrets.token_urlsafe(48))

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


# --- Postgres (docs/DECISIONS.md D34) -----------------------------------------------------------------
# Tests run against the Compose database (`make services`) or the CI service container. Each test
# module (or test) gets its own database, cloned from a session template that is already migrated and
# has the synthetic KB corpus indexed, so tests never see each other's writes.

_TEMPLATE: dict[str, str] = {}


def _admin_engine():
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    from rootline.config import db_url

    return create_engine(make_url(db_url()).set(database="postgres"), isolation_level="AUTOCOMMIT")


def _db_url(name: str) -> str:
    from sqlalchemy.engine import make_url

    from rootline.config import db_url

    return make_url(db_url()).set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def pg_template(kb_chunks):
    import os
    import uuid

    from sqlalchemy import create_engine, text

    from rootline.db.migrate import upgrade
    from rootline.retrieval.pg import build_corpus

    name = f"rootline_tmpl_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    admin = _admin_engine()
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = _db_url(name)
    upgrade(url)
    engine = create_engine(url)
    build_corpus(engine, "kb", kb_chunks, ["base"], "Synthetic KB (test template)", provenance="seed:synthetic")
    engine.dispose()
    _TEMPLATE["name"] = name
    yield name
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def _clone(template: str) -> str:
    import uuid

    from sqlalchemy import text

    name = f"rootline_test_{uuid.uuid4().hex[:10]}"
    admin = _admin_engine()
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{template}"'))
    admin.dispose()
    return name


def _drop(name: str) -> None:
    from sqlalchemy import text

    admin = _admin_engine()
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


@pytest.fixture
def pg_url(pg_template):
    """A fresh migrated database with the synthetic KB indexed (one per test)."""
    name = _clone(pg_template)
    yield _db_url(name)
    _drop(name)


@pytest.fixture(scope="module")
def pg_url_module(pg_template):
    """A fresh migrated database with the synthetic KB indexed (one per test module)."""
    name = _clone(pg_template)
    yield _db_url(name)
    _drop(name)
