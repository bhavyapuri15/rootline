"""Apply the Alembic migrations programmatically (used by the store, the seed loader and tests).

A Postgres advisory lock serialises concurrent upgrades (the api and worker containers start
together)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, pool, text

from rootline.config import ROOT

_LOCK_ID = 727_2026


def psycopg_url(sqlalchemy_url: str) -> str:
    """The libpq form of a SQLAlchemy URL (for psycopg / LangGraph's checkpointer)."""
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


def upgrade(url: str) -> None:
    from alembic.config import Config

    from alembic import command

    cfg = Config(str(Path(ROOT) / "alembic.ini"))
    cfg.set_main_option("script_location", str(Path(ROOT) / "alembic"))
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": _LOCK_ID})
        try:
            conn.commit()
            cfg.attributes["connection"] = conn
            cfg.attributes["url"] = url
            command.upgrade(cfg, "head")
            conn.commit()
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _LOCK_ID})
            conn.commit()
    engine.dispose()
