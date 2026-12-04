"""LangGraph checkpoint tables (the durable state of paused agent runs)

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-05

The tables belong to langgraph-checkpoint-postgres, which versions its own schema; this migration
runs its setup in the same database so one `alembic upgrade head` prepares everything.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    from rootline.db.migrate import psycopg_url

    url = psycopg_url(op.get_bind().engine.url.render_as_string(hide_password=False))
    with PostgresSaver.from_conn_string(url) as saver:
        saver.setup()


def downgrade() -> None:
    for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "checkpoint_migrations"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
