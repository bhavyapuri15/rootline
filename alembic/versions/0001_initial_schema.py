"""initial schema: the review store, users and the knowledge-base index (pgvector + full text)

Revision ID: 0001
Revises:
Create Date: 2026-12-04 23:24:50.391305
"""

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = '0001'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_T = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table('agent_runs',
    sa.Column('run_id', sa.String(length=32), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('outcome', sa.String(length=16), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=True),
    sa.Column('report_id', sa.String(length=32), nullable=True),
    sa.Column('retries', sa.Integer(), nullable=False),
    sa.Column('latency_ms', sa.Float(), nullable=False),
    sa.Column('components', JSON_T, nullable=False),
    sa.Column('incident_input', JSON_T, nullable=False),
    sa.Column('follow_up_questions', JSON_T, nullable=False),
    sa.Column('trace', JSON_T, nullable=False),
    sa.Column('llm_calls', sa.Integer(), nullable=False),
    sa.Column('prompt_tokens', sa.Integer(), nullable=False),
    sa.Column('completion_tokens', sa.Integer(), nullable=False),
    sa.Column('cost_usd', sa.Float(), nullable=False),
    sa.Column('awaiting_approval', sa.Boolean(), nullable=False),
    sa.Column('created_by', sa.String(length=100), nullable=True),
    sa.PrimaryKeyConstraint('run_id')
    )
    op.create_index(op.f('ix_agent_runs_awaiting_approval'), 'agent_runs', ['awaiting_approval'], unique=False)
    op.create_index(op.f('ix_agent_runs_created_at'), 'agent_runs', ['created_at'], unique=False)
    op.create_table('audit_log',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('ts', sa.DateTime(timezone=True), nullable=False),
    sa.Column('actor', sa.String(length=100), nullable=False),
    sa.Column('action', sa.String(length=64), nullable=False),
    sa.Column('entity_type', sa.String(length=32), nullable=False),
    sa.Column('entity_id', sa.String(length=64), nullable=False),
    sa.Column('provenance', sa.String(length=200), nullable=False),
    sa.Column('details', JSON_T, nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_audit_log_entity_id'), 'audit_log', ['entity_id'], unique=False)
    op.create_index(op.f('ix_audit_log_ts'), 'audit_log', ['ts'], unique=False)
    op.create_table('documents',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('doc_id', sa.String(length=64), nullable=True),
    sa.Column('doc_type', sa.String(length=32), nullable=False),
    sa.Column('title', sa.String(length=300), nullable=True),
    sa.Column('revision', sa.String(length=32), nullable=True),
    sa.Column('published', sa.String(length=32), nullable=True),
    sa.Column('media_type', sa.String(length=100), nullable=True),
    sa.Column('size_bytes', sa.Integer(), nullable=False),
    sa.Column('sha256', sa.String(length=64), nullable=False),
    sa.Column('chunk_ids', JSON_T, nullable=False),
    sa.Column('in_knowledge_base', sa.Boolean(), nullable=False),
    sa.Column('run_id', sa.String(length=32), nullable=True),
    sa.Column('provenance', sa.String(length=200), nullable=False),
    sa.Column('synthetic', sa.Boolean(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_documents_doc_id'), 'documents', ['doc_id'], unique=False)
    op.create_index(op.f('ix_documents_run_id'), 'documents', ['run_id'], unique=False)
    op.create_table('kb_corpora',
    sa.Column('corpus', sa.String(length=64), nullable=False),
    sa.Column('description', sa.Text(), nullable=False),
    sa.Column('n_docs', sa.Integer(), nullable=False),
    sa.Column('avgdl', sa.Float(), nullable=False),
    sa.Column('provenance', sa.String(length=200), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('corpus')
    )
    op.create_table('reports',
    sa.Column('report_id', sa.String(length=32), nullable=False),
    sa.Column('run_id', sa.String(length=32), nullable=True),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('machine_id', sa.String(length=64), nullable=False),
    sa.Column('error_code', sa.String(length=32), nullable=False),
    sa.Column('report', JSON_T, nullable=False),
    sa.Column('provenance', sa.String(length=200), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('report_id')
    )
    op.create_index(op.f('ix_reports_error_code'), 'reports', ['error_code'], unique=False)
    op.create_index(op.f('ix_reports_machine_id'), 'reports', ['machine_id'], unique=False)
    op.create_index(op.f('ix_reports_run_id'), 'reports', ['run_id'], unique=False)
    op.create_index(op.f('ix_reports_status'), 'reports', ['status'], unique=False)
    op.create_table('users',
    sa.Column('username', sa.String(length=100), nullable=False),
    sa.Column('role', sa.String(length=16), nullable=False),
    sa.Column('password_hash', sa.String(length=300), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('username')
    )
    op.create_table('feedback',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('report_id', sa.String(length=32), nullable=False),
    sa.Column('action', sa.String(length=16), nullable=False),
    sa.Column('reviewer', sa.String(length=100), nullable=False),
    sa.Column('comment', sa.Text(), nullable=False),
    sa.Column('suggested_cause_id', sa.String(length=64), nullable=True),
    sa.Column('confirmed_cause_id', sa.String(length=64), nullable=True),
    sa.Column('agreed_with_agent', sa.Boolean(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['report_id'], ['reports.report_id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_feedback_report_id'), 'feedback', ['report_id'], unique=False)
    op.create_table('incidents',
    sa.Column('incident_id', sa.String(length=32), nullable=False),
    sa.Column('machine_id', sa.String(length=64), nullable=False),
    sa.Column('error_code', sa.String(length=32), nullable=False),
    sa.Column('category', sa.String(length=16), nullable=True),
    sa.Column('date', sa.String(length=32), nullable=True),
    sa.Column('symptoms', JSON_T, nullable=False),
    sa.Column('log_excerpt', sa.Text(), nullable=False),
    sa.Column('root_cause_id', sa.String(length=64), nullable=True),
    sa.Column('root_cause', sa.Text(), nullable=False),
    sa.Column('resolution', sa.Text(), nullable=False),
    sa.Column('downtime_min', sa.Integer(), nullable=True),
    sa.Column('trusted', sa.Boolean(), nullable=False),
    sa.Column('provenance', sa.String(length=200), nullable=False),
    sa.Column('source_report_id', sa.String(length=32), nullable=True),
    sa.Column('synthetic', sa.Boolean(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['source_report_id'], ['reports.report_id'], ),
    sa.PrimaryKeyConstraint('incident_id')
    )
    op.create_index(op.f('ix_incidents_error_code'), 'incidents', ['error_code'], unique=False)
    op.create_index(op.f('ix_incidents_machine_id'), 'incidents', ['machine_id'], unique=False)
    op.create_index(op.f('ix_incidents_root_cause_id'), 'incidents', ['root_cause_id'], unique=False)
    op.create_table('kb_chunks',
    sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
    sa.Column('corpus', sa.String(length=64), nullable=False),
    sa.Column('chunk_id', sa.String(length=128), nullable=False),
    sa.Column('doc_type', sa.String(length=32), nullable=False),
    sa.Column('chunk', JSON_T, nullable=False),
    sa.Column('text', sa.Text(), nullable=False),
    sa.Column('n_tokens', sa.Integer(), nullable=False),
    sa.Column('tsv', postgresql.TSVECTOR(), sa.Computed("to_tsvector('english', text)", persisted=True),
              nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['corpus'], ['kb_corpora.corpus'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('corpus', 'chunk_id')
    )
    op.create_index('ix_kb_chunks_corpus_type', 'kb_chunks', ['corpus', 'doc_type'], unique=False)
    op.create_index('ix_kb_chunks_tsv', 'kb_chunks', ['tsv'], unique=False, postgresql_using='gin')
    op.create_table('kb_term_idf',
    sa.Column('corpus', sa.String(length=64), nullable=False),
    sa.Column('term', sa.String(length=200), nullable=False),
    sa.Column('idf', sa.Float(), nullable=False),
    sa.ForeignKeyConstraint(['corpus'], ['kb_corpora.corpus'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('corpus', 'term')
    )
    op.create_table('kb_embeddings',
    sa.Column('chunk_pk', sa.BigInteger(), nullable=False),
    sa.Column('embedder', sa.String(length=64), nullable=False),
    sa.Column('corpus', sa.String(length=64), nullable=False),
    sa.Column('embedding', pgvector.sqlalchemy.vector.VECTOR(dim=384), nullable=False),
    sa.ForeignKeyConstraint(['chunk_pk'], ['kb_chunks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('chunk_pk', 'embedder')
    )
    op.create_index(op.f('ix_kb_embeddings_corpus'), 'kb_embeddings', ['corpus'], unique=False)
    op.create_table('kb_terms',
    sa.Column('chunk_pk', sa.BigInteger(), nullable=False),
    sa.Column('term', sa.String(length=200), nullable=False),
    sa.Column('corpus', sa.String(length=64), nullable=False),
    sa.Column('tf', sa.Integer(), nullable=False),
    sa.ForeignKeyConstraint(['chunk_pk'], ['kb_chunks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('chunk_pk', 'term')
    )
    op.create_index('ix_kb_terms_corpus_term', 'kb_terms', ['corpus', 'term'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_kb_terms_corpus_term', table_name='kb_terms')
    op.drop_table('kb_terms')
    op.drop_index(op.f('ix_kb_embeddings_corpus'), table_name='kb_embeddings')
    op.drop_table('kb_embeddings')
    op.drop_table('kb_term_idf')
    op.drop_index('ix_kb_chunks_tsv', table_name='kb_chunks', postgresql_using='gin')
    op.drop_index('ix_kb_chunks_corpus_type', table_name='kb_chunks')
    op.drop_table('kb_chunks')
    op.drop_index(op.f('ix_incidents_root_cause_id'), table_name='incidents')
    op.drop_index(op.f('ix_incidents_machine_id'), table_name='incidents')
    op.drop_index(op.f('ix_incidents_error_code'), table_name='incidents')
    op.drop_table('incidents')
    op.drop_index(op.f('ix_feedback_report_id'), table_name='feedback')
    op.drop_table('feedback')
    op.drop_table('users')
    op.drop_index(op.f('ix_reports_status'), table_name='reports')
    op.drop_index(op.f('ix_reports_run_id'), table_name='reports')
    op.drop_index(op.f('ix_reports_machine_id'), table_name='reports')
    op.drop_index(op.f('ix_reports_error_code'), table_name='reports')
    op.drop_table('reports')
    op.drop_table('kb_corpora')
    op.drop_index(op.f('ix_documents_run_id'), table_name='documents')
    op.drop_index(op.f('ix_documents_doc_id'), table_name='documents')
    op.drop_table('documents')
    op.drop_index(op.f('ix_audit_log_ts'), table_name='audit_log')
    op.drop_index(op.f('ix_audit_log_entity_id'), table_name='audit_log')
    op.drop_table('audit_log')
    op.drop_index(op.f('ix_agent_runs_created_at'), table_name='agent_runs')
    op.drop_index(op.f('ix_agent_runs_awaiting_approval'), table_name='agent_runs')
    op.drop_table('agent_runs')
