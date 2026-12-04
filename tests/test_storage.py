"""Postgres storage (Phase 4): migrations, the pgvector / full-text index behind the retriever
interface, and the seed loader's train-only corpora (C2)."""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, inspect, text

from rootline.config import EVAL_DIR
from rootline.datasets.leakage import held_out_ids
from rootline.db.store import Store
from rootline.retrieval import KnowledgeIndex
from rootline.retrieval.guard import EvalLeakageError
from rootline.retrieval.models import Chunk
from rootline.retrieval.pg import PgKnowledgeIndex, bm25_idf, fts_query
from rootline.seed import CORPORA

# queries written from the synthetic manuals' vocabulary (not from eval cases)
QUERIES = ["clamp force low tool pulled out of the taper", "hydraulic oil temperature high relief valve",
           "E-SPN-115 clamp position not reached", "servo drive overcurrent encoder cable", "conveyor belt slip",
           "coolant pump pressure drop strainer", "weld wire feed drive roll", "vision camera LED brightness"]


@pytest.fixture(scope="module")
def engine(pg_url_module):
    eng = create_engine(pg_url_module)
    yield eng
    eng.dispose()


def test_migrations_create_every_table(engine):
    tables = set(inspect(engine).get_table_names())
    assert {"incidents", "documents", "reports", "feedback", "audit_log", "agent_runs", "users", "kb_corpora",
            "kb_chunks", "kb_terms", "kb_term_idf", "kb_embeddings", "checkpoints", "checkpoint_writes"} <= tables
    with engine.connect() as conn:
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0002"
        assert conn.execute(text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")).scalar_one() == 1
        hnsw = conn.execute(text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_hnsw_kb_base'")).scalar_one()
    assert "USING hnsw" in hnsw and "vector_cosine_ops" in hnsw


def test_store_refuses_a_non_postgres_url():
    with pytest.raises(ValueError, match="Postgres"):
        Store("sqlite:///x.db", migrate=False)


@pytest.mark.parametrize("retriever", ["bm25", "vector", "hybrid"])
def test_postgres_index_ranks_like_the_in_memory_index(engine, kb_index, retriever):
    pg = PgKnowledgeIndex(engine, "kb")
    for q in QUERIES:
        for doc_types in (None, ["manual", "bulletin"], ["incident"]):
            mem = kb_index.search(q, k=8, doc_types=doc_types, retriever=retriever)
            got = pg.search(q, k=8, doc_types=doc_types, retriever=retriever)
            assert [h.chunk_id for h in got] == [h.chunk_id for h in mem], (q, doc_types)
            # pgvector stores float32: cosine scores agree to about 1e-5
            assert [h.score for h in got] == pytest.approx([h.score for h in mem], abs=1e-4)


def test_full_text_leg_matches_codes_and_ignores_unknown_terms(engine):
    pg = PgKnowledgeIndex(engine, "kb")
    hits = pg.search("E-SPN-115", k=5, retriever="fts")
    assert any("E-SPN-115" in h.chunk.text for h in hits[:3])
    assert pg.search("zzqx", k=5, retriever="fts") == []
    assert fts_query("the E-SPN-115 alarm; DROP TABLE x") == "e-spn-115 | e | spn | 115 | alarm | drop | table | x"


def test_bm25_ranking_does_not_depend_on_the_query_plan(pg_url):
    """Exact BM25 ties (duplicate records) must stay exact whatever aggregate the planner picks, so they
    are cut by insertion order: the float sum over query terms has a fixed order."""
    from sqlalchemy import event

    from rootline.retrieval.pg import build_corpus

    words = ("spindle clamp force drawbar spring taper pull stud gauge seal leak hose fitting pump pressure "
             "valve relief filter coolant belt tension motor bearing noise vibration").split()
    texts = [" ".join(words[(i * 7 + j * 3) % len(words)] for j in range(4 + i % 9)) for i in range(60)]
    chunks = [Chunk(chunk_id=f"T-{i:03d}", text=texts[i % 30], source="test", doc_type="record") for i in range(60)]
    query = " ".join(words)                                   # every term: long sums, many duplicate ties
    runs = {}
    for name, setting in (("hash", "SET enable_hashagg = on"), ("sort", "SET enable_hashagg = off")):
        eng = create_engine(pg_url)

        @event.listens_for(eng, "connect")
        def _plan(dbapi_conn, _record, setting=setting):
            with dbapi_conn.cursor() as cur:
                cur.execute(setting)
            dbapi_conn.commit()

        if name == "hash":
            build_corpus(eng, "plan-test", chunks, [], "plan independence test", provenance="test")
        hits = PgKnowledgeIndex(eng, "plan-test").search(query, k=60, retriever="bm25")
        runs[name] = [(h.chunk_id, h.score) for h in hits]
        eng.dispose()
    assert runs["hash"] == runs["sort"]                      # same order and bit-identical scores
    score = dict(runs["hash"])
    assert all(score[f"T-{i:03d}"] == score[f"T-{i + 30:03d}"] for i in range(30))   # duplicates tie exactly
    order = [cid for cid, _ in runs["hash"]]
    assert all(order.index(f"T-{i:03d}") < order.index(f"T-{i + 30:03d}") for i in range(30))  # insertion order


def test_bm25_idf_follows_rank_bm25():
    from rank_bm25 import BM25Okapi

    docs = [["rare", "common"]] + [["common"]] * 8 + [["other"]]
    ref = BM25Okapi(docs)
    df = {"rare": 1, "common": 9, "other": 1}
    assert bm25_idf(df, n_docs=len(docs)) == pytest.approx(ref.idf)   # incl. negative idf -> 0.25 x mean


def test_add_is_atomic_idempotent_and_guarded(pg_url):
    eng = create_engine(pg_url)
    pg = PgKnowledgeIndex(eng, "kb")
    other = PgKnowledgeIndex(eng, "kb")                     # e.g. a second API process
    n = len(other.chunks)
    new = Chunk(chunk_id="INC-HTEST0001", text="Approved incident: clamp force restored after spring swap",
                source="approved-reports", doc_type="incident")
    assert [c.chunk_id for c in pg.add([new])] == ["INC-HTEST0001"]
    assert pg.add([new]) == []                                         # identical re-add: no-op
    with pytest.raises(ValueError, match="different content"):
        pg.add([new.model_copy(update={"text": "something else"})])
    assert len(other.chunks) == n + 1 and other.get("INC-HTEST0001") is not None   # cache refreshed
    assert pg.search("clamp force restored spring swap", k=1, retriever="bm25")[0].chunk_id == "INC-HTEST0001"
    with eng.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM kb_embeddings e JOIN kb_chunks c ON c.id = e.chunk_pk "
                                 "WHERE c.chunk_id = 'INC-HTEST0001'")).scalar_one() == 1
    case = json.loads((EVAL_DIR / "cases_dev.json").read_text())["cases"][0]
    leak_text = case["input"]["description"] + " " + " ".join(case["input"]["symptoms"])
    leak = Chunk(chunk_id="INC-HTEST0002", text=leak_text, source="approved-reports", doc_type="incident")
    with pytest.raises(EvalLeakageError):
        pg.add([leak])
    assert pg.get("INC-HTEST0002") is None
    eng.dispose()


def test_index_matches_a_fresh_in_memory_index_after_add(pg_url, kb_chunks):
    eng = create_engine(pg_url)
    pg = PgKnowledgeIndex(eng, "kb")
    new = Chunk(chunk_id="INC-HTEST0003", text="Conveyor belt slip after tension spring replaced; belt retensioned",
                source="approved-reports", doc_type="incident")
    pg.add([new])
    mem = KnowledgeIndex([*kb_chunks, new])
    for q in QUERIES:
        assert [h.chunk_id for h in pg.search(q, k=8, retriever="bm25")] == \
               [h.chunk_id for h in mem.search(q, k=8, retriever="bm25")]
    eng.dispose()


@pytest.mark.parametrize("name", ["maintnet-train", "maintie-train", "failuresensoriq-train"])
def test_seed_corpora_hold_train_data_only(name):
    """C2: no dev or test record enters an index."""
    spec = CORPORA[name]
    chunks = spec.load()
    assert chunks
    key = {"maintnet-train": "maintnet", "maintie-train": "maintie", "failuresensoriq-train": "failuresensoriq"}[name]
    held = held_out_ids(key)
    if name == "maintnet-train":
        ids = {c.chunk_id.removeprefix("MN-") for c in chunks}
    elif name == "maintie-train":
        ids = {c.chunk_id for c in chunks}
    else:   # facts: check the questions they come from
        from rootline.agent.task_agent import FailureReasoningTask
        from rootline.datasets.tasks import fsiq_fact, fsiq_questions
        train = fsiq_questions("train")
        assert {c.chunk_id for c in chunks} == set(FailureReasoningTask()._facts)
        assert {(c.metadata["asset"], c.metadata["failure_mode"], c.metadata["sensor"], c.metadata["relevant"])
                for c in chunks} <= {fsiq_fact(q) for q in train}
        ids = {q.id for q in train}
    assert not ids & held
