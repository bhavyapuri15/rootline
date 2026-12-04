"""Phase 4 background jobs: validation, the RQ queue in Redis and a worker running them."""

from __future__ import annotations

import json
import uuid
import zlib

import pytest
from rq import Queue, SimpleWorker

from rootline import jobs
from rootline.db.models import IncidentRow
from rootline.db.store import Store
from rootline.retrieval.pg import PgKnowledgeIndex


@pytest.mark.parametrize("kind,params,error", [
    ("shell", {}, "unknown job kind"),
    ("ingest", {"corpus": "../etc"}, "corpus must be one of"),
    ("index", {"corpus": "kb", "extra": 1}, "unexpected parameters"),
    ("train", {"component": "everything"}, "component must be one of"),
    ("train", {"component": "calibrate", "datasets": ["test-split"]}, "datasets must be"),
    ("evaluate", {"suite": "diagnosis", "split": "train"}, "split must be dev or test"),
    ("evaluate", {"suite": "diagnosis", "limit": 0}, "positive integer"),
    ("evaluate", {"suite": "diagnosis", "limit": True}, "positive integer"),
    ("evaluate", {"suite": "diagnosis", "systems": "agent"}, "systems must be a list"),
])
def test_job_requests_are_validated(kind, params, error):
    with pytest.raises(ValueError, match=error):
        jobs.validate(kind, params)


def test_jobs_are_stored_as_json_not_pickle(queue):
    job = jobs.enqueue("index", {"corpus": "kb"}, requested_by="r.view", queue=queue)
    raw = queue.connection.hget(f"rq:job:{job}", "data")
    assert json.loads(zlib.decompress(raw)) is not None          # plain JSON; a pickle would not parse


def test_evaluation_jobs_default_to_the_dev_split():
    assert jobs.validate("evaluate", {"suite": "logs"}) == {"suite": "logs", "split": "dev"}


@pytest.fixture()
def queue():
    conn = jobs.redis_connection()
    q = jobs.get_queue(f"rootline-test-{uuid.uuid4().hex}", conn)
    yield q
    q.empty()
    q.delete(delete_jobs=True)


def run_queue(q: Queue) -> None:
    SimpleWorker([q], connection=q.connection, serializer=jobs.serializer()).work(burst=True, with_scheduler=False)


def test_a_worker_runs_an_index_job_and_reports_it(pg_url, monkeypatch, queue):
    monkeypatch.setenv("ROOTLINE_DB_URL", pg_url)
    store = Store(pg_url)
    with store.Session.begin() as s:          # an approved incident the index has not seen yet
        s.add(IncidentRow(incident_id="INC-HJOB00001", machine_id="CNC-SP-02", error_code="E-SPN-115",
                          symptoms=["clamp force 13 kN after the spring stack aged"], log_excerpt="",
                          root_cause_id="RC-SPN-DRAWBAR-SPRING", root_cause="Drawbar spring stack fatigued",
                          resolution="Replaced the spring stack", trusted=True,
                          provenance="human:r.view via report RPT-job"))
    job_id = jobs.enqueue("index", {"corpus": "kb"}, "r.view", store=store, queue=queue)
    assert jobs.job_status(job_id)["status"] == "queued"
    run_queue(queue)
    status = jobs.job_status(job_id)
    assert status["status"] == "finished" and status["requested_by"] == "r.view"
    assert status["result"]["added"] == ["INC-HJOB00001"] and status["result"]["hnsw_indexes"] == ["ix_hnsw_kb_base"]
    assert PgKnowledgeIndex(store.engine, "kb").get("INC-HJOB00001") is not None
    actions = {a["action"] for a in store.list_audit(limit=1000)}
    assert {"enqueue_job", "reindex_corpus"} <= actions
    store.engine.dispose()


def test_failed_jobs_report_their_error(pg_url, monkeypatch, queue):
    monkeypatch.setenv("ROOTLINE_DB_URL", pg_url)
    job_id = jobs.enqueue("index", {"corpus": "maintie-train"}, "r.view", queue=queue)   # not seeded in tests
    run_queue(queue)
    status = jobs.job_status(job_id)
    assert status["status"] == "failed" and "unknown corpus" in status["error"]
    with pytest.raises(KeyError):
        jobs.job_status("no-such-job")
