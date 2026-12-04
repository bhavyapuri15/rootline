"""Background jobs on an RQ queue in Redis (docs/DECISIONS.md D36), run by `python -m rootline.worker`.

- ingest(corpus): load one corpus from its dataset (train data only), embed it and write it.
- index(corpus): rebuild the corpus's BM25 statistics and HNSW indexes; for `kb`, first add the
  approved incidents that are not indexed yet.
- train(component, datasets, limit): train / select a component on train and dev (rootline.ml).
- evaluate(suite, split, limit, systems): run one evaluation suite (eval.run); dev by default.

Every enqueue is audited with the user who asked for it. Jobs take plain JSON parameters, which are
validated before anything is queued.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

from rootline.config import db_url, redis_url

QUEUE = "rootline"
TIMEOUTS = {"ingest": timedelta(hours=1), "index": timedelta(minutes=30), "train": timedelta(hours=12),
            "evaluate": timedelta(hours=24)}
TRAIN_COMPONENTS = ("retriever", "rerank", "logs", "calibrate")


def redis_connection() -> Any:
    import redis

    return redis.Redis.from_url(redis_url())


def serializer() -> Any:
    """JSON, not RQ's default pickle: nothing read back from Redis (jobs, results) can run code."""
    from rq.serializers import JSONSerializer

    return JSONSerializer


def get_queue(name: str = QUEUE, connection: Any = None) -> Any:
    from rq import Queue

    return Queue(name, connection=connection or redis_connection(), serializer=serializer())


# ---- job functions (run in the worker) ------------------------------------------------------------

def ingest(corpus: str) -> dict[str, Any]:
    from rootline.seed import seed

    lines: list[str] = []
    counts = seed(db_url(), [corpus], progress=lines.append)
    return {"corpus": corpus, "chunks": counts[corpus], "log": lines}


def index(corpus: str) -> dict[str, Any]:
    from sqlalchemy import text

    from rootline.db.store import Store, chunks_for_incidents
    from rootline.retrieval.pg import PgKnowledgeIndex, hnsw_name, refresh_bm25

    store = Store(db_url())
    added: list[str] = []
    if corpus == "kb":
        pg = PgKnowledgeIndex(store.engine, corpus)
        have = {c.chunk_id for c in pg.chunks}
        todo = [inc for inc in store.approved_incidents() if inc["incident_id"] not in have]
        for inc in todo:
            added += [c.chunk_id for c in pg.add(chunks_for_incidents([inc]))]
    with store.engine.begin() as conn:
        if conn.execute(text("SELECT count(*) FROM kb_corpora WHERE corpus = :c"), {"c": corpus}).scalar_one() == 0:
            raise ValueError(f"unknown corpus {corpus!r}")
        refresh_bm25(conn, corpus)
        embedders = [r[0] for r in conn.execute(text("SELECT DISTINCT embedder FROM kb_embeddings "
                                                     "WHERE corpus = :c ORDER BY 1"), {"c": corpus})]
        hnsw = [hnsw_name(corpus, e) for e in embedders]    # names are checked against a strict pattern
        for name in hnsw:
            conn.execute(text(f"REINDEX INDEX {name}"))
    store.audit("system", "reindex_corpus", "corpus", corpus, "job:index", added=added, hnsw=hnsw)
    return {"corpus": corpus, "added": added, "hnsw_indexes": hnsw}


def train(component: str, datasets: list[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    runs: list[str] = []
    if component == "retriever":
        from rootline.ml.retriever import run_finetune
        runs.append(str(run_finetune()))
    elif component == "rerank":
        from rootline.ml.retriever import run_rerank_ablation
        runs.append(str(run_rerank_ablation()))
    elif component == "logs":
        from rootline.ml.logs import run_training
        runs.append(str(run_training()))
    else:
        from rootline.ml.calibration import run_calibration
        runs += [str(run_calibration(ds, limit=limit)) for ds in datasets or ["maintnet", "failuresensoriq"]]
    return {"component": component, "runs": runs}


def evaluate(suite: str, split: str = "dev", limit: int | None = None,
             systems: list[str] | None = None) -> dict[str, Any]:
    from eval.run import run_one

    return {"suite": suite, "split": split, "run": str(run_one(suite, split, limit, systems))}


JOBS: dict[str, Callable[..., dict[str, Any]]] = {"ingest": ingest, "index": index, "train": train,
                                                  "evaluate": evaluate}


def validate(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """Check a job request; returns the keyword arguments for the job function."""
    from eval.suites import SUITES
    from rootline.seed import CORPORA

    allowed = {"ingest": {"corpus"}, "index": {"corpus"}, "train": {"component", "datasets", "limit"},
               "evaluate": {"suite", "split", "limit", "systems"}}
    if kind not in allowed:
        raise ValueError(f"unknown job kind {kind!r}; one of {', '.join(allowed)}")
    extra = set(params) - allowed[kind]
    if extra:
        raise ValueError(f"unexpected parameters for {kind}: {', '.join(sorted(extra))}")
    limit = params.get("limit")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be a positive integer")
    if kind in ("ingest", "index"):
        if params.get("corpus") not in CORPORA:
            raise ValueError(f"corpus must be one of {', '.join(CORPORA)}")
    elif kind == "train":
        if params.get("component") not in TRAIN_COMPONENTS:
            raise ValueError(f"component must be one of {', '.join(TRAIN_COMPONENTS)}")
        ds = params.get("datasets")
        if ds is not None and (not isinstance(ds, list) or not set(ds) <= {"maintnet", "failuresensoriq"}):
            raise ValueError("datasets must be a list of maintnet / failuresensoriq")
    else:
        if params.get("suite") not in SUITES:
            raise ValueError(f"suite must be one of {', '.join(SUITES)}")
        if params.setdefault("split", "dev") not in ("dev", "test"):
            raise ValueError("split must be dev or test")
        sy = params.get("systems")
        if sy is not None and (not isinstance(sy, list) or not all(isinstance(x, str) for x in sy)):
            raise ValueError("systems must be a list of names")
    return dict(params)


def enqueue(kind: str, params: dict[str, Any], requested_by: str, store: Any = None, queue: Any = None) -> str:
    kwargs = validate(kind, dict(params))
    q = queue or get_queue()
    job = q.enqueue(JOBS[kind], kwargs=kwargs, job_timeout=int(TIMEOUTS[kind].total_seconds()),
                    result_ttl=7 * 24 * 3600, failure_ttl=7 * 24 * 3600,
                    meta={"kind": kind, "requested_by": requested_by, "params": kwargs})
    if store is not None:
        store.audit(f"human:{requested_by}", "enqueue_job", "job", job.id, f"user:{requested_by}", kind=kind,
                    params=kwargs)
    return str(job.id)


def job_status(job_id: str, connection: Any = None) -> dict[str, Any]:
    from rq.exceptions import NoSuchJobError
    from rq.job import Job

    try:
        job = Job.fetch(job_id, connection=connection or redis_connection(), serializer=serializer())
    except NoSuchJobError:
        raise KeyError(job_id) from None
    status = job.get_status(refresh=True)
    latest = job.latest_result() if status == "failed" else None
    exc = latest.exc_string if latest is not None else None

    def iso(t: Any) -> str | None:
        return t.isoformat() if t else None

    return {"job_id": job.id, "kind": job.meta.get("kind"), "requested_by": job.meta.get("requested_by"),
            "params": job.meta.get("params"), "status": str(getattr(status, "value", status)),
            "enqueued_at": iso(job.enqueued_at), "started_at": iso(job.started_at), "ended_at": iso(job.ended_at),
            "result": job.return_value() if status == "finished" else None,
            "error": exc.strip().splitlines()[-1][:500] if exc else None}
