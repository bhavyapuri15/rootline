"""The background worker: `python -m rootline.worker` (the `worker` service in compose.yaml).

Runs the jobs of rootline/jobs.py from the Redis queue. `--burst` exits when the queue is empty.
"""

from __future__ import annotations

import argparse

import rootline  # noqa: F401  (single-threaded OpenMP before torch loads)
from rootline.jobs import QUEUE, get_queue, redis_connection, serializer
from rootline.observability import configure_logging


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue", default=QUEUE)
    ap.add_argument("--burst", action="store_true", help="exit when the queue is empty")
    args = ap.parse_args(argv)
    configure_logging("worker")
    from rq import Worker

    conn = redis_connection()
    worker = Worker([get_queue(args.queue, conn)], connection=conn, serializer=serializer())
    worker.work(burst=args.burst, with_scheduler=False)


if __name__ == "__main__":
    main()
