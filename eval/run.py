"""Run the evaluation suites; each writes eval/results/<suite>_<split>_<UTC time>/.

    python -m eval.run --suite all                 # every suite on the test split (final reporting)
    python -m eval.run --suite diagnosis --split dev --limit 20     # development split, smoke run
    python -m eval.run --suite safety --systems agent,hybrid_rag
    python -m eval.run --suite retrieval --split dev --backend postgres --lexical fts

Suites: retrieval (D1), diagnosis (D1), extraction (D2), logs (D3), failure (D4), safety (D5),
systems (latency / tokens / cost collected from the other suites' latest runs), analysis (error
counts from the other suites' latest outputs). Temperature 0 and
LLM_SEED for answers; the agent's self-consistency samples use temperature 0.7 with seeds 1-3.
Model selection, thresholds and prompts come from train/dev only; the test split is only read here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rootline  # noqa: F401  (single-threaded OpenMP before torch / FAISS load)
from eval.suites import SUITES


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["all", *SUITES], default="all")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--systems", help="comma-separated subset of system names (safety, diagnosis, failure, extraction)")
    ap.add_argument("--limit", type=int, help="first N items only (smoke runs)")
    ap.add_argument("--workers", type=int, default=1, help="parallel items (1 keeps latency comparable)")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per million prompt tokens (safety suite)")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per million completion tokens (safety suite)")
    ap.add_argument("--backend", choices=["memory", "postgres"], default="memory",
                    help="retrieval, diagnosis, failure, safety: in-memory index or the Postgres store")
    ap.add_argument("--lexical", choices=["bm25", "fts"], default="bm25",
                    help="retrieval suite, postgres backend: lexical leg of the hybrid")
    ap.add_argument("--subsample", type=int, help="diagnosis / failure: a stratified subsample (by label, seed 0) "
                                                  "of the fixed sample; extraction: by gold relation count")
    ap.add_argument("--out", help="log runs here instead of eval/results (check runs)")
    args = ap.parse_args(argv)
    if args.out:
        import os
        os.environ["EVAL_RESULTS_DIR"] = str(Path(args.out).resolve())
    systems = args.systems.split(",") if args.systems else None
    for suite in SUITES if args.suite == "all" else (args.suite,):
        out = run_one(suite, args.split, args.limit, systems, args.workers, args.price_in, args.price_out,
                      args.backend, args.lexical, args.subsample)
        print(f"wrote {out}")


def run_one(suite: str, split: str = "test", limit: int | None = None, systems: list[str] | None = None,
            workers: int = 1, price_in: float = 0.0, price_out: float = 0.0, backend: str = "memory",
            lexical: str = "bm25", subsample: int | None = None) -> Path:
    """Run one suite and return its run directory (also used by the worker's evaluation jobs)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}")
    if suite == "retrieval":
        from eval.suites import retrieval
        return Path(retrieval.run(split, limit, backend=backend, lexical=lexical))
    if suite in ("diagnosis", "failure"):
        from eval.suites import tasks
        return Path(tasks.run(suite, split, limit, systems, workers, backend=backend, subsample=subsample))
    if suite == "extraction":
        from eval.suites import extraction
        return Path(extraction.run(split, limit, systems, workers, subsample=subsample))
    if suite == "logs":
        from eval.suites import logs
        return Path(logs.run(split))
    if suite == "safety":
        from eval.suites import safety
        return Path(safety.run(split, limit, systems, price_in, price_out, backend=backend))
    if suite == "systems":
        from eval.suites import systems as systems_suite
        return Path(systems_suite.run(split))
    from eval.suites import analysis
    return Path(analysis.run(split))


if __name__ == "__main__":
    main()
