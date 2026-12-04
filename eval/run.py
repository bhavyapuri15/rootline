"""Run the evaluation suites; each writes eval/results/<suite>_<split>_<UTC time>/.

    python -m eval.run --suite all                 # every suite on the test split (final reporting)
    python -m eval.run --suite diagnosis --split dev --limit 20     # development split, smoke run
    python -m eval.run --suite safety --systems agent,hybrid_rag

Suites: retrieval (D1), diagnosis (D1), extraction (D2), logs (D3), failure (D4), safety (D5),
systems (latency / tokens / cost collected from the other suites' latest runs), analysis (error
counts from the other suites' latest outputs). Temperature 0 and
LLM_SEED for answers; the agent's self-consistency samples use temperature 0.7 with seeds 1-3.
Model selection, thresholds and prompts come from train/dev only; the test split is only read here.
"""

from __future__ import annotations

import argparse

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
    args = ap.parse_args(argv)
    systems = args.systems.split(",") if args.systems else None
    for suite in SUITES if args.suite == "all" else (args.suite,):
        if suite == "retrieval":
            from eval.suites import retrieval
            out = retrieval.run(args.split, args.limit)
        elif suite in ("diagnosis", "failure"):
            from eval.suites import tasks
            out = tasks.run(suite, args.split, args.limit, systems, args.workers)
        elif suite == "extraction":
            from eval.suites import extraction
            out = extraction.run(args.split, args.limit, systems, args.workers)
        elif suite == "logs":
            from eval.suites import logs
            out = logs.run(args.split)
        elif suite == "safety":
            from eval.suites import safety
            out = safety.run(args.split, args.limit, systems, args.price_in, args.price_out)
        elif suite == "systems":
            from eval.suites import systems as systems_suite
            out = systems_suite.run(args.split)
        else:
            from eval.suites import analysis
            out = analysis.run(args.split)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
