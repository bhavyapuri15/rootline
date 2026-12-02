"""Run the full evaluation: all systems on the test split, results in eval/results/<timestamp>/.

    python -m eval.run                       # test split, every system (final reporting)
    python -m eval.run --split dev           # development split: tuning happens here only
    python -m eval.run --systems agent,hybrid_rag --limit 3 --split dev
    python -m eval.run --offline             # only the non-LLM reference system

Temperature 0 and LLM_SEED (default 0) for every model call; prompt nonces are fixed per case.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rootline  # noqa: F401  (single-threaded OpenMP before torch / FAISS load)
from rootline.benchmark.runner import RESULTS_DIR, format_table, run_suite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--systems", help="comma-separated subset of system names")
    ap.add_argument("--limit", type=int, help="first N cases only (smoke runs)")
    ap.add_argument("--offline", action="store_true", help="skip every LLM-based system")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per million prompt tokens (0 = local model)")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per million completion tokens")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    out = run_suite(split=args.split, systems=args.systems.split(",") if args.systems else None, limit=args.limit,
                    out_root=args.out, offline=args.offline, price_in=args.price_in, price_out=args.price_out,
                    note=args.note)
    print(f"\nwrote {out}\n")
    print(format_table(out))


if __name__ == "__main__":
    main()
