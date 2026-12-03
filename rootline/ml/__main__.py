"""python -m rootline.ml {retriever,rerank,logs,calibrate} - train/evaluate on train and dev only."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rootline.ml", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retriever", help="M1: fine-tune the retriever on D1 train, select on dev")
    sub.add_parser("rerank", help="M2: hybrid retrieval with/without the cross-encoder on D1 dev")
    sub.add_parser("logs", help="M3: Drain3 templates + event counts, LR and LightGBM on D3 train/dev")
    cal = sub.add_parser("calibrate", help="M4: agent signals on D1/D4 dev, logistic calibration")
    cal.add_argument("datasets", nargs="*", default=["maintnet", "failuresensoriq"])
    cal.add_argument("--limit", type=int, default=None, help="first n dev items only (smoke runs)")
    cal.add_argument("--workers", type=int, default=1)
    re_ = sub.add_parser("reanalyse", help="M4: recompute metrics from a logged run's outputs (no model calls)")
    re_.add_argument("run_dir")
    args = ap.parse_args(argv)

    if args.cmd == "retriever":
        from rootline.ml.retriever import run_finetune
        print(run_finetune())
    elif args.cmd == "rerank":
        from rootline.ml.retriever import run_rerank_ablation
        print(run_rerank_ablation())
    elif args.cmd == "logs":
        from rootline.ml.logs import run_training
        print(run_training())
    elif args.cmd == "calibrate":
        from rootline.ml.calibration import run_calibration
        for ds in args.datasets:
            print(run_calibration(ds, limit=args.limit, workers=args.workers))
    elif args.cmd == "reanalyse":
        from pathlib import Path

        from rootline.ml.calibration import reanalyse
        print(reanalyse(Path(args.run_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
