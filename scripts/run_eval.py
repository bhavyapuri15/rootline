"""Run the evaluation and log results to eval/results/ (synthetic data).

    python scripts/run_eval.py --split dev                 # development: thresholds and prompts are set here
    python scripts/run_eval.py --split test                # final reporting only, never for tuning
    python scripts/run_eval.py --split dev --retriever bm25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rootline.agent import build_agent  # noqa: E402
from rootline.evaluation import run_evaluation  # noqa: E402
from rootline.llm import get_llm  # noqa: E402
from rootline.retrieval import KnowledgeIndex, load_knowledge_base  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--retriever", choices=["bm25", "vector", "hybrid"], default="hybrid")
    ap.add_argument("--offline", action="store_true", help="use the deterministic components even if an LLM is set")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    # the evaluation KB is the curated seed KB only: approved runtime incidents are not included
    index = KnowledgeIndex(load_knowledge_base())
    agent = build_agent(index, llm=None if args.offline else get_llm(), retriever=args.retriever)
    path = run_evaluation(agent, args.split, note=args.note)
    metrics = json.loads(path.read_text())["metrics"]
    print(f"wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "by_category"}, indent=2))


if __name__ == "__main__":
    main()
