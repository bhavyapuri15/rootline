"""Check that two evaluation runs agree: `python -m eval.compare eval/results/<a> eval/results/<b>`.

Compares every deterministic metric and every per-case prediction; latency is wall-clock and is
reported separately, not compared.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rootline.benchmark.runner import SUITE_MARKER, compare


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    diffs = compare(a, b)
    for d in diffs:
        print("DIFF", d)
    ma, mb = (json.loads((p / SUITE_MARKER).read_text())["systems"] for p in (a, b))
    for name in ma:
        if name in mb:
            la, lb = ma[name]["metrics"]["latency_ms_mean"], mb[name]["metrics"]["latency_ms_mean"]
            print(f"latency {name}: {la} ms vs {lb} ms")
    print("identical deterministic metrics" if not diffs else f"{len(diffs)} differences")
    raise SystemExit(1 if diffs else 0)


if __name__ == "__main__":
    main()
