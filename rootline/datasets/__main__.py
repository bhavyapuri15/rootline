"""python -m rootline.datasets {download,verify,split,check} [key ...]

download  fetch pinned raw files into var/datasets/raw/ and verify their SHA-256
verify    verify raw files against their pins
split     (re)build data/splits/<key>/ from the raw files
check     verify raw files, rebuild every split in memory and compare with data/splits/, and run
          the leakage checks
"""

from __future__ import annotations

import argparse
import sys

from rootline.datasets import leakage
from rootline.datasets.build import BUILDERS, check_split, download, verify_file
from rootline.datasets.registry import SOURCES
from rootline.datasets.splits import write_split


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rootline.datasets")
    ap.add_argument("command", choices=["download", "verify", "split", "check"])
    ap.add_argument("keys", nargs="*", help=f"datasets (default: all): {', '.join(SOURCES)}")
    args = ap.parse_args(argv)
    keys = args.keys or list(SOURCES)
    unknown = [k for k in keys if k not in SOURCES]
    if unknown:
        ap.error(f"unknown dataset(s): {unknown}")
    problems: list[str] = []
    for key in keys:
        src = SOURCES[key]
        if args.command == "download":
            for path in download(src):
                print(f"{key}: {path.name} ok")
            continue
        for f in src.files:
            verify_file(src, f)
        print(f"{key}: raw files match their SHA-256 pins")
        if args.command == "split":
            files, manifest = BUILDERS[key]()
            out = write_split(key, files, manifest)
            counts = {s: v["records"] for s, v in manifest["splits"].items()}
            print(f"{key}: wrote {out} {counts}")
        elif args.command == "check":
            found = check_split(key, BUILDERS[key]()) + leakage.split_problems(key) + leakage.text_problems(key)
            print(f"{key}: {'ok' if not found else f'{len(found)} problem(s)'}")
            problems += found
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
