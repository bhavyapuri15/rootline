"""Real-world datasets D1-D4: pinned sources, deterministic splits and leakage guards.

Raw files: var/datasets/raw/<key>/ (git-ignored). Split files: data/splits/<key>/ (ids and hashes
only). Datasheets: docs/DATASETS.md. CLI: `python -m rootline.datasets {download,verify,split,check}`.
"""

from rootline.datasets.leakage import DatasetLeakageError, assert_train_only, held_out_ids
from rootline.datasets.registry import SOURCES
from rootline.datasets.splits import SPLITS, read_split_ids

__all__ = ["SOURCES", "SPLITS", "DatasetLeakageError", "assert_train_only", "held_out_ids", "read_split_ids"]
