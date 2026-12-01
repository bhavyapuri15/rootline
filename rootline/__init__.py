"""Rootline: evidence-grounded decision support for industrial fault diagnosis (synthetic-data prototype)."""

import os as _os

# FAISS and torch each ship an OpenMP runtime on macOS; running both multi-threaded in one process
# segfaults. One OpenMP thread is plenty for a KB of a few hundred chunks.
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"
