"""Central paths and settings. Secrets are read from the environment / .env only."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"          # knowledge-base sources; data/splits/ holds split ids and hashes only
MANUALS_DIR = DATA_DIR / "manuals"
INCIDENTS_FILE = DATA_DIR / "incidents.json"
CATALOG_FILE = DATA_DIR / "catalog.json"
EVAL_DIR = ROOT / "eval"          # evaluation cases: must never be ingested
VAR_DIR = ROOT / "var"            # git-ignored runtime state

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"   # Hugging Face commit (pinned download)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RRF_K = 60

MODELS_DIR = VAR_DIR / "models"   # trained weights (git-ignored)
FINETUNED_RETRIEVER_DIR = MODELS_DIR / "retriever-maintnet"
LOG_DETECTOR_DIR = MODELS_DIR / "log-anomaly-hdfs"
CALIBRATION_DIR = MODELS_DIR / "calibration"

load_dotenv(ROOT / ".env", override=False)


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""), repr=False)
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "60")))
    seed: int = field(default_factory=lambda: int(os.getenv("LLM_SEED", "0")))
    # model gateway (rootline/llm/gateway.py): retries for transient failures, total deadline per
    # call, prices in USD per million tokens (0 for a local model)
    retries: int = field(default_factory=lambda: int(os.getenv("LLM_RETRIES", "2")))
    backoff_s: float = field(default_factory=lambda: float(os.getenv("LLM_BACKOFF_S", "0.5")))
    deadline_s: float = field(default_factory=lambda: float(os.getenv("LLM_DEADLINE_S", "180")))
    price_in: float = field(default_factory=lambda: float(os.getenv("LLM_PRICE_IN", "0")))
    price_out: float = field(default_factory=lambda: float(os.getenv("LLM_PRICE_OUT", "0")))

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)


EMBEDDING_DIM = 384               # all-MiniLM-L6-v2 and the fine-tuned M1 model


def db_url() -> str:
    """Postgres 16 + pgvector (docs/DECISIONS.md D34). ROOTLINE_DB_URL wins; otherwise the Compose
    database published on 127.0.0.1:5433 with the password from .env."""
    url = os.getenv("ROOTLINE_DB_URL")
    if url:
        return url
    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("set ROOTLINE_DB_URL or POSTGRES_PASSWORD (see .env.example)")
    return f"postgresql+psycopg://rootline:{password}@127.0.0.1:5433/rootline"


def redis_url() -> str:
    return os.getenv("ROOTLINE_REDIS_URL") or "redis://127.0.0.1:6380/0"


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False
