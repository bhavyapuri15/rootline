"""Model gateway: the one path from the application to a language model (docs/DECISIONS.md D37).

`ModelGateway` wraps an `LLMClient` and adds
- a response cache keyed by the SHA-256 of the full request (model, model digest, prompts, decoding
  settings and seed), in Redis (shared by the API and the worker) or on disk (evaluation runs). The
  key format is the one the Phase 2-3 disk cache used, so `import-disk-cache` moves it into Redis;
- timeouts: each attempt is bounded by the client's HTTP timeout (LLM_TIMEOUT_S) and all attempts
  of one call by a deadline (LLM_DEADLINE_S);
- retries with exponential backoff (LLM_RETRIES, LLM_BACKOFF_S) for transient failures only
  (timeouts, connection errors, HTTP 429 and 5xx); a malformed request or response is not retried;
- token and cost accounting: every call is recorded with its usage, whether it came from the cache,
  its attempts and its cost (LLM_PRICE_IN / LLM_PRICE_OUT in USD per million tokens; 0 for a local
  model). `usage_summary` totals the calls of one agent run.

A failing cache never fails a call: it is logged and treated as a miss.

    python -m rootline.llm.gateway import-disk-cache [var/cache/llm]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from rootline.config import VAR_DIR, LLMSettings, redis_url
from rootline.llm.client import LLMClient, LLMError, LLMResponse, emit_call, get_llm, isolated_llm_calls

log = logging.getLogger(__name__)

DISK_CACHE_DIR = VAR_DIR / "cache" / "llm"
REDIS_PREFIX = "rootline:llm:"


def cache_key(model: str, model_digest: str | None, **request: Any) -> str:
    blob = json.dumps({"model": model, "digest": model_digest, **request}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class ResponseCache(Protocol):
    backend: str

    def get(self, key: str) -> LLMResponse | None: ...
    def put(self, key: str, response: LLMResponse) -> None: ...


class DiskCache:
    backend = "disk"

    def __init__(self, directory: Path = DISK_CACHE_DIR):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> LLMResponse | None:
        path = self.directory / f"{key}.json"
        return LLMResponse.model_validate_json(path.read_text()) if path.exists() else None

    def put(self, key: str, response: LLMResponse) -> None:
        path = self.directory / f"{key}.json"
        tmp = path.with_suffix(".part")
        tmp.write_text(response.model_dump_json())
        tmp.replace(path)

    def items(self) -> Iterator[tuple[str, str]]:
        for path in sorted(self.directory.glob("*.json")):
            yield path.stem, path.read_text()


class RedisCache:
    backend = "redis"

    def __init__(self, client: Any = None, url: str | None = None, ttl_s: int | None = None):
        if client is None:
            import redis

            client = redis.Redis.from_url(url or redis_url(), socket_timeout=2, socket_connect_timeout=2)
        self.client, self.ttl_s = client, ttl_s

    def get(self, key: str) -> LLMResponse | None:
        raw = self.client.get(REDIS_PREFIX + key)
        return LLMResponse.model_validate_json(raw) if raw else None

    def put(self, key: str, response: LLMResponse) -> None:
        self.client.set(REDIS_PREFIX + key, response.model_dump_json(), ex=self.ttl_s)

    def import_entries(self, entries: Iterator[tuple[str, str]], batch: int = 500) -> tuple[int, int]:
        """Copy (key, response JSON) pairs; existing keys are kept. Returns (read, written)."""
        read = written = 0
        pipe = self.client.pipeline(transaction=False)
        pending = 0
        for key, raw in entries:
            LLMResponse.model_validate_json(raw)          # refuse anything that is not a response
            pipe.set(REDIS_PREFIX + key, raw, nx=True, ex=self.ttl_s)
            read, pending = read + 1, pending + 1
            if pending >= batch:
                written += sum(bool(r) for r in pipe.execute())
                pending = 0
        if pending:
            written += sum(bool(r) for r in pipe.execute())
        return read, written


class ModelGateway:
    """An `LLMClient` with cache, deadline, retries with backoff and per-call cost accounting."""

    def __init__(self, inner: LLMClient, cache: ResponseCache | None = None, model_digest: str | None = None,
                 retries: int = 2, backoff_s: float = 0.5, max_backoff_s: float = 8.0, deadline_s: float = 180.0,
                 price_in: float = 0.0, price_out: float = 0.0, sleep: Callable[[float], None] = time.sleep):
        self.inner, self.cache, self.model_digest = inner, cache, model_digest
        self.provider, self.model = inner.provider, inner.model
        self.retries, self.backoff_s, self.max_backoff_s = retries, backoff_s, max_backoff_s
        self.deadline_s = deadline_s
        self.price_in, self.price_out = price_in, price_out
        self._sleep = sleep

    def __repr__(self) -> str:
        return (f"ModelGateway({self.inner!r}, cache={getattr(self.cache, 'backend', None)}, "
                f"retries={self.retries})")

    def cost(self, usage: dict[str, Any]) -> float:
        return (int(usage.get("prompt_tokens") or 0) * self.price_in
                + int(usage.get("completion_tokens") or 0) * self.price_out) / 1e6

    def _cache_get(self, key: str) -> LLMResponse | None:
        if self.cache is None:
            return None
        try:
            return self.cache.get(key)
        except Exception as exc:  # noqa: BLE001 - a cache outage must not fail the call
            log.warning("llm cache read failed: %s", type(exc).__name__)
            return None

    def _cache_put(self, key: str, response: LLMResponse) -> None:
        if self.cache is None:
            return
        try:
            self.cache.put(key, response)
        except Exception as exc:  # noqa: BLE001
            log.warning("llm cache write failed: %s", type(exc).__name__)

    def complete(self, system: str, user: str, *, max_tokens: int = 1200, temperature: float = 0.0,
                 json_mode: bool = False, seed: int | None = None) -> LLMResponse:
        key = cache_key(self.model, self.model_digest, system=system, user=user, max_tokens=max_tokens,
                        temperature=temperature, json_mode=json_mode, seed=seed)
        hit = self._cache_get(key)
        if hit is not None:
            # charged its original latency and tokens (so cached runs stay comparable), no new cost
            emit_call({"provider": hit.provider, "model": hit.model, "latency_ms": hit.latency_ms,
                       "usage": hit.usage, "cached": True, "cost_usd": 0.0, "attempts": 0})
            return hit
        start = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            with isolated_llm_calls() as inner_calls:
                try:
                    out = self.inner.complete(system, user, max_tokens=max_tokens, temperature=temperature,
                                              json_mode=json_mode, seed=seed)
                    error: LLMError | None = None
                except LLMError as exc:
                    error = exc
            for c in inner_calls:
                emit_call({**c, "attempt": attempt, "cost_usd": self.cost(c.get("usage") or {})})
            if error is None:
                self._cache_put(key, out)
                return out
            wait = min(self.max_backoff_s, self.backoff_s * 2 ** (attempt - 1)) * (1 + 0.1 * random.random())
            if (not error.retryable or attempt > self.retries
                    or time.monotonic() - start + wait > self.deadline_s):
                raise error
            log.info("llm call failed (%s); retry %d in %.2fs", error, attempt, wait)
            self._sleep(wait)


def usage_summary(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Totals for one run: calls (incl. failed attempts), cache hits, tokens and cost."""
    usage = [c.get("usage") or {} for c in calls]
    return {"llm_calls": len(calls), "cached_calls": sum(1 for c in calls if c.get("cached")),
            "failed_calls": sum(1 for c in calls if c.get("error")),
            "prompt_tokens": sum(int(u.get("prompt_tokens") or 0) for u in usage),
            "completion_tokens": sum(int(u.get("completion_tokens") or 0) for u in usage),
            "cost_usd": round(sum(float(c.get("cost_usd") or 0.0) for c in calls), 8)}


def response_cache(kind: str | None = None) -> ResponseCache | None:
    """LLM_CACHE = redis (default) | disk | none. Redis falls back to disk when it is unreachable."""
    kind = (kind or os.getenv("LLM_CACHE") or "redis").lower()
    if kind == "none":
        return None
    if kind == "disk":
        return DiskCache()
    if kind != "redis":
        raise ValueError("LLM_CACHE must be redis, disk or none")
    cache = RedisCache()
    try:
        cache.client.ping()
    except Exception as exc:  # noqa: BLE001
        log.warning("redis unavailable (%s); using the disk cache", type(exc).__name__)
        return DiskCache()
    return cache


def get_gateway(settings: LLMSettings | None = None, cache: ResponseCache | None | str = "env",
                model_digest: str | None | bool = True) -> ModelGateway | None:
    """The configured model behind the gateway, or None when no endpoint is configured."""
    settings = settings or LLMSettings()
    inner = get_llm(settings)
    if inner is None:
        return None
    if model_digest is True:
        from rootline.benchmark.runner import model_digest as served_digest

        model_digest = served_digest(settings)
    return ModelGateway(inner, response_cache() if cache == "env" else cache,  # type: ignore[arg-type]
                        model_digest=model_digest or None, retries=settings.retries, backoff_s=settings.backoff_s,
                        deadline_s=settings.deadline_s, price_in=settings.price_in, price_out=settings.price_out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import-disk-cache", help="copy the on-disk response cache into Redis")
    imp.add_argument("directory", nargs="?", type=Path, default=DISK_CACHE_DIR)
    args = ap.parse_args(argv)
    read, written = RedisCache().import_entries(DiskCache(args.directory).items())
    print(f"read {read} cached responses, wrote {written} new keys to Redis")


if __name__ == "__main__":
    main()
