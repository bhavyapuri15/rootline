"""Fixed-window rate limiting in Redis (docs/DECISIONS.md D39), shared by every API process.

A request is counted under `<prefix>:<scope>:<identity>:<window start>` with INCR and the key
expires with its window. Limits per minute come from the environment:

| scope    | identity        | default | env                         |
|----------|-----------------|---------|-----------------------------|
| login    | client address  | 10      | ROOTLINE_RATE_LOGIN_PER_MIN |
| diagnose | user            | 20      | ROOTLINE_RATE_DIAGNOSE_PER_MIN |
| api      | user            | 300     | ROOTLINE_RATE_API_PER_MIN   |

When Redis cannot be reached the request is let through and the outage is logged (availability of
decision support is preferred over strict limits; the API is not public).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_LIMITS = {"login": 10, "diagnose": 20, "api": 300}


def limits_from_env() -> dict[str, int]:
    return {scope: int(os.getenv(f"ROOTLINE_RATE_{scope.upper()}_PER_MIN") or default)
            for scope, default in DEFAULT_LIMITS.items()}


@dataclass
class Decision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int


class RateLimiter:
    def __init__(self, client: Any = None, prefix: str = "rootline:rl", limits: dict[str, int] | None = None,
                 window_s: int = 60):
        if client is None:
            import redis

            from rootline.config import redis_url

            client = redis.Redis.from_url(redis_url(), socket_timeout=1, socket_connect_timeout=1)
        self.client, self.prefix, self.window_s = client, prefix, window_s
        self.limits = limits or limits_from_env()

    def hit(self, scope: str, identity: str, now: float | None = None) -> Decision:
        limit = self.limits[scope]
        now = time.time() if now is None else now
        start = int(now // self.window_s) * self.window_s
        key = f"{self.prefix}:{scope}:{identity}:{start}"
        try:
            pipe = self.client.pipeline()
            pipe.incr(key)
            pipe.expire(key, self.window_s + 1)
            count = int(pipe.execute()[0])
        except Exception as exc:  # noqa: BLE001 - fail open, see the module docstring
            log.warning("rate limiter unavailable (%s); request allowed", type(exc).__name__)
            return Decision(True, limit, limit, 0)
        retry = max(1, int(start + self.window_s - now))
        return Decision(count <= limit, limit, max(0, limit - count), retry if count > limit else 0)
