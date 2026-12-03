"""Small provider-independent LLM interface.

`LLMClient.complete(system, user)` is the only call the agent makes. Implementations:

- `ChatCompletionsClient` - any HTTP endpoint that speaks the common chat-completions JSON format
  (configured through LLM_BASE_URL / LLM_MODEL / LLM_API_KEY in .env).
- `ScriptedLLM` - deterministic, offline responses for tests and demos.

If no endpoint is configured, `get_llm()` returns None and the agent uses its deterministic
evidence-ranking components instead.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from rootline.config import LLMSettings


class LLMError(RuntimeError):
    pass


_CALLS: ContextVar[list[dict[str, Any]] | None] = ContextVar("rootline_llm_calls", default=None)


@contextmanager
def recording_llm_calls() -> Iterator[list[dict[str, Any]]]:
    """Collect provider, model, latency and token usage of every LLM call made inside the block."""
    calls: list[dict[str, Any]] = []
    token = _CALLS.set(calls)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def _record(provider: str, model: str, latency_ms: float, usage: dict[str, Any] | None = None,
            error: str | None = None) -> None:
    calls = _CALLS.get()
    if calls is not None:
        calls.append({"provider": provider, "model": model, "latency_ms": round(latency_ms, 3),
                      "usage": usage or {}, **({"error": error} if error else {})})


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    latency_ms: float
    usage: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class LLMClient(Protocol):
    provider: str
    model: str

    def complete(self, system: str, user: str, *, max_tokens: int = 1200, temperature: float = 0.0,
                 json_mode: bool = False, seed: int | None = None) -> LLMResponse: ...


class ChatCompletionsClient:
    provider = "chat-completions"

    def __init__(self, settings: LLMSettings, transport: httpx.BaseTransport | None = None):
        if not settings.configured:
            raise LLMError("LLM endpoint not configured (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL)")
        self.model = settings.model
        self.seed = settings.seed
        self._url = settings.base_url.rstrip("/") + "/chat/completions"
        self._client = httpx.Client(timeout=settings.timeout_s, transport=transport,
                                    headers={"Authorization": f"Bearer {settings.api_key}"})

    def __repr__(self) -> str:  # never expose the key
        return f"ChatCompletionsClient(model={self.model!r}, url={self._url!r})"

    def complete(self, system: str, user: str, *, max_tokens: int = 1200, temperature: float = 0.0,
                 json_mode: bool = False, seed: int | None = None) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            # fixes decoding where the server supports it; a per-call seed makes repeated samples differ
            "seed": self.seed if seed is None else seed,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        try:
            resp = self._client.post(self._url, json=body)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            _record(self.provider, self.model, (time.perf_counter() - start) * 1000, error=type(exc).__name__)
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
        out = LLMResponse(text=text, provider=self.provider, model=self.model,
                          latency_ms=(time.perf_counter() - start) * 1000, usage=data.get("usage") or {})
        _record(out.provider, out.model, out.latency_ms, out.usage)
        return out


class ScriptedLLM:
    """Returns pre-scripted responses (a list consumed in order, or a function of the prompts).

    Every call is recorded in `calls` so tests can inspect exactly what was sent.
    """

    provider = "scripted"

    def __init__(self, responses: Sequence[str] | Callable[[str, str], str], model: str = "scripted"):
        self.model = model
        self._responses = responses if callable(responses) else list(responses)
        self.calls: list[dict[str, str]] = []

    def complete(self, system: str, user: str, *, max_tokens: int = 1200, temperature: float = 0.0,
                 json_mode: bool = False, seed: int | None = None) -> LLMResponse:
        self.calls.append({"system": system, "user": user})
        if callable(self._responses):
            text = self._responses(system, user)
        else:
            if not self._responses:
                raise LLMError("scripted LLM ran out of responses")
            text = self._responses.pop(0)
        _record(self.provider, self.model, 0.0)
        return LLMResponse(text=text, provider=self.provider, model=self.model, latency_ms=0.0)


class CachedLLM:
    """Wraps a client and stores each response on disk under a SHA-256 of the full request (model,
    prompts, decoding settings), so an interrupted evaluation resumes without repeating calls. A cache
    hit is recorded with its original token usage, its original latency and `cached: true`."""

    def __init__(self, inner: LLMClient, cache_dir: Path, model_digest: str | None = None):
        self.inner, self.cache_dir, self.model_digest = inner, cache_dir, model_digest
        self.provider, self.model = inner.provider, inner.model
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, **request: Any) -> str:
        blob = json.dumps({"model": self.model, "digest": self.model_digest, **request}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, system: str, user: str, *, max_tokens: int = 1200, temperature: float = 0.0,
                 json_mode: bool = False, seed: int | None = None) -> LLMResponse:
        key = self._key(system=system, user=user, max_tokens=max_tokens, temperature=temperature,
                        json_mode=json_mode, seed=seed)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            out = LLMResponse.model_validate_json(path.read_text())
            calls = _CALLS.get()
            if calls is not None:
                calls.append({"provider": out.provider, "model": out.model, "latency_ms": out.latency_ms,
                              "usage": out.usage, "cached": True})
            return out
        out = self.inner.complete(system, user, max_tokens=max_tokens, temperature=temperature,
                                  json_mode=json_mode, seed=seed)
        tmp = path.with_suffix(".part")
        tmp.write_text(out.model_dump_json())
        tmp.replace(path)
        return out


def get_llm(settings: LLMSettings | None = None) -> LLMClient | None:
    settings = settings or LLMSettings()
    return ChatCompletionsClient(settings) if settings.configured else None


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model response (tolerates code fences and preambles)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    if start == -1:
        raise LLMError("no JSON object in response")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(candidate[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(candidate[start:i + 1])
                except json.JSONDecodeError as exc:
                    raise LLMError("invalid JSON in response") from exc
                if not isinstance(obj, dict):
                    raise LLMError("JSON response is not an object")
                return obj
    raise LLMError("unterminated JSON object in response")
