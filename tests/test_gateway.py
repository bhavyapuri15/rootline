"""Model gateway (Phase 4): cache, retries with backoff, deadline, token and cost accounting."""

from __future__ import annotations

import hashlib
import json
import uuid

import httpx
import pytest

from rootline.config import LLMSettings
from rootline.llm.client import CachedLLM, ChatCompletionsClient, LLMError, LLMResponse, recording_llm_calls
from rootline.llm.gateway import DiskCache, ModelGateway, RedisCache, cache_key, usage_summary


class FlakyLLM:
    """Fails with the given errors first, then answers; records every attempt like a real client."""

    provider, model = "fake", "m"

    def __init__(self, errors: list[LLMError] | None = None, usage: dict | None = None):
        self.errors = list(errors or [])
        self.usage = usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        self.calls = 0

    def complete(self, system, user, *, max_tokens=1200, temperature=0.0, json_mode=False, seed=None):
        from rootline.llm.client import _record

        self.calls += 1
        if self.errors:
            _record(self.provider, self.model, 5.0, error="Boom")
            raise self.errors.pop(0)
        _record(self.provider, self.model, 7.0, self.usage)
        return LLMResponse(text=f"answer to {user}", provider=self.provider, model=self.model, latency_ms=7.0,
                           usage=self.usage)


def test_cache_hit_skips_the_model_and_is_charged_no_new_cost(tmp_path):
    inner = FlakyLLM()
    gw = ModelGateway(inner, DiskCache(tmp_path), model_digest="d1", price_in=2.0, price_out=10.0)
    with recording_llm_calls() as calls:
        first = gw.complete("s", "u", seed=3)
        second = gw.complete("s", "u", seed=3)
        gw.complete("s", "u", seed=4)                       # a different seed is a different request
    assert inner.calls == 2 and first == second
    assert [c.get("cached", False) for c in calls] == [False, True, False]
    assert calls[0]["cost_usd"] == pytest.approx((100 * 2.0 + 20 * 10.0) / 1e6) and calls[1]["cost_usd"] == 0.0
    total = usage_summary(calls)
    assert total["llm_calls"] == 3 and total["cached_calls"] == 1 and total["prompt_tokens"] == 300
    assert total["cost_usd"] == pytest.approx(2 * 400 / 1e6)


def test_transient_failures_are_retried_with_exponential_backoff():
    waits: list[float] = []
    inner = FlakyLLM([LLMError("timeout", retryable=True), LLMError("503", retryable=True)])
    gw = ModelGateway(inner, None, retries=2, backoff_s=0.5, sleep=waits.append)
    with recording_llm_calls() as calls:
        assert gw.complete("s", "u").text == "answer to u"
    assert inner.calls == 3
    assert 0.5 <= waits[0] <= 0.55 and 1.0 <= waits[1] <= 1.1               # 0.5 s, 1 s (+ <=10% jitter)
    assert [c.get("attempt") for c in calls] == [1, 2, 3] and usage_summary(calls)["failed_calls"] == 2


def test_permanent_failures_and_exhausted_retries_raise():
    inner = FlakyLLM([LLMError("bad request", retryable=False)])
    with pytest.raises(LLMError, match="bad request"):
        ModelGateway(inner, None, sleep=lambda s: None).complete("s", "u")
    assert inner.calls == 1
    inner = FlakyLLM([LLMError("x", retryable=True)] * 3)
    with pytest.raises(LLMError):
        ModelGateway(inner, None, retries=2, sleep=lambda s: None).complete("s", "u")
    assert inner.calls == 3
    inner = FlakyLLM([LLMError("x", retryable=True)] * 3)                    # the deadline stops retrying
    with pytest.raises(LLMError):
        ModelGateway(inner, None, retries=5, backoff_s=10.0, deadline_s=1.0, sleep=lambda s: None).complete("s", "u")
    assert inner.calls == 1


def test_a_failing_cache_does_not_fail_the_call():
    class Broken:
        backend = "broken"

        def get(self, key):
            raise ConnectionError("down")

        def put(self, key, response):
            raise ConnectionError("down")

    assert ModelGateway(FlakyLLM(), Broken()).complete("s", "u").text == "answer to u"


def test_cache_keys_match_the_phase3_disk_cache(tmp_path):
    """The Phase 2-3 runs cached responses under this key; the gateway must find them."""
    request = dict(system="s", user="u", max_tokens=200, temperature=0.0, json_mode=True, seed=0)
    old = hashlib.sha256(json.dumps({"model": "m", "digest": "d", **request}, sort_keys=True).encode()).hexdigest()
    assert cache_key("m", "d", **request) == old
    resp = LLMResponse(text="cached", provider="p", model="m", latency_ms=1.0)
    (tmp_path / f"{old}.json").write_text(resp.model_dump_json())
    inner = FlakyLLM()
    assert CachedLLM(inner, tmp_path, "d").complete("s", "u", max_tokens=200, json_mode=True, seed=0).text == "cached"
    assert inner.calls == 0


def test_chat_client_marks_transient_errors_retryable():
    s = LLMSettings(api_key="k", base_url="https://llm.invalid/v1", model="m")
    for status, retryable in ((500, True), (503, True), (429, True), (400, False), (401, False)):
        client = ChatCompletionsClient(s, transport=httpx.MockTransport(lambda r, st=status: httpx.Response(st)))
        with pytest.raises(LLMError) as err:
            client.complete("s", "u")
        assert err.value.retryable is retryable, status

    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError) as err:
        ChatCompletionsClient(s, transport=httpx.MockTransport(timeout)).complete("s", "u")
    assert err.value.retryable
    bad = ChatCompletionsClient(s, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"x": 1})))
    with pytest.raises(LLMError) as err:
        bad.complete("s", "u")
    assert not err.value.retryable


def test_nested_recorders_see_every_call():
    gw = ModelGateway(FlakyLLM(), None)
    with recording_llm_calls() as run_calls:
        with recording_llm_calls() as node_calls:
            gw.complete("s", "a")
        gw.complete("s", "b")
    assert len(node_calls) == 1 and len(run_calls) == 2


def test_redis_cache_round_trip_and_disk_import(tmp_path):
    import redis

    from rootline.config import redis_url
    from rootline.llm.gateway import REDIS_PREFIX

    client = redis.Redis.from_url(redis_url())
    cache = RedisCache(client)
    keys = [uuid.uuid4().hex for _ in range(3)]
    try:
        resp = LLMResponse(text="r", provider="p", model="m", latency_ms=3.0, usage={"prompt_tokens": 4})
        cache.put(keys[0], resp)
        assert cache.get(keys[0]) == resp and cache.get(keys[1]) is None
        disk = DiskCache(tmp_path)
        disk.put(keys[1], resp.model_copy(update={"text": "from disk"}))
        disk.put(keys[0], resp.model_copy(update={"text": "older"}))
        (tmp_path / f"{keys[2]}.json").write_text('{"not": "a response"}')
        with pytest.raises(ValueError):
            cache.import_entries(disk.items())
        (tmp_path / f"{keys[2]}.json").unlink()
        assert cache.import_entries(disk.items()) == (2, 1)                  # existing keys are kept
        assert cache.get(keys[0]).text == "r" and cache.get(keys[1]).text == "from disk"
    finally:
        client.delete(*(REDIS_PREFIX + k for k in keys))
