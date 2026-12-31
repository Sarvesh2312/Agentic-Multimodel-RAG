import time
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.llm.provider import CloudLLM, FakeLLM, Image, LLMError, quota_day
from app.llm.store import LLMStore


class Plan(BaseModel):
    task: str


class StubClient:
    """Mimics client.chat.completions.create with scripted replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def http_error(cls, status, headers=None):
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "http://x"))
    return cls("error", response=response, body=None)


def make(clients, text="groq:a,google:b", sleep=None, **kwargs):
    settings = Settings(
        _env_file=None, llm_text_models=text, llm_vision_models="google:v", **kwargs
    )
    store = LLMStore(":memory:")
    return CloudLLM(settings, store, clients, sleep or (lambda s: pytest.fail("slept"))), store


def test_repeat_call_uses_cache():
    groq = StubClient("hello")
    llm, _ = make({"groq": groq})
    assert not llm.complete("hi").cached
    assert llm.complete("hi").cached
    assert len(groq.requests) == 1


def test_rate_limit_falls_back_to_next_provider():
    limited = StubClient(http_error(openai.RateLimitError, 429, {"retry-after": "30"}))
    llm, _ = make({"groq": limited, "google": StubClient("one", "two")})
    assert llm.complete("q1").target == "google:b"
    assert llm.complete("q2").target == "google:b"
    assert len(limited.requests) == 1  # still cooling down


def test_waits_when_every_model_is_rate_limited():
    waits = []
    client = StubClient(http_error(openai.RateLimitError, 429, {"retry-after": "5"}), "ok")
    llm, _ = make({"groq": client}, sleep=waits.append)

    def sleep(seconds):
        waits.append(seconds)
        llm._cooldown.clear()

    llm._sleep = sleep
    assert llm.complete("q").text == "ok"
    assert 4 < waits[0] <= 5


def test_long_rate_limit_fails_without_waiting():
    client = StubClient(http_error(openai.RateLimitError, 429, {"retry-after": "9999"}))
    llm, _ = make({"groq": client})
    with pytest.raises(LLMError, match="rate limited"):
        llm.complete("q")


def test_daily_quota_is_respected():
    groq = StubClient("unused")
    llm, store = make({"groq": groq, "google": StubClient("ok")})
    for _ in range(100):
        store.log_call("groq:a", "ok", 1, 1, 0.1)
    assert llm.complete("q").target == "google:b"
    assert not groq.requests


def log_at(store, target, ts, n):
    with store._db:
        store._db.executemany(
            "INSERT INTO calls (ts, target, status, input_tokens, output_tokens, latency_s) "
            "VALUES (?, ?, 'ok', 1, 1, 0.1)",
            [(ts, target)] * n,
        )


def test_google_quota_day_starts_at_midnight_pacific():
    # 29 Dec 2026, 10:00 UTC = 02:00 Pacific (PST, UTC-8)
    now = datetime(2026, 12, 29, 10, 0, tzinfo=UTC).timestamp()
    start, reset = quota_day("google", now)
    assert start == datetime(2026, 12, 29, 8, 0, tzinfo=UTC).timestamp()
    assert reset == datetime(2026, 12, 30, 8, 0, tzinfo=UTC).timestamp()
    assert quota_day("groq", now) is None  # rolling 24 hours


def test_google_calls_before_its_reset_no_longer_count():
    google = StubClient("ok")
    llm, store = make({"google": google}, text="google:b")
    start, _ = quota_day("google", time.time())
    log_at(store, "google:b", start - 60, 20)  # yesterday's full quota
    assert llm.complete("q").target == "google:b"
    log_at(store, "google:b", start + 1, 20)  # today's full quota
    with pytest.raises(LLMError):
        llm.complete("another question")


def test_timeouts_do_not_use_up_the_daily_quota():
    groq = StubClient("ok")
    llm, store = make({"groq": groq}, text="groq:a")
    # 100 calls an hour ago that timed out: the provider never answered them.
    with store._db:
        store._db.executemany(
            "INSERT INTO calls (ts, target, status, input_tokens, output_tokens, latency_s) "
            "VALUES (?, 'groq:a', 'error', 0, 0, 40.0)",
            [(time.time() - 3600,)] * 100,
        )
    assert llm.complete("q").target == "groq:a"


def test_openrouter_quota_is_shared_between_models():
    llm, store = make({"openrouter": StubClient("unused")}, text="openrouter:x:free")
    for _ in range(50):
        store.log_call("openrouter:other:free", "ok", 1, 1, 0.1)
    with pytest.raises(LLMError):
        llm.complete("q")


def test_oversized_prompt_skips_small_token_limit():
    groq = StubClient("unused")
    llm, _ = make({"groq": groq, "google": StubClient("ok")})
    assert llm.complete("x" * 40_000).target == "google:b"
    assert not groq.requests


def test_structured_accepts_fenced_json():
    llm, _ = make({"groq": StubClient('```json\n{"task": "find"}\n```')})
    assert llm.structured("q", Plan) == Plan(task="find")


def test_invalid_structured_reply_falls_back_and_is_not_cached():
    google = StubClient('{"task": "ok"}')
    llm, _ = make({"groq": StubClient('{"wrong": 1}'), "google": google})
    assert llm.structured("q", Plan).task == "ok"
    assert llm.structured("q", Plan).task == "ok"
    assert len(google.requests) == 1


def test_server_error_falls_back_and_is_logged():
    failing = StubClient(http_error(openai.InternalServerError, 500))
    llm, store = make({"groq": failing, "google": StubClient("ok")})
    assert llm.complete("q").text == "ok"
    assert store.usage_since("groq:a", 0)[0] == 1


def test_images_use_vision_models():
    google = StubClient("a diagram")
    llm, _ = make({"groq": StubClient(), "google": google})
    assert llm.complete("describe", images=[Image(b"png")]).target == "google:v"
    part = google.requests[0]["messages"][0]["content"][1]
    assert part["image_url"]["url"].startswith("data:image/png;base64,")


def test_missing_keys_give_clear_error():
    llm, _ = make({})
    with pytest.raises(LLMError, match="API key"):
        llm.complete("q")


def test_fake_llm():
    fake = FakeLLM([Plan(task="x"), "text"])
    assert fake.structured("a", Plan).task == "x"
    assert fake.complete("b").text == "text"
    assert fake.prompts == ["a", "b"]


# Hedged requests -----------------------------------------------------------------------------


class SlowClient(StubClient):
    """Answers only after `delay` seconds, like a model that hangs."""

    def __init__(self, delay: float, *replies):
        super().__init__(*replies)
        self.delay = delay

    def _create(self, **kwargs):
        time.sleep(self.delay)
        return super()._create(**kwargs)


def test_a_slow_model_is_hedged_with_the_next_one():
    slow, fast = SlowClient(2.0, "late"), StubClient("quick")
    llm, store = make({"groq": slow, "google": fast}, llm_hedge_after_s=0.1)
    start = time.perf_counter()
    result = llm.complete("q")
    assert result.text == "quick" and result.target == "google:b"
    assert time.perf_counter() - start < 1.5  # did not wait for the slow model
    assert llm.complete("q").cached  # the winning reply is cached


def test_a_quick_reply_sends_no_hedge():
    first, second = SlowClient(0.05, "ok"), StubClient("never")
    llm, _ = make({"groq": first, "google": second}, llm_hedge_after_s=1.0)
    assert llm.complete("q").target == "groq:a"
    assert second.requests == []


def test_hedging_can_be_turned_off():
    slow, fast = SlowClient(0.3, "late"), StubClient("quick")
    llm, _ = make({"groq": slow, "google": fast}, llm_hedge_after_s=0)
    assert llm.complete("q").text == "late"
    assert fast.requests == []


def test_a_failed_hedge_still_waits_for_the_first_model():
    slow = SlowClient(0.4, "late")
    broken = StubClient(http_error(openai.InternalServerError, 500))
    llm, _ = make({"groq": slow, "google": broken}, llm_hedge_after_s=0.1)
    assert llm.complete("q").text == "late"
