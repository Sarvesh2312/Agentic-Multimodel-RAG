from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.llm.provider import CloudLLM, FakeLLM, Image, LLMError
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
