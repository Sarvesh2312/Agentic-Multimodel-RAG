"""LLM access across free-tier providers, with caching, quota tracking and fallback."""

import base64
import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol, TypeVar
from zoneinfo import ZoneInfo

import openai
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.llm.store import LLMStore

log = logging.getLogger("llm")

T = TypeVar("T", bound=BaseModel)
Reply = Any  # str | BaseModel | Exception | Callable[[str, type | None], ...]
DAY_S = 86_400
IMAGE_TOKENS = 1_500  # rough allowance per image when estimating request size
# Hedged requests: when a call is slow, the same request goes to the next model too and the
# first good reply wins. At most this many calls run at once for one request.
MAX_IN_FLIGHT = 2
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm")


class LLMError(RuntimeError):
    """No configured model could answer."""


@dataclass(frozen=True)
class Image:
    data: bytes
    mime: str = "image/png"


@dataclass(frozen=True)
class LLMResult:
    text: str
    target: str
    cached: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class Limits:
    rpm: int
    rpd: int
    tpm: int | None = None
    # True when the quota covers all of the provider's models together.
    shared: bool = False


BASE_URLS = {
    "google": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

# Published or user-reported free-tier limits, December 2026. A 429 always takes precedence.
PROVIDER_LIMITS = {
    "groq": Limits(rpm=10, rpd=100, tpm=8_000),
    "google": Limits(rpm=5, rpd=20, tpm=250_000),
    "openrouter": Limits(rpm=20, rpd=50, shared=True),
}
MODEL_LIMITS = {
    "google:gemini-3.1-flash-lite": Limits(rpm=15, rpd=500, tpm=250_000),
}

# Where the daily quota resets at midnight in a fixed time zone. Others count a rolling
# 24 hours, the safe assumption when the reset time is not published.
QUOTA_RESET_ZONES = {"google": "America/Los_Angeles"}  # Gemini API: midnight Pacific time


def quota_day(provider: str, now: float) -> tuple[float, float] | None:
    """(start of the provider's current quota day, next reset), or None for a rolling day."""
    zone = QUOTA_RESET_ZONES.get(provider)
    if zone is None:
        return None
    local = datetime.fromtimestamp(now, ZoneInfo(zone))
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    reset = start + timedelta(days=1)  # wall-clock arithmetic: midnight, even across DST
    return start.timestamp(), reset.timestamp()


class LLMProvider(Protocol):
    def complete(
        self, prompt: str, *, system: str = "", images: list[Image] | None = None
    ) -> LLMResult: ...

    def structured(
        self, prompt: str, schema: type[T], *, system: str = "", images: list[Image] | None = None
    ) -> T: ...

    def structured_result(
        self, prompt: str, schema: type[T], *, system: str = "", images: list[Image] | None = None
    ) -> tuple[T, LLMResult]: ...


class CloudLLM:
    def __init__(
        self,
        settings: Settings,
        store: LLMStore,
        clients: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._settings = settings
        self._store = store
        self._sleep = sleep
        self._cooldown: dict[str, float] = {}
        self._clients = clients if clients is not None else self._build_clients(settings)

    @staticmethod
    def _build_clients(settings: Settings) -> dict[str, Any]:
        keys = {
            "google": settings.google_api_key,
            "groq": settings.groq_api_key,
            "openrouter": settings.openrouter_api_key,
        }
        return {
            name: openai.OpenAI(
                api_key=key.get_secret_value(),
                base_url=BASE_URLS[name],
                timeout=settings.llm_timeout_s,
                max_retries=0,  # hidden retries would burn daily quota uncounted
            )
            for name, key in keys.items()
            if key.get_secret_value()
        }

    def complete(
        self, prompt: str, *, system: str = "", images: list[Image] | None = None
    ) -> LLMResult:
        return self._run(prompt, system, images or [], None)

    def structured(
        self, prompt: str, schema: type[T], *, system: str = "", images: list[Image] | None = None
    ) -> T:
        return self.structured_result(prompt, schema, system=system, images=images)[0]

    def structured_result(
        self, prompt: str, schema: type[T], *, system: str = "", images: list[Image] | None = None
    ) -> tuple[T, LLMResult]:
        """The parsed reply plus the call's details (model, tokens, cache hit)."""
        result = self._run(prompt, system, images or [], schema)
        return schema.model_validate_json(_extract_json(result.text)), result

    def _run(
        self, prompt: str, system: str, images: list[Image], schema: type[BaseModel] | None
    ) -> LLMResult:
        targets = self._targets(bool(images))
        if schema:
            system = (
                f"{system}\n\nReply with one JSON object only, matching this JSON Schema:\n"
                f"{json.dumps(schema.model_json_schema())}"
            ).strip()
        key = _cache_key(targets, prompt, system, images, schema is not None)
        if hit := self._store.get_cached(key):
            return LLMResult(text=hit[1], target=hit[0], cached=True)

        messages = _messages(prompt, system, images)
        estimate = (len(prompt) + len(system)) // 3 + IMAGE_TOKENS * len(images) + 1_000
        deadline = time.time() + self._settings.llm_max_wait_s
        hedge_after = self._settings.llm_hedge_after_s
        errors: list[str] = []
        failed: set[str] = set()
        in_flight: dict[Future, str] = {}
        last_start = 0.0

        while True:
            # Start a call when none is running, or hedge a slow one with the next model.
            hedge_due = hedge_after > 0 and time.time() - last_start >= hedge_after
            next_start = math.inf
            soonest = math.inf
            if not in_flight or (hedge_due and len(in_flight) < MAX_IN_FLIGHT):
                busy = failed | set(in_flight.values())
                target, soonest = self._next_ready(targets, busy, estimate)
                if target is not None:
                    future = _POOL.submit(self._attempt, target, messages, schema)
                    in_flight[future] = target
                    last_start = time.time()
                    continue
                next_start = soonest  # no model is free to hedge with until then
            elif hedge_after > 0 and len(in_flight) < MAX_IN_FLIGHT:
                next_start = last_start + hedge_after

            if in_flight:
                timeout = None if next_start == math.inf else max(0.05, next_start - time.time())
                done, _ = wait(in_flight, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in done:
                    target = in_flight.pop(future)
                    try:
                        result = future.result()
                    except openai.RateLimitError as exc:
                        self._cooldown[target] = time.time() + _retry_after(exc)
                        errors.append(f"{target}: rate limited")
                    except (openai.OpenAIError, ValidationError, ValueError) as exc:
                        failed.add(target)
                        errors.append(f"{target}: {_describe(exc)}")
                        log.warning("LLM call failed, trying the next model: %s", errors[-1])
                    else:
                        # A slower call still running is left to finish; it is logged.
                        self._store.put_cached(key, target, result.text)
                        return result
                continue

            if soonest > deadline:
                detail = "; ".join(errors) or "all quotas are used up for now"
                raise LLMError(f"No model could answer. {detail}")
            self._sleep(max(0.5, soonest - time.time()))

    def _next_ready(
        self, targets: list[str], busy: set[str], estimate: int
    ) -> tuple[str | None, float]:
        """The first model that may be called now, else (None, when the soonest one may)."""
        soonest = math.inf
        for target in targets:
            if target in busy:
                continue
            ready_at = self._ready_at(target, estimate)
            if ready_at <= time.time():
                return target, time.time()
            soonest = min(soonest, ready_at)
        return None, soonest

    def _attempt(
        self, target: str, messages: list[dict], schema: type[BaseModel] | None
    ) -> LLMResult:
        """One call, its reply checked against the schema; runs in a worker thread."""
        result = self._call(target, messages, schema is not None)
        if schema:
            schema.model_validate_json(_extract_json(result.text))
        return result

    def _targets(self, vision: bool) -> list[str]:
        names = self._settings.llm_vision_models if vision else self._settings.llm_text_models
        targets = [t.strip() for t in names.split(",") if t.strip()]
        for target in targets:
            if target.partition(":")[0] not in BASE_URLS:
                raise LLMError(f"Unknown provider in model setting: {target}")
        usable = [t for t in targets if t.partition(":")[0] in self._clients]
        if not usable:
            raise LLMError("No API key is set for the configured models. See .env.example.")
        return usable

    def _ready_at(self, target: str, estimate: int) -> float:
        """Earliest time this target should be called; infinity if the request never fits."""
        provider = target.partition(":")[0]
        limits = MODEL_LIMITS.get(target, PROVIDER_LIMITS[provider])
        if limits.tpm and estimate > limits.tpm:
            return math.inf
        prefix = f"{provider}:" if limits.shared else target
        now = time.time()
        ready = self._cooldown.get(target, 0.0)
        window = quota_day(provider, now)
        if window:
            # The provider resets its daily quota at a fixed time: count only today's calls.
            start, reset = window
            day_calls, _, _ = self._store.usage_since(prefix, start, answered_only=True)
            if day_calls >= limits.rpd:
                ready = max(ready, reset)
        else:
            day_calls, _, day_oldest = self._store.usage_since(
                prefix, now - DAY_S, answered_only=True
            )
            if day_calls >= limits.rpd:
                ready = max(ready, day_oldest + DAY_S)
        calls, tokens, oldest = self._store.usage_since(prefix, now - 60)
        if calls >= limits.rpm or (limits.tpm and calls and tokens + estimate > limits.tpm):
            ready = max(ready, oldest + 60)
        return ready

    def _call(self, target: str, messages: list[dict], as_json: bool) -> LLMResult:
        provider, _, model = target.partition(":")
        extra = {"response_format": {"type": "json_object"}} if as_json else {}
        start = time.time()
        status, tokens_in, tokens_out = "error", 0, 0
        try:
            response = self._clients[provider].chat.completions.create(
                model=model, messages=messages, temperature=0, **extra
            )
            if response.usage:
                tokens_in = response.usage.prompt_tokens or 0
                tokens_out = response.usage.completion_tokens or 0
            choice = response.choices[0] if response.choices else None
            text = (choice.message.content or "").strip() if choice else ""
            if not text:
                raise ValueError("empty response")
            if choice.finish_reason == "length":
                raise ValueError("response was cut off")
            status = "ok"
            return LLMResult(text, target, False, tokens_in, tokens_out)
        except openai.RateLimitError:
            status = "rate_limited"
            raise
        finally:
            self._store.log_call(target, status, tokens_in, tokens_out, time.time() - start)


class FakeLLM:
    """Scripted provider for tests: returns queued replies and records prompts.

    A reply may be a string, a model, or a function of (prompt, schema) returning either,
    so tests can answer by content instead of by call order.
    """

    def __init__(self, replies: list[Reply]):
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.schemas: list[str] = []

    def complete(
        self, prompt: str, *, system: str = "", images: list[Image] | None = None
    ) -> LLMResult:
        return self._next(prompt, None)

    def structured(
        self, prompt: str, schema: type[T], *, system: str = "", images: list[Image] | None = None
    ) -> T:
        return self.structured_result(prompt, schema, system=system, images=images)[0]

    def structured_result(
        self, prompt: str, schema: type[T], *, system: str = "", images: list[Image] | None = None
    ) -> tuple[T, LLMResult]:
        result = self._next(prompt, schema)
        return schema.model_validate_json(result.text), result

    def _next(self, prompt: str, schema: type[BaseModel] | None) -> LLMResult:
        self.prompts.append(prompt)
        self.schemas.append(schema.__name__ if schema else "")
        if not self._replies:
            raise LLMError("FakeLLM has no reply left")
        reply = self._replies.pop(0)
        if callable(reply) and not isinstance(reply, BaseModel):
            reply = reply(prompt, schema)
        if isinstance(reply, Exception):
            raise reply
        text = reply.model_dump_json() if isinstance(reply, BaseModel) else reply
        return LLMResult(text, "fake", False, len(prompt) // 4, len(text) // 4)


def _messages(prompt: str, system: str, images: list[Image]) -> list[dict]:
    content: Any = prompt
    if images:
        content = [{"type": "text", "text": prompt}]
        for image in images:
            encoded = base64.b64encode(image.data).decode()
            url = f"data:{image.mime};base64,{encoded}"
            content.append({"type": "image_url", "image_url": {"url": url}})
    messages = [{"role": "system", "content": system}] if system else []
    return [*messages, {"role": "user", "content": content}]


def _cache_key(
    targets: list[str], prompt: str, system: str, images: list[Image], as_json: bool
) -> str:
    image_hashes = [hashlib.sha256(i.data).hexdigest() for i in images]
    payload = json.dumps([targets, system, prompt, image_hashes, as_json])
    return hashlib.sha256(payload.encode()).hexdigest()


def _extract_json(text: str) -> str:
    """Strip Markdown fences or surrounding prose that some models add."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in response")
    return match.group(0)


def _retry_after(exc: openai.RateLimitError) -> float:
    try:
        return max(1.0, float(exc.response.headers.get("retry-after", "")))
    except ValueError:
        return 60.0


def _describe(exc: Exception) -> str:
    if isinstance(exc, openai.APIStatusError):
        return f"HTTP {exc.status_code}"
    if isinstance(exc, ValidationError):
        return "reply did not match the schema"
    return str(exc) or type(exc).__name__
