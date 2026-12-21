"""Execution trace: one record per step, with latency, LLM calls, tokens and cost."""

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

from app.llm.provider import LLMResult

# USD per million input and output tokens. Every model in use is on a free tier.
PRICES: dict[str, tuple[float, float]] = {}


@dataclass
class LLMCall:
    purpose: str
    target: str
    cached: bool
    input_tokens: int
    output_tokens: int
    latency_ms: int
    error: str | None = None

    @property
    def cost_usd(self) -> float:
        price_in, price_out = PRICES.get(self.target, (0.0, 0.0))
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6


@dataclass
class Step:
    name: str
    started: float
    latency_ms: int = 0
    detail: dict[str, Any] = field(default_factory=dict)
    llm: list[LLMCall] = field(default_factory=list)
    error: str | None = None


class Trace:
    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.started = time.time()

    @contextmanager
    def step(self, name: str):
        record = Step(name, time.time())
        self.steps.append(record)
        start = time.perf_counter()
        try:
            yield record
        except Exception as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.latency_ms = round((time.perf_counter() - start) * 1000)

    def add_llm(
        self, purpose: str, result: LLMResult | None, latency_s: float, error: str | None = None
    ) -> None:
        call = LLMCall(
            purpose=purpose,
            target=result.target if result else "",
            cached=result.cached if result else False,
            input_tokens=result.input_tokens if result else 0,
            output_tokens=result.output_tokens if result else 0,
            latency_ms=round(latency_s * 1000),
            error=error,
        )
        self.steps[-1].llm.append(call)

    @property
    def llm_calls(self) -> list[LLMCall]:
        return [call for step in self.steps for call in step.llm]

    def totals(self) -> dict[str, Any]:
        calls = self.llm_calls
        return {
            "latency_ms": round((time.time() - self.started) * 1000),
            "llm_calls": len(calls),
            "llm_cached": sum(c.cached for c in calls),
            "llm_failed": sum(c.error is not None for c in calls),
            "input_tokens": sum(c.input_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "cost_usd": round(sum(c.cost_usd for c in calls), 6),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"totals": self.totals(), "steps": [asdict(s) for s in self.steps]}
