from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol


def estimate_tokens(text: str) -> int:
    """Very rough token estimator (stdlib-only fallback).

    When using a real LLM provider, prefer provider-returned token counts.
    """

    text = text.strip()
    if not text:
        return 0
    return int(len(text.split()))


@dataclass(slots=True, frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float = 0.0
    raw: object | None = None


class LLMBackend(Protocol):
    name: str

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        n: int = 1,
    ) -> list[LLMResponse]:
        """Generate `n` completions for a prompt."""


@dataclass(slots=True)
class TimingLLM:
    """Wrap an LLMBackend and fill latency if missing."""

    backend: LLMBackend

    @property
    def name(self) -> str:
        return getattr(self.backend, "name", self.backend.__class__.__name__)

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        n: int = 1,
    ) -> list[LLMResponse]:
        start = time.time()
        out = self.backend.generate(prompt, temperature=temperature, max_tokens=max_tokens, n=n)
        elapsed = float(time.time() - start)
        fixed: list[LLMResponse] = []
        for r in out:
            if r.latency_s > 0.0:
                fixed.append(r)
            else:
                fixed.append(
                    LLMResponse(
                        text=r.text,
                        prompt_tokens=r.prompt_tokens,
                        completion_tokens=r.completion_tokens,
                        total_tokens=r.total_tokens,
                        latency_s=elapsed,
                        raw=r.raw,
                    )
                )
        return fixed

