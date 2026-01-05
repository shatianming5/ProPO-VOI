from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .base import LLMResponse, estimate_tokens


@dataclass(slots=True)
class MockLLM:
    """Deterministic stdlib-only mock backend for tests and offline runs."""

    respond: Callable[[str], str]
    name: str = "mock"
    token_estimator: Callable[[str], int] = estimate_tokens
    fixed_latency_s: float = 0.0

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        n: int = 1,
    ) -> list[LLMResponse]:
        _ = temperature, max_tokens
        if n <= 0:
            raise ValueError("n must be >= 1")
        start = time.time()
        text = str(self.respond(prompt))
        if self.fixed_latency_s > 0.0:
            time.sleep(self.fixed_latency_s)
        latency = float(self.fixed_latency_s or (time.time() - start))
        prompt_tokens = int(self.token_estimator(prompt))
        completion_tokens = int(self.token_estimator(text))
        total_tokens = int(prompt_tokens + completion_tokens)
        return [
            LLMResponse(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_s=latency,
                raw=None,
            )
            for _ in range(n)
        ]

