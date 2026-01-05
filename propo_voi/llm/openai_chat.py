from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .base import LLMResponse, estimate_tokens


@dataclass(slots=True)
class OpenAIChatLLM:
    """Minimal OpenAI Chat Completions backend (stdlib-only).

    Reads API key from `OPENAI_API_KEY` by default.
    """

    model: str = "gpt-4o-mini"
    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"
    timeout_s: int = 120
    name: str = "openai"

    def _key(self) -> str:
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Missing OPENAI_API_KEY (set env var or pass api_key=...)")
        return key

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        n: int = 1,
    ) -> list[LLMResponse]:
        if n != 1:
            raise ValueError("OpenAIChatLLM currently supports n=1 only (keep it deterministic).")

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            method="POST",
            data=data,
            headers={
                "Authorization": f"Bearer {self._key()}",
                "Content-Type": "application/json",
            },
        )

        start = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            raise RuntimeError(f"OpenAI HTTP {exc.code}: {body}") from exc

        latency = float(time.time() - start)
        obj = json.loads(raw)
        content = obj["choices"][0]["message"]["content"]
        usage = obj.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or estimate_tokens(prompt))
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(content))
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        return [
            LLMResponse(
                text=str(content),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_s=latency,
                raw=None,
            )
        ]

