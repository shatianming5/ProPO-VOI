from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

from ..core.types import Observation

ObsKeyFn = Callable[[Observation], str]


def _logsumexp(values: list[float]) -> float:
    if not values:
        raise ValueError("logsumexp of empty list")
    m = max(values)
    s = 0.0
    for v in values:
        s += math.exp(v - m)
    return float(m + math.log(s))


def _softmax_from_logits(logits: list[float]) -> list[float]:
    z = _logsumexp(logits)
    return [float(math.exp(v - z)) for v in logits]


@dataclass(slots=True)
class TabularSoftmaxPolicy:
    """A minimal discrete policy: per-observation logits + softmax.

    This is dependency-free (standard library only) and is intended for toy-scale
    training + logic regression tests.
    """

    n_actions: int
    obs_to_key: ObsKeyFn
    logits: dict[str, list[float]] = field(default_factory=dict)

    def _ensure(self, key: str) -> list[float]:
        if key not in self.logits:
            self.logits[key] = [0.0 for _ in range(self.n_actions)]
        vec = self.logits[key]
        if len(vec) != self.n_actions:
            raise RuntimeError(f"logits length mismatch for key={key!r}: {len(vec)} != {self.n_actions}")
        return vec

    def log_probs(self, observation: Observation) -> list[float]:
        key = self.obs_to_key(observation)
        logits = self._ensure(key)
        z = _logsumexp(logits)
        return [float(v - z) for v in logits]

    def probs(self, observation: Observation) -> list[float]:
        key = self.obs_to_key(observation)
        logits = self._ensure(key)
        return _softmax_from_logits(logits)

    def log_prob(self, observation: Observation, action_id: int) -> float:
        if not (0 <= action_id < self.n_actions):
            raise ValueError(f"action_id out of range: {action_id}")
        return float(self.log_probs(observation)[action_id])

    def sample_action(self, observation: Observation, *, rng: random.Random) -> int:
        probs = self.probs(observation)
        r = rng.random()
        cdf = 0.0
        for i, p in enumerate(probs):
            cdf += p
            if r <= cdf:
                return int(i)
        return int(self.n_actions - 1)

    def grad_log_prob(self, observation: Observation, action_id: int) -> list[float]:
        """Gradient of log pi(a|s) wrt logits(s): one_hot(a) - probs(s)."""

        probs = self.probs(observation)
        grad = [-p for p in probs]
        grad[action_id] += 1.0
        return grad


@dataclass(slots=True)
class TabularValueFunction:
    obs_to_key: ObsKeyFn
    values: dict[str, float] = field(default_factory=dict)

    def predict(self, observation: Observation) -> float:
        key = self.obs_to_key(observation)
        return float(self.values.get(key, 0.0))

    def _ensure(self, key: str) -> None:
        if key not in self.values:
            self.values[key] = 0.0

