from __future__ import annotations

import math
from typing import Iterable


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def entropy_bits_categorical(probs: Iterable[float]) -> float:
    """Shannon entropy (base-2) for a categorical distribution."""
    entropy = 0.0
    for probability in probs:
        if probability <= 0.0:
            continue
        entropy -= probability * math.log2(probability)
    return float(entropy)


def entropy_bits_bernoulli(p1: float) -> float:
    p1 = clamp(p1, 0.0, 1.0)
    p0 = 1.0 - p1
    return entropy_bits_categorical([p0, p1])


def safe_div(numer: float, denom: float, *, default: float = 0.0) -> float:
    if denom == 0.0:
        return default
    return numer / denom

