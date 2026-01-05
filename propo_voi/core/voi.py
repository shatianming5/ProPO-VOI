from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

BeliefT = TypeVar("BeliefT")


@dataclass(slots=True)
class ProbeOutcome(Generic[BeliefT]):
    """A possible probe outcome and its posterior belief."""

    probability: float
    posterior: BeliefT
    meta: dict[str, object] | None = None


def value_of_information(
    *,
    prior: BeliefT,
    outcomes: list[ProbeOutcome[BeliefT]],
    success_probability: Callable[[BeliefT], float],
    cost: float,
    ext_value: float = 1.0,
) -> float:
    """Compute VOI(prior, probe) = V_ext * (E[p_succ|probe] - p_succ|no_probe) - cost."""

    p_no_probe = float(success_probability(prior))
    p_after = 0.0
    for outcome in outcomes:
        p_after += float(outcome.probability) * float(success_probability(outcome.posterior))
    return float(ext_value * (p_after - p_no_probe) - float(cost))

