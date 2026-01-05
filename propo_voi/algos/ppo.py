from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..core.trajectory import Episode
from ..core.types import Action, Observation
from .processing import FlatBatch, GAEResult, flatten_episodes, gae_returns_and_advantages, standardize


@dataclass(slots=True)
class PPOBatch:
    observations: list[Observation]
    actions: list[Action]
    rewards: list[float]
    dones: list[bool]
    values: list[float]
    returns: list[float]
    advantages: list[float]
    infos: list[dict[str, object]]


def build_ppo_batch(
    *,
    episodes: list[Episode],
    value_fn: Callable[[Observation], float] | None = None,
    gamma: float = 0.99,
    lam: float = 0.95,
    beta_internal: float = 1.0,
    cost_key: str | None = None,
    cost_sign: float = -1.0,
    normalize_advantages: bool = True,
) -> PPOBatch:
    if value_fn is None:
        value_fn = lambda _obs: 0.0

    flat: FlatBatch = flatten_episodes(
        episodes=episodes,
        beta_internal=beta_internal,
        cost_key=cost_key,
        cost_sign=cost_sign,
    )
    gae: GAEResult = gae_returns_and_advantages(
        episodes=episodes,
        value_fn=value_fn,
        gamma=gamma,
        lam=lam,
        beta_internal=beta_internal,
        cost_key=cost_key,
        cost_sign=cost_sign,
    )

    advantages = gae.advantages
    if normalize_advantages:
        advantages = standardize(advantages)

    if len(flat.observations) != len(advantages):
        raise RuntimeError("Batch flattening mismatch; check episode construction.")

    return PPOBatch(
        observations=flat.observations,
        actions=flat.actions,
        rewards=flat.rewards,
        dones=flat.dones,
        values=gae.values,
        returns=gae.returns,
        advantages=advantages,
        infos=flat.infos,
    )
