from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable

from ..core.trajectory import Episode
from ..core.types import Action, Observation
from .ppo import PPOBatch, build_ppo_batch
from .processing import group_center


@dataclass(slots=True)
class GRPOBatch(PPOBatch):
    group_ids: list[Hashable]
    centered_advantages: list[float]


def build_grpo_batch(
    *,
    episodes: list[Episode],
    value_fn: Callable[[Observation], float] | None = None,
    gamma: float = 0.99,
    lam: float = 0.95,
    beta_internal: float = 1.0,
    cost_key: str | None = None,
    cost_sign: float = -1.0,
    group_key: Callable[[dict[str, object]], Hashable] | None = None,
) -> GRPOBatch:
    """Build a PPO-like batch plus group-centered advantages.

    This is a data-processing layer for GRPO-style objectives where advantages are
    normalized within groups (e.g., multiple rollouts from the same prompt/task).
    """

    if group_key is None:
        group_key = lambda info: info.get("group_id", 0)

    base: PPOBatch = build_ppo_batch(
        episodes=episodes,
        value_fn=value_fn,
        gamma=gamma,
        lam=lam,
        beta_internal=beta_internal,
        cost_key=cost_key,
        cost_sign=cost_sign,
        normalize_advantages=False,
    )

    group_ids = [group_key(info) for info in base.infos]
    centered = group_center(base.advantages, group_ids)
    return GRPOBatch(
        observations=base.observations,
        actions=base.actions,
        rewards=base.rewards,
        dones=base.dones,
        values=base.values,
        returns=base.returns,
        advantages=base.advantages,
        infos=base.infos,
        group_ids=group_ids,
        centered_advantages=centered,
    )
