from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Callable, Hashable

from ..core.math import safe_div
from ..core.trajectory import Episode
from ..core.types import Action, Observation


@dataclass(slots=True)
class FlatBatch:
    observations: list[Observation]
    actions: list[Action]
    rewards: list[float]
    dones: list[bool]
    infos: list[dict[str, object]]


def flatten_episodes(
    *,
    episodes: list[Episode],
    beta_internal: float = 1.0,
    cost_key: str | None = None,
    cost_sign: float = -1.0,
) -> FlatBatch:
    observations: list[Observation] = []
    actions: list[Action] = []
    rewards: list[float] = []
    dones: list[bool] = []
    infos: list[dict[str, object]] = []

    for episode in episodes:
        for transition in episode.transitions:
            observations.append(transition.observation)
            actions.append(transition.action)
            total = float(transition.reward.total(beta_internal=beta_internal))
            if cost_key is not None and cost_key in transition.info:
                total += float(cost_sign) * float(transition.info[cost_key])  # type: ignore[arg-type]
            rewards.append(total)
            dones.append(bool(transition.done))
            infos.append(dict(transition.info))

    return FlatBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        dones=dones,
        infos=infos,
    )


def discounted_returns(*, rewards: list[float], dones: list[bool], gamma: float) -> list[float]:
    if len(rewards) != len(dones):
        raise ValueError("rewards and dones must have the same length")

    returns = [0.0 for _ in rewards]
    g = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        if dones[i]:
            g = 0.0
        g = float(rewards[i] + gamma * g)
        returns[i] = g
    return returns


@dataclass(slots=True)
class GAEResult:
    values: list[float]
    returns: list[float]
    advantages: list[float]


def gae_returns_and_advantages(
    *,
    episodes: list[Episode],
    value_fn: Callable[[Observation], float],
    gamma: float,
    lam: float,
    beta_internal: float = 1.0,
    cost_key: str | None = None,
    cost_sign: float = -1.0,
) -> GAEResult:
    values: list[float] = []
    returns: list[float] = []
    advantages: list[float] = []

    for episode in episodes:
        episode_values = [float(value_fn(tr.observation)) for tr in episode.transitions]
        episode_rewards: list[float] = []
        for tr in episode.transitions:
            total = float(tr.reward.total(beta_internal=beta_internal))
            if cost_key is not None and cost_key in tr.info:
                total += float(cost_sign) * float(tr.info[cost_key])  # type: ignore[arg-type]
            episode_rewards.append(total)
        episode_dones = [bool(tr.done) for tr in episode.transitions]

        episode_advs = [0.0 for _ in episode.transitions]
        episode_rets = [0.0 for _ in episode.transitions]

        gae = 0.0
        next_value = 0.0
        for i in range(len(episode.transitions) - 1, -1, -1):
            done = episode_dones[i]
            if done:
                next_value = 0.0
                gae = 0.0
            delta = episode_rewards[i] + gamma * next_value - episode_values[i]
            gae = float(delta + gamma * lam * gae)
            episode_advs[i] = gae
            episode_rets[i] = float(gae + episode_values[i])
            next_value = episode_values[i]

        values.extend(episode_values)
        returns.extend(episode_rets)
        advantages.extend(episode_advs)

    return GAEResult(values=values, returns=returns, advantages=advantages)


def standardize(values: list[float], *, eps: float = 1e-8) -> list[float]:
    if not values:
        return []
    if len(values) == 1:
        return [0.0]
    m = mean(values)
    s = pstdev(values)
    if s == 0.0:
        return [float(v - m) for v in values]
    denom = float(s + eps)
    return [float((v - m) / denom) for v in values]


def group_center(values: list[float], group_ids: list[Hashable]) -> list[float]:
    if len(values) != len(group_ids):
        raise ValueError("values and group_ids must have the same length")

    group_to_sum: dict[Hashable, float] = {}
    group_to_count: dict[Hashable, int] = {}
    for v, gid in zip(values, group_ids, strict=True):
        group_to_sum[gid] = group_to_sum.get(gid, 0.0) + float(v)
        group_to_count[gid] = group_to_count.get(gid, 0) + 1

    group_to_mean = {
        gid: safe_div(group_to_sum[gid], float(group_to_count[gid])) for gid in group_to_sum
    }
    return [float(v - group_to_mean[gid]) for v, gid in zip(values, group_ids, strict=True)]
