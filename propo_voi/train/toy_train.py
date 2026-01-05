from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Literal

from ..algos import build_grpo_batch, build_ppo_batch
from ..algos.processing import standardize
from ..core.belief import BernoulliBelief
from ..core.trajectory import Episode
from ..core.types import Action, Observation, ProbingAction, TaskAction
from ..envs.toy_hidden_bit import HiddenBitEnv
from ..rollout import EpisodeStats, rollout_episode
from .tabular import TabularSoftmaxPolicy, TabularValueFunction


def hidden_bit_obs_key(observation: Observation) -> str:
    rb = observation.state.get("revealed_bit")
    return "unrevealed" if rb is None else f"revealed:{int(rb)}"


ActionId = Literal[0, 1, 2]


def action_id_from_action(action: Action) -> ActionId:
    if isinstance(action, ProbingAction):
        return 0
    if isinstance(action, TaskAction):
        if action.action_type != "guess":
            raise ValueError(f"Unsupported task action_type: {action.action_type!r}")
        bit = int(action.task_detail)
        if bit not in (0, 1):
            raise ValueError(f"Unsupported guess bit: {bit}")
        return 1 if bit == 0 else 2
    raise TypeError(f"Unknown action type: {type(action)}")


def action_from_action_id(action_id: int) -> Action:
    if action_id == 0:
        return ProbingAction(action_type="peek")
    if action_id == 1:
        return TaskAction(action_type="guess", task_detail="0")
    if action_id == 2:
        return TaskAction(action_type="guess", task_detail="1")
    raise ValueError(f"Unknown action_id: {action_id}")


@dataclass(slots=True)
class TabularPolicyAgent:
    env: HiddenBitEnv
    policy: TabularSoftmaxPolicy
    rng: random.Random
    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, observation: Observation) -> None:
        revealed = observation.state.get("revealed_bit")
        if revealed is None:
            return
        self.belief = self.belief.update_reveal(int(revealed))

    def act(self, observation: Observation) -> Action:
        action_id = self.policy.sample_action(observation, rng=self.rng)
        return action_from_action_id(action_id)

    def logp(self, observation: Observation, action: Action) -> float:
        aid = action_id_from_action(action)
        return float(self.policy.log_prob(observation, int(aid)))


@dataclass(slots=True, frozen=True)
class PPOTrainConfig:
    seed: int = 0
    iterations: int = 40
    episodes_per_iter: int = 64
    max_steps: int = 2
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    policy_lr: float = 0.5
    value_lr: float = 0.5
    beta_internal: float = 0.0
    cost_key: str = "probe_cost"
    cost_sign: float = -1.0


@dataclass(slots=True, frozen=True)
class GRPOTrainConfig(PPOTrainConfig):
    pass


@dataclass(slots=True)
class TrainMetrics:
    iteration: int
    avg_return: float
    avg_success: float
    avg_probes: float


def _mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def evaluate_hidden_bit_policy(
    *,
    policy: TabularSoftmaxPolicy,
    probe_cost: float,
    seed: int,
    episodes: int,
    max_steps: int,
    beta_internal: float,
    cost_key: str | None,
    cost_sign: float,
) -> dict[str, float]:
    rng = random.Random(seed)
    env = HiddenBitEnv(probe_cost=probe_cost, seed=seed)
    agent = TabularPolicyAgent(env=env, policy=policy, rng=rng)

    returns: list[float] = []
    successes: list[float] = []
    probes: list[float] = []
    costs: list[float] = []

    for _ in range(int(episodes)):
        episode, stats = rollout_episode(env=env, agent=agent, max_steps=max_steps, beta_internal=beta_internal)
        cost_sum = 0.0
        if cost_key is not None:
            for tr in episode.transitions:
                if cost_key in tr.info:
                    cost_sum += float(tr.info[cost_key])  # type: ignore[arg-type]
        net = float(stats.external_return + beta_internal * stats.internal_return + cost_sign * cost_sum)
        returns.append(net)
        successes.append(1.0 if stats.success else 0.0)
        probes.append(float(stats.probes))
        costs.append(float(cost_sum))

    return {
        "avg_return": _mean(returns),
        "avg_success": _mean(successes),
        "avg_probes": _mean(probes),
        "avg_cost": _mean(costs),
    }


def _collect_episodes(
    *,
    env: HiddenBitEnv,
    agent: TabularPolicyAgent,
    episodes: int,
    max_steps: int,
    beta_internal: float,
    group_id: object,
) -> tuple[list[Episode], list[EpisodeStats]]:
    out_eps: list[Episode] = []
    out_stats: list[EpisodeStats] = []

    for _ in range(episodes):
        episode, stats = rollout_episode(
            env=env,
            agent=agent,
            max_steps=max_steps,
            beta_internal=beta_internal,
            group_id=group_id,
            info_hook=lambda obs, act: {"logp_old": agent.logp(obs, act), "action_id": int(action_id_from_action(act))},
        )
        out_eps.append(episode)
        out_stats.append(stats)
    return out_eps, out_stats


def _ppo_update(
    *,
    policy: TabularSoftmaxPolicy,
    value_fn: TabularValueFunction,
    episodes: list[Episode],
    gamma: float,
    lam: float,
    beta_internal: float,
    cost_key: str | None,
    cost_sign: float,
    clip_eps: float,
    policy_lr: float,
    value_lr: float,
    use_grpo_centered_advantages: bool,
) -> None:
    if use_grpo_centered_advantages:
        batch = build_grpo_batch(
            episodes=episodes,
            value_fn=value_fn.predict,
            gamma=gamma,
            lam=lam,
            beta_internal=beta_internal,
            cost_key=cost_key,
            cost_sign=cost_sign,
        )
        advantages = standardize(batch.centered_advantages)
    else:
        batch = build_ppo_batch(
            episodes=episodes,
            value_fn=value_fn.predict,
            gamma=gamma,
            lam=lam,
            beta_internal=beta_internal,
            cost_key=cost_key,
            cost_sign=cost_sign,
            normalize_advantages=True,
        )
        advantages = batch.advantages

    n = len(batch.observations)
    if n == 0:
        return

    # Policy update (single epoch; tabular gradients).
    grads: dict[str, list[float]] = {}
    for obs, act, adv, info in zip(batch.observations, batch.actions, advantages, batch.infos, strict=True):
        action_id = int(info.get("action_id", action_id_from_action(act)))
        old_logp = float(info["logp_old"])
        new_logp = float(policy.log_prob(obs, action_id))
        ratio = math.exp(new_logp - old_logp)

        clipped = False
        if adv >= 0.0 and ratio > 1.0 + clip_eps:
            clipped = True
        if adv < 0.0 and ratio < 1.0 - clip_eps:
            clipped = True
        if clipped:
            continue

        weight = float(ratio * adv)
        key = policy.obs_to_key(obs)
        grads.setdefault(key, [0.0 for _ in range(policy.n_actions)])
        grad_logp = policy.grad_log_prob(obs, action_id)
        for j in range(policy.n_actions):
            grads[key][j] += weight * grad_logp[j]

    scale = float(policy_lr / n)
    for key, g in grads.items():
        logits = policy.logits.get(key)
        if logits is None:
            logits = [0.0 for _ in range(policy.n_actions)]
            policy.logits[key] = logits
        for j in range(policy.n_actions):
            logits[j] += scale * g[j]

    # Value function update (tabular regression on returns).
    v_grads: dict[str, float] = {}
    for obs, ret in zip(batch.observations, batch.returns, strict=True):
        key = value_fn.obs_to_key(obs)
        value_fn._ensure(key)
        pred = float(value_fn.values[key])
        v_grads[key] = v_grads.get(key, 0.0) + float(ret - pred)

    v_scale = float(value_lr / n)
    for key, g in v_grads.items():
        value_fn.values[key] += v_scale * g


def train_ppo_hidden_bit(
    *,
    probe_cost: float = 0.1,
    config: PPOTrainConfig = PPOTrainConfig(),
) -> tuple[TabularSoftmaxPolicy, TabularValueFunction, list[TrainMetrics]]:
    rng = random.Random(config.seed)
    env = HiddenBitEnv(probe_cost=probe_cost, seed=config.seed)
    policy = TabularSoftmaxPolicy(n_actions=3, obs_to_key=hidden_bit_obs_key)
    value_fn = TabularValueFunction(obs_to_key=hidden_bit_obs_key)
    agent = TabularPolicyAgent(env=env, policy=policy, rng=rng)

    history: list[TrainMetrics] = []
    for it in range(int(config.iterations)):
        episodes, stats = _collect_episodes(
            env=env,
            agent=agent,
            episodes=int(config.episodes_per_iter),
            max_steps=int(config.max_steps),
            beta_internal=float(config.beta_internal),
            group_id="train",
        )

        batch = build_ppo_batch(
            episodes=episodes,
            value_fn=value_fn.predict,
            gamma=float(config.gamma),
            lam=float(config.lam),
            beta_internal=float(config.beta_internal),
            cost_key=config.cost_key,
            cost_sign=float(config.cost_sign),
            normalize_advantages=False,
        )
        avg_return = _mean(batch.rewards)
        avg_success = _mean([1.0 if s.success else 0.0 for s in stats])
        avg_probes = _mean([float(s.probes) for s in stats])
        history.append(TrainMetrics(iteration=it, avg_return=avg_return, avg_success=avg_success, avg_probes=avg_probes))

        _ppo_update(
            policy=policy,
            value_fn=value_fn,
            episodes=episodes,
            gamma=float(config.gamma),
            lam=float(config.lam),
            beta_internal=float(config.beta_internal),
            cost_key=config.cost_key,
            cost_sign=float(config.cost_sign),
            clip_eps=float(config.clip_eps),
            policy_lr=float(config.policy_lr),
            value_lr=float(config.value_lr),
            use_grpo_centered_advantages=False,
        )

    return policy, value_fn, history


def train_grpo_hidden_bit(
    *,
    probe_cost: float = 0.1,
    config: GRPOTrainConfig = GRPOTrainConfig(),
) -> tuple[TabularSoftmaxPolicy, TabularValueFunction, list[TrainMetrics]]:
    rng = random.Random(config.seed)
    env = HiddenBitEnv(probe_cost=probe_cost, seed=config.seed)
    policy = TabularSoftmaxPolicy(n_actions=3, obs_to_key=hidden_bit_obs_key)
    value_fn = TabularValueFunction(obs_to_key=hidden_bit_obs_key)
    agent = TabularPolicyAgent(env=env, policy=policy, rng=rng)

    history: list[TrainMetrics] = []
    for it in range(int(config.iterations)):
        episodes, stats = _collect_episodes(
            env=env,
            agent=agent,
            episodes=int(config.episodes_per_iter),
            max_steps=int(config.max_steps),
            beta_internal=float(config.beta_internal),
            group_id="prompt-0",
        )

        batch = build_grpo_batch(
            episodes=episodes,
            value_fn=value_fn.predict,
            gamma=float(config.gamma),
            lam=float(config.lam),
            beta_internal=float(config.beta_internal),
            cost_key=config.cost_key,
            cost_sign=float(config.cost_sign),
        )
        avg_return = _mean(batch.rewards)
        avg_success = _mean([1.0 if s.success else 0.0 for s in stats])
        avg_probes = _mean([float(s.probes) for s in stats])
        history.append(TrainMetrics(iteration=it, avg_return=avg_return, avg_success=avg_success, avg_probes=avg_probes))

        _ppo_update(
            policy=policy,
            value_fn=value_fn,
            episodes=episodes,
            gamma=float(config.gamma),
            lam=float(config.lam),
            beta_internal=float(config.beta_internal),
            cost_key=config.cost_key,
            cost_sign=float(config.cost_sign),
            clip_eps=float(config.clip_eps),
            policy_lr=float(config.policy_lr),
            value_lr=float(config.value_lr),
            use_grpo_centered_advantages=True,
        )

    return policy, value_fn, history
