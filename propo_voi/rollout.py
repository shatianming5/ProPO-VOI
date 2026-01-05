from __future__ import annotations

from dataclasses import dataclass

from .core.trajectory import Episode, Transition
from .core.types import Action, Observation, Reward


@dataclass(slots=True)
class EpisodeStats:
    success: bool
    external_return: float
    internal_return: float
    steps: int
    probes: int


def rollout_episode(
    *,
    env,
    agent,
    max_steps: int = 32,
    beta_internal: float = 1.0,
    group_id: object | None = None,
    info_hook=None,
    initial_observation: Observation | None = None,
) -> tuple[Episode, EpisodeStats]:
    """Run one episode and return transitions + simple stats.

    `agent` is expected to expose `reset()`, `observe(observation)`, and `act(observation)`.
    `env` is expected to expose `reset()` and `step(action)`.
    """

    episode = Episode()
    agent.reset()
    observation: Observation = initial_observation if initial_observation is not None else env.reset()
    agent.observe(observation)

    external_return = 0.0
    internal_return = 0.0
    probes = 0

    for _ in range(max_steps):
        belief_before = getattr(agent, "belief", None)
        entropy_before = float(belief_before.entropy_bits()) if belief_before is not None else 0.0

        action: Action = agent.act(observation)
        extra_info = {}
        if info_hook is not None:
            extra_info = dict(info_hook(observation, action))
        next_observation, reward, done, info = env.step(action)

        # Compute intrinsic reward as information gain (entropy reduction) when belief updates.
        agent.observe(next_observation)
        belief_after = getattr(agent, "belief", None)
        entropy_after = float(belief_after.entropy_bits()) if belief_after is not None else 0.0

        if getattr(action, "kind", None) == "probe":
            probes += 1
            reward.internal = float(reward.internal + (entropy_before - entropy_after))

        external_return += float(reward.external)
        internal_return += float(reward.internal)

        merged_info = dict(info)
        if group_id is not None:
            merged_info["group_id"] = group_id
        merged_info.update(extra_info)

        episode.add(
            Transition(
                observation=observation,
                action=action,
                reward=Reward(external=float(reward.external), internal=float(reward.internal)),
                next_observation=next_observation,
                done=bool(done),
                info=merged_info,
            )
        )

        observation = next_observation
        if done:
            break

    success = bool(episode.transitions and episode.transitions[-1].reward.external > 0.0)
    stats = EpisodeStats(
        success=success,
        external_return=external_return,
        internal_return=internal_return,
        steps=len(episode.transitions),
        probes=probes,
    )
    return episode, stats
