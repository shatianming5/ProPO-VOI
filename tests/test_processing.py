from __future__ import annotations

import unittest

from propo_voi.algos import build_grpo_batch, build_ppo_batch
from propo_voi.algos.processing import group_center
from propo_voi.core.trajectory import Episode, Transition
from propo_voi.core.types import Observation, Reward, TaskAction


class TestProcessing(unittest.TestCase):
    def test_ppo_returns_and_advantages_simple(self) -> None:
        obs0 = Observation(state={"t": 0})
        obs1 = Observation(state={"t": 1})
        obs2 = Observation(state={"t": 2})
        a0 = TaskAction(action_type="guess", task_detail="0")
        a1 = TaskAction(action_type="guess", task_detail="1")

        ep = Episode(
            transitions=[
                Transition(
                    observation=obs0,
                    action=a0,
                    reward=Reward(external=0.0),
                    next_observation=obs1,
                    done=False,
                    info={"group_id": "g1"},
                ),
                Transition(
                    observation=obs1,
                    action=a1,
                    reward=Reward(external=1.0),
                    next_observation=obs2,
                    done=True,
                    info={"group_id": "g1"},
                ),
            ]
        )

        batch = build_ppo_batch(
            episodes=[ep],
            value_fn=lambda _obs: 0.0,
            gamma=1.0,
            lam=1.0,
            normalize_advantages=False,
        )

        self.assertEqual(batch.returns, [1.0, 1.0])
        self.assertEqual(batch.advantages, [1.0, 1.0])

    def test_grpo_group_center(self) -> None:
        centered = group_center([1.0, 2.0, 10.0, 20.0], ["a", "a", "b", "b"])
        self.assertEqual(centered, [-0.5, 0.5, -5.0, 5.0])

    def test_build_grpo_batch_has_centered_advantages(self) -> None:
        obs0 = Observation(state={"t": 0})
        obs1 = Observation(state={"t": 1})
        obs2 = Observation(state={"t": 2})
        a0 = TaskAction(action_type="guess", task_detail="0")
        a1 = TaskAction(action_type="guess", task_detail="1")

        ep = Episode(
            transitions=[
                Transition(
                    observation=obs0,
                    action=a0,
                    reward=Reward(external=0.0),
                    next_observation=obs1,
                    done=False,
                    info={"group_id": "g1"},
                ),
                Transition(
                    observation=obs1,
                    action=a1,
                    reward=Reward(external=1.0),
                    next_observation=obs2,
                    done=True,
                    info={"group_id": "g1"},
                ),
            ]
        )
        batch = build_grpo_batch(
            episodes=[ep],
            value_fn=lambda _obs: 0.0,
            gamma=1.0,
            lam=1.0,
        )
        self.assertEqual(batch.group_ids, ["g1", "g1"])
        self.assertEqual(batch.centered_advantages, [0.0, 0.0])

