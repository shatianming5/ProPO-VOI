from __future__ import annotations

import unittest

from propo_voi.algos import ProPOAgent, ProPOVOIAgent, ReActAgent
from propo_voi.envs import HiddenBitEnv
from propo_voi.rollout import rollout_episode


class TestAgentsAndRollout(unittest.TestCase):
    def test_propo_voi_probes_when_voi_positive(self) -> None:
        env = HiddenBitEnv(probe_cost=0.1, seed=0)
        agent = ProPOVOIAgent(env)
        _, stats = rollout_episode(env=env, agent=agent, max_steps=8)
        self.assertTrue(stats.success)
        self.assertEqual(stats.steps, 2)
        self.assertEqual(stats.probes, 1)
        self.assertAlmostEqual(stats.internal_return, 1.0, places=7)

    def test_propo_voi_skips_probe_when_voi_negative(self) -> None:
        env = HiddenBitEnv(probe_cost=0.6, seed=0)
        agent = ProPOVOIAgent(env)
        _, stats = rollout_episode(env=env, agent=agent, max_steps=8)
        self.assertEqual(stats.steps, 1)
        self.assertEqual(stats.probes, 0)
        self.assertAlmostEqual(stats.internal_return, 0.0, places=7)

    def test_propo_threshold_gating(self) -> None:
        env = HiddenBitEnv(probe_cost=0.1, seed=0)
        agent = ProPOAgent(env=env, entropy_threshold_bits=0.9)
        _, stats = rollout_episode(env=env, agent=agent, max_steps=8)
        self.assertEqual(stats.probes, 1)
        self.assertEqual(stats.steps, 2)

        env2 = HiddenBitEnv(probe_cost=0.1, seed=0)
        agent2 = ProPOAgent(env=env2, entropy_threshold_bits=1.1)
        _, stats2 = rollout_episode(env=env2, agent=agent2, max_steps=8)
        self.assertEqual(stats2.probes, 0)
        self.assertEqual(stats2.steps, 1)

    def test_react_parser_integration_smoke(self) -> None:
        def model(prompt: str) -> str:
            last_obs_line = [ln for ln in prompt.splitlines() if ln.strip().startswith("{")][-1]
            if "None" in last_obs_line:
                return "Thought: need info\nAction: peek()"
            return "Action: guess(1)"

        env = HiddenBitEnv(probe_cost=0.1, seed=0)
        agent = ReActAgent(model=model)
        _, stats = rollout_episode(env=env, agent=agent, max_steps=8)
        self.assertGreaterEqual(stats.steps, 1)

