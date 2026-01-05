from __future__ import annotations

import unittest

from propo_voi.train import GRPOTrainConfig, PPOTrainConfig, train_grpo_hidden_bit, train_ppo_hidden_bit


class TestToyTraining(unittest.TestCase):
    def test_ppo_training_improves_success(self) -> None:
        cfg = PPOTrainConfig(
            seed=0,
            iterations=60,
            episodes_per_iter=128,
            max_steps=2,
            policy_lr=2.0,
            value_lr=1.0,
            beta_internal=0.0,
        )
        _, _, hist = train_ppo_hidden_bit(probe_cost=0.1, config=cfg)
        self.assertEqual(len(hist), 60)
        self.assertGreaterEqual(hist[-1].avg_success, 0.9)
        self.assertGreaterEqual(hist[-1].avg_probes, 0.8)

    def test_grpo_training_improves_success(self) -> None:
        cfg = GRPOTrainConfig(
            seed=0,
            iterations=60,
            episodes_per_iter=128,
            max_steps=2,
            policy_lr=2.0,
            value_lr=1.0,
            beta_internal=0.0,
        )
        _, _, hist = train_grpo_hidden_bit(probe_cost=0.1, config=cfg)
        self.assertEqual(len(hist), 60)
        self.assertGreaterEqual(hist[-1].avg_success, 0.9)
        self.assertGreaterEqual(hist[-1].avg_probes, 0.8)

