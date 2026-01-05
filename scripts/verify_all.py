#!/usr/bin/env python3
from __future__ import annotations

import compileall
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from propo_voi.algos import ProPOAgent, ProPOVOIAgent, ReActAgent  # noqa: E402
from propo_voi.data.pipeline import main as data_main  # noqa: E402
from propo_voi.envs import HiddenBitEnv  # noqa: E402
from propo_voi.rollout import rollout_episode  # noqa: E402
from propo_voi.train import GRPOTrainConfig, PPOTrainConfig, train_grpo_hidden_bit, train_ppo_hidden_bit  # noqa: E402


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def run_compile() -> None:
    ok = compileall.compile_dir(str(REPO_ROOT / "propo_voi"), quiet=1)
    _assert(ok, "compileall failed for propo_voi/")
    ok = compileall.compile_dir(str(REPO_ROOT / "tests"), quiet=1)
    _assert(ok, "compileall failed for tests/")
    print("[OK] compileall")


def run_tests() -> None:
    import unittest

    suite = unittest.TestLoader().discover(str(REPO_ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    _assert(result.wasSuccessful(), "unit tests failed")
    print("[OK] unit tests")


def run_rollouts() -> None:
    env = HiddenBitEnv(probe_cost=0.1, seed=0)

    agent = ProPOVOIAgent(env)
    _, stats = rollout_episode(env=env, agent=agent, max_steps=8)
    _assert(stats.steps >= 1, "ProPO-VOI rollout produced no steps")
    print(f"[OK] rollout propo_voi: {stats}")

    env2 = HiddenBitEnv(probe_cost=0.1, seed=0)
    agent2 = ProPOAgent(env=env2, entropy_threshold_bits=0.9)
    _, stats2 = rollout_episode(env=env2, agent=agent2, max_steps=8)
    _assert(stats2.steps >= 1, "ProPO rollout produced no steps")
    print(f"[OK] rollout propo: {stats2}")

    def model(prompt: str) -> str:
        # Peek when unrevealed, else guess revealed.
        lines = prompt.splitlines()
        obs_line = next((ln for ln in reversed(lines) if ln.strip().startswith("{")), "")
        if "None" in obs_line:
            return "Thought: need info\nAction: peek()"
        if "1" in obs_line:
            return "Action: guess(1)"
        return "Action: guess(0)"

    env3 = HiddenBitEnv(probe_cost=0.1, seed=0)
    agent3 = ReActAgent(model=model)
    _, stats3 = rollout_episode(env=env3, agent=agent3, max_steps=8)
    _assert(stats3.steps >= 1, "ReAct rollout produced no steps")
    print(f"[OK] rollout react: {stats3}")


def run_data_pipeline_smoke() -> None:
    # Use local fixtures; do not download.
    fixtures = REPO_ROOT / "tests" / "fixtures"
    text2sql = fixtures / "text2sql.json"
    webarena = fixtures / "webarena.jsonl"
    workarena = fixtures / "workarena.json"

    _assert(text2sql.exists(), f"Missing fixture: {text2sql}")
    _assert(webarena.exists(), f"Missing fixture: {webarena}")
    _assert(workarena.exists(), f"Missing fixture: {workarena}")

    _assert(data_main(["verify", "--dataset", "spider", "--input", str(text2sql)]) == 0, "verify spider failed")
    _assert(data_main(["verify", "--dataset", "webarena", "--input", str(webarena)]) == 0, "verify webarena failed")
    _assert(data_main(["verify", "--dataset", "workarena", "--input", str(workarena)]) == 0, "verify workarena failed")
    print("[OK] data verify (fixtures)")


def run_training_smoke() -> None:
    cfg = PPOTrainConfig(iterations=5, episodes_per_iter=64, max_steps=2, seed=0)
    _, _, hist = train_ppo_hidden_bit(probe_cost=0.1, config=cfg)
    _assert(len(hist) == 5, "PPO training smoke did not run expected iterations")

    cfg2 = GRPOTrainConfig(iterations=5, episodes_per_iter=64, max_steps=2, seed=0)
    _, _, hist2 = train_grpo_hidden_bit(probe_cost=0.1, config=cfg2)
    _assert(len(hist2) == 5, "GRPO training smoke did not run expected iterations")
    print("[OK] training smoke (ppo/grpo)")


def main() -> int:
    run_compile()
    run_tests()
    run_rollouts()
    run_data_pipeline_smoke()
    run_training_smoke()
    print("[OK] all checks passed (no downloads)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
