from __future__ import annotations

import unittest
from pathlib import Path

from propo_voi.envs.workarena_env import MockWorkArenaDriver
from propo_voi.llm import MockLLM
from propo_voi.pipelines import WorkArenaEvalConfig, WorkArenaTrainVOIConfig, evaluate_workarena, train_voi_workarena


class TestWorkArenaPipeline(unittest.TestCase):
    def test_train_and_eval_voi_pipeline_smoke(self) -> None:
        data_path = Path(__file__).parent / "fixtures" / "workarena.json"

        def respond(_prompt: str) -> str:
            return '{"kind":"task","action_type":"finish","task_detail":""}'

        llm = MockLLM(respond=respond)
        driver = MockWorkArenaDriver()

        train_cfg = WorkArenaTrainVOIConfig(
            data_path=data_path,
            max_steps=4,
            cost_per_1k_tokens=0.0,
            epochs=200,
            lr=1.0,
            l2=0.0,
        )
        model, report = train_voi_workarena(llm=llm, config=train_cfg, driver=driver)
        self.assertEqual(report["samples"], 4)

        eval_cfg = WorkArenaEvalConfig(data_path=data_path, max_steps=4, cost_per_1k_tokens=0.0)

        m_direct, _ = evaluate_workarena(llm=llm, agent_kind="direct", config=eval_cfg, driver=driver)
        self.assertEqual(m_direct["successes"], 0)

        m_probe, _ = evaluate_workarena(llm=llm, agent_kind="probe_first", config=eval_cfg, driver=driver)
        self.assertEqual(m_probe["successes"], 2)

        m_voi, _ = evaluate_workarena(llm=llm, agent_kind="voi", config=eval_cfg, driver=driver, success_model=model)
        self.assertEqual(m_voi["successes"], 2)

