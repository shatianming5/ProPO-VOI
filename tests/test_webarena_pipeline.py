from __future__ import annotations

import unittest
from pathlib import Path

from propo_voi.envs.webarena_env import MockWebArenaDriver
from propo_voi.llm import MockLLM
from propo_voi.pipelines import WebArenaEvalConfig, WebArenaTrainVOIConfig, evaluate_webarena, train_voi_webarena


class TestWebArenaPipeline(unittest.TestCase):
    def test_train_and_eval_voi_pipeline_smoke(self) -> None:
        data_path = Path(__file__).parent / "fixtures" / "webarena.jsonl"

        def respond(_prompt: str) -> str:
            return '{"kind":"task","action_type":"finish","task_detail":""}'

        llm = MockLLM(respond=respond)
        driver = MockWebArenaDriver()

        train_cfg = WebArenaTrainVOIConfig(
            data_path=data_path,
            max_steps=4,
            cost_per_1k_tokens=0.0,
            epochs=200,
            lr=1.0,
            l2=0.0,
        )
        model, report = train_voi_webarena(llm=llm, config=train_cfg, driver=driver)
        self.assertEqual(report["samples"], 4)

        eval_cfg = WebArenaEvalConfig(data_path=data_path, max_steps=4, cost_per_1k_tokens=0.0)

        m_direct, _ = evaluate_webarena(llm=llm, agent_kind="direct", config=eval_cfg, driver=driver)
        self.assertEqual(m_direct["successes"], 0)

        m_probe, _ = evaluate_webarena(llm=llm, agent_kind="probe_first", config=eval_cfg, driver=driver)
        self.assertEqual(m_probe["successes"], 2)

        m_voi, _ = evaluate_webarena(llm=llm, agent_kind="voi", config=eval_cfg, driver=driver, success_model=model)
        self.assertEqual(m_voi["successes"], 2)

