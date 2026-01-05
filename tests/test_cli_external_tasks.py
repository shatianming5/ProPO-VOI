from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from propo_voi.cli import main as cli_main


class TestCLIExternalTasks(unittest.TestCase):
    def test_webarena_cli_eval_smoke(self) -> None:
        data_path = Path(__file__).parent / "fixtures" / "webarena.jsonl"
        with tempfile.TemporaryDirectory() as td:
            runs_root = Path(td) / "runs"
            code = cli_main(
                [
                    "webarena",
                    "eval",
                    "--data-path",
                    str(data_path),
                    "--agent",
                    "probe_first",
                    "--driver",
                    "mock",
                    "--llm",
                    "mock",
                    "--runs-root",
                    str(runs_root),
                ]
            )
            self.assertEqual(code, 0)
            run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            metrics_path = run_dirs[0] / "metrics.json"
            self.assertTrue(metrics_path.exists())
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["successes"], 2)

    def test_workarena_cli_train_voi_smoke(self) -> None:
        data_path = Path(__file__).parent / "fixtures" / "workarena.json"
        with tempfile.TemporaryDirectory() as td:
            runs_root = Path(td) / "runs"
            code = cli_main(
                [
                    "workarena",
                    "train-voi",
                    "--train-path",
                    str(data_path),
                    "--driver",
                    "mock",
                    "--llm",
                    "mock",
                    "--runs-root",
                    str(runs_root),
                    "--epochs",
                    "50",
                    "--lr",
                    "1.0",
                    "--cost-per-1k-tokens",
                    "0.0",
                ]
            )
            self.assertEqual(code, 0)
            run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue((run_dirs[0] / "success_model.json").exists())
            self.assertTrue((run_dirs[0] / "metrics_voi.json").exists())

