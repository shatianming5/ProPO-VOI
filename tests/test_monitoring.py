from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from propo_voi.monitoring import create_run, run_unittest


class TestMonitoring(unittest.TestCase):
    def test_create_run_writes_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = create_run(runs_root=td, name="demo", prefix="x", meta={"k": 1})
            meta = json.loads((run.dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["run_name"], "demo")
            self.assertEqual(meta["meta"]["k"], 1)

    def test_run_unittest_capture_output_writes_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "test_dummy.py").write_text(
                "import unittest\n\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(1+1, 2)\n",
                encoding="utf-8",
            )
            report_path = root / "report.json"
            report = run_unittest(
                tests_dir=root,
                report_path=report_path,
                verbosity=1,
                capture_output=True,
            )
            self.assertTrue(report.ok)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertIn("output_files", payload)
            for name in payload["output_files"].values():
                self.assertTrue((root / name).exists())

