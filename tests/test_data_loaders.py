from __future__ import annotations

import unittest
from pathlib import Path

from propo_voi.data import load_text2sql_json, load_webarena_tasks, load_workarena_tasks


class TestDataLoaders(unittest.TestCase):
    def test_load_text2sql_json(self) -> None:
        path = Path(__file__).parent / "fixtures" / "text2sql.json"
        examples = load_text2sql_json(path)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].db_id, "test_db")
        self.assertIn("COUNT", (examples[0].query or "").upper())

    def test_load_webarena_tasks_jsonl(self) -> None:
        path = Path(__file__).parent / "fixtures" / "webarena.jsonl"
        tasks = load_webarena_tasks(path)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0].uid, "t1")
        self.assertTrue(tasks[0].start_url)

    def test_load_workarena_tasks_json(self) -> None:
        path = Path(__file__).parent / "fixtures" / "workarena.json"
        tasks = load_workarena_tasks(path)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0].uid, "w1")

