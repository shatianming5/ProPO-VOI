from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from propo_voi.llm import MockLLM
from propo_voi.pipelines import Text2SQLEvalConfig, Text2SQLTrainVOIConfig, evaluate_text2sql, train_voi_text2sql


class TestText2SQLPipeline(unittest.TestCase):
    def test_train_and_eval_voi_pipeline_smoke(self) -> None:
        data_path = Path(__file__).parent / "fixtures" / "text2sql.json"

        def respond(prompt: str) -> str:
            # Needs schema to succeed.
            if "SCHEMA:" in prompt:
                return "SELECT COUNT(*) FROM users"
            return "SELECT 0"

        llm = MockLLM(respond=respond)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_root = root / "db"
            db_dir = db_root / "test_db"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "test_db.sqlite"

            conn = sqlite3.connect(str(db_path))
            try:
                cur = conn.cursor()
                cur.execute("CREATE TABLE users(id INTEGER, name TEXT);")
                cur.execute("INSERT INTO users VALUES (1, 'a');")
                conn.commit()
            finally:
                conn.close()

            train_cfg = Text2SQLTrainVOIConfig(
                data_path=data_path,
                db_root=db_root,
                eval_mode="exact",
                epochs=200,
                lr=1.0,
                l2=0.0,
            )
            model, report = train_voi_text2sql(llm=llm, config=train_cfg)
            self.assertEqual(report["samples"], 2)

            eval_cfg = Text2SQLEvalConfig(data_path=data_path, db_root=db_root, eval_mode="exact")

            m_direct, _ = evaluate_text2sql(llm=llm, agent_kind="direct", config=eval_cfg)
            self.assertEqual(m_direct["successes"], 0)

            m_schema, _ = evaluate_text2sql(llm=llm, agent_kind="schema_first", config=eval_cfg)
            self.assertEqual(m_schema["successes"], 1)

            m_voi, _ = evaluate_text2sql(llm=llm, agent_kind="voi", config=eval_cfg, success_model=model)
            self.assertEqual(m_voi["successes"], 1)

