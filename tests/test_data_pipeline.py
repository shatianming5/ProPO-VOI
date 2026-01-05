from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from propo_voi.data.jsonl import read_jsonl
from propo_voi.data.pipeline import (
    default_processed_path,
    is_macos,
    main as pipeline_main,
    process,
    resolve_raw_path,
    verify_raw,
)
from propo_voi.data.text2sql import load_text2sql_json
from propo_voi.data.webarena import load_webarena_tasks
from propo_voi.data.workarena import load_workarena_tasks


class TestDataPipeline(unittest.TestCase):
    def test_verify_and_process_text2sql_with_input_override(self) -> None:
        raw = Path(__file__).parent / "fixtures" / "text2sql.json"
        verify = verify_raw(dataset="spider", split="train", raw_path=raw)
        self.assertEqual(verify.count, 1)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "processed.jsonl"
            result = process(dataset="spider", split="train", raw_path=raw, processed_path=out)
            self.assertEqual(result.count, 1)
            records = read_jsonl(out)
            self.assertEqual(len(records), 1)

            roundtrip = load_text2sql_json(out)
            self.assertEqual(len(roundtrip), 1)
            self.assertEqual(roundtrip[0].db_id, "test_db")

    def test_verify_and_process_webarena_with_input_override(self) -> None:
        raw = Path(__file__).parent / "fixtures" / "webarena.jsonl"
        verify = verify_raw(dataset="webarena", split="test", raw_path=raw)
        self.assertEqual(verify.count, 2)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "processed.jsonl"
            result = process(dataset="webarena", split="test", raw_path=raw, processed_path=out)
            self.assertEqual(result.count, 2)
            roundtrip = load_webarena_tasks(out)
            self.assertEqual(len(roundtrip), 2)
            self.assertTrue(roundtrip[0].start_url)

    def test_verify_and_process_workarena_with_input_override(self) -> None:
        raw = Path(__file__).parent / "fixtures" / "workarena.json"
        verify = verify_raw(dataset="workarena", split="test", raw_path=raw)
        self.assertEqual(verify.count, 2)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "processed.jsonl"
            result = process(dataset="workarena", split="test", raw_path=raw, processed_path=out)
            self.assertEqual(result.count, 2)
            roundtrip = load_workarena_tasks(out)
            self.assertEqual(len(roundtrip), 2)

    def test_resolve_raw_path_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw" / "spider"
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_path = raw_dir / "train.json"
            raw_path.write_text(
                json.dumps(
                    [
                        {
                            "question": "q",
                            "db_id": "db",
                            "query": "SELECT 1",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            resolved = resolve_raw_path(data_root=root, dataset="spider", split="train")
            self.assertEqual(resolved, raw_path)

            processed = default_processed_path(data_root=root, dataset="spider", split="train")
            self.assertEqual(processed, root / "processed" / "spider" / "train.jsonl")

    def test_pipeline_cli_download_blocked_on_macos(self) -> None:
        if not is_macos():
            self.skipTest("download safety guard is only enforced on macOS")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                pipeline_main(
                    [
                        "download",
                        "--dataset",
                        "spider",
                        "--data-root",
                        td,
                        "--url",
                        "https://example.com/fake.zip",
                    ]
                )

    def test_prepare_skip_missing(self) -> None:
        raw_fixture = Path(__file__).parent / "fixtures" / "text2sql.json"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw" / "spider"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / "train.json").write_text(raw_fixture.read_text(encoding="utf-8"), encoding="utf-8")

            code = pipeline_main(["prepare", "--dataset", "spider", "--data-root", td, "--skip-missing"])
            self.assertEqual(code, 0)
            self.assertTrue((root / "processed" / "spider" / "train.jsonl").exists())
