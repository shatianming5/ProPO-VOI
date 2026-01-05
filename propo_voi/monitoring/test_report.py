from __future__ import annotations

import contextlib
import io
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .run import write_json


@dataclass(slots=True, frozen=True)
class TestCaseFailure:
    test_id: str
    traceback: str


@dataclass(slots=True, frozen=True)
class TestReport:
    ok: bool
    tests_run: int
    failures: list[TestCaseFailure]
    errors: list[TestCaseFailure]
    skipped: list[str]
    runtime_s: float
    output_files: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "tests_run": self.tests_run,
            "failures": [{"test_id": f.test_id, "traceback": f.traceback} for f in self.failures],
            "errors": [{"test_id": e.test_id, "traceback": e.traceback} for e in self.errors],
            "skipped": list(self.skipped),
            "runtime_s": self.runtime_s,
        }
        if self.output_files is not None:
            payload["output_files"] = dict(self.output_files)
        return payload


def run_unittest(
    *,
    tests_dir: str | Path,
    report_path: str | Path | None = None,
    verbosity: int = 2,
    capture_output: bool = False,
) -> TestReport:
    start = time.time()
    suite = unittest.TestLoader().discover(str(Path(tests_dir)))
    output_files: dict[str, str] | None = None

    if capture_output:
        runner_stream = io.StringIO()
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            runner = unittest.TextTestRunner(stream=runner_stream, verbosity=verbosity)
            result: unittest.TestResult = runner.run(suite)

        if report_path is not None:
            base_dir = Path(report_path).expanduser().resolve().parent
            base_dir.mkdir(parents=True, exist_ok=True)
            runner_path = base_dir / "tests_runner.txt"
            stdout_path = base_dir / "tests_stdout.txt"
            stderr_path = base_dir / "tests_stderr.txt"
            runner_path.write_text(runner_stream.getvalue(), encoding="utf-8")
            stdout_path.write_text(stdout_buf.getvalue(), encoding="utf-8")
            stderr_path.write_text(stderr_buf.getvalue(), encoding="utf-8")
            output_files = {
                "runner": runner_path.name,
                "stdout": stdout_path.name,
                "stderr": stderr_path.name,
            }
    else:
        runner = unittest.TextTestRunner(verbosity=verbosity)
        result = runner.run(suite)
    runtime_s = float(time.time() - start)

    failures = [TestCaseFailure(test_id=t.id(), traceback=tb) for (t, tb) in getattr(result, "failures", [])]
    errors = [TestCaseFailure(test_id=t.id(), traceback=tb) for (t, tb) in getattr(result, "errors", [])]
    skipped = [t.id() for (t, _reason) in getattr(result, "skipped", [])]

    report = TestReport(
        ok=result.wasSuccessful(),
        tests_run=int(getattr(result, "testsRun", 0)),
        failures=failures,
        errors=errors,
        skipped=skipped,
        runtime_s=runtime_s,
        output_files=output_files,
    )

    if report_path is not None:
        write_json(Path(report_path), report.to_dict())
    return report
