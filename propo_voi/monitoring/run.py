from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def collect_system_info() -> dict[str, Any]:
    return {
        "time": _now_iso(),
        "python": sys.version.replace("\n", " "),
        "executable": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "pid": os.getpid(),
    }


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Any) -> None:
    _safe_mkdir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    _safe_mkdir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass(slots=True)
class Run:
    dir: Path

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def write_json(self, relative: str, data: Any) -> None:
        write_json(self.path(relative), data)

    def append_jsonl(self, relative: str, record: dict[str, Any]) -> None:
        append_jsonl(self.path(relative), record)


def create_run(
    *,
    runs_root: str | Path = "runs",
    name: str | None = None,
    prefix: str = "run",
    meta: dict[str, Any] | None = None,
) -> Run:
    root = Path(runs_root).expanduser().resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = name or f"{prefix}_{timestamp}_pid{os.getpid()}"
    run_dir = root / base
    run_dir.mkdir(parents=True, exist_ok=False)

    run = Run(dir=run_dir)
    run.write_json(
        "meta.json",
        {
            "run_name": base,
            "created_at": _now_iso(),
            "system": collect_system_info(),
            "meta": meta or {},
        },
    )
    return run

