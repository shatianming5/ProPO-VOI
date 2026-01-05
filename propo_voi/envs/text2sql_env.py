from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..core.types import Observation, ProbingAction, Reward, TaskAction
from ..llm.base import estimate_tokens

EvalMode = Literal["exact", "exec"]


def _normalize_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip().lower()
    sql = re.sub(r"\s+", " ", sql)
    return sql


_TABLE_REF_RE = re.compile(r"\b(?:from|join)\s+([`\"\\[]?)([a-zA-Z_][\\w]*)\\1", re.IGNORECASE)


def extract_table_refs(sql: str) -> set[str]:
    out: set[str] = set()
    for _quote, name in _TABLE_REF_RE.findall(sql):
        out.add(str(name).lower())
    return out


def resolve_sqlite_path(*, db_root: Path, db_id: str) -> Path:
    candidates = [
        db_root / db_id / f"{db_id}.sqlite",
        db_root / db_id / f"{db_id}.db",
        db_root / "database" / db_id / f"{db_id}.sqlite",
        db_root / "databases" / db_id / f"{db_id}.sqlite",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find sqlite db for db_id={db_id!r} under {db_root}")


def introspect_schema(*, db_path: Path) -> tuple[set[str], str, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]
        lines: list[str] = []
        table_set: set[str] = set()
        n_columns = 0
        for table in sorted(tables):
            table_set.add(str(table).lower())
            cursor.execute(f"PRAGMA table_info('{table}');")
            cols = cursor.fetchall()
            n_columns += int(len(cols))
            col_desc = ", ".join(f"{c[1]} {c[2]}".strip() for c in cols)  # name, type
            lines.append(f"TABLE {table}({col_desc})")
        return table_set, "\n".join(lines), n_columns
    finally:
        conn.close()


def exec_query(*, db_path: Path, sql: str) -> tuple[bool, list[tuple[Any, ...]] | None, str | None]:
    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        return True, [tuple(r) for r in rows], None
    except sqlite3.Error as exc:
        return False, None, str(exc)
    finally:
        conn.close()


@dataclass(slots=True)
class Text2SQLEnv:
    """Minimal Text-to-SQL environment for evaluation/training loops.

    - Probe: read_schema (reveals schema string)
    - Task: submit_sql (executes or compares to ground truth)
    """

    question: str
    db_id: str
    uid: str | None = None
    gold_sql: str | None = None
    db_root: Path | None = None
    eval_mode: EvalMode = "exact"
    cost_per_1k_tokens: float = 1.0

    _schema_known: bool = field(init=False, default=False)
    _schema_text: str = field(init=False, default="")
    _tables: set[str] = field(init=False, default_factory=set)
    _db_path: Path | None = field(init=False, default=None)
    _n_tables: int = field(init=False, default=0)
    _n_columns: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.eval_mode not in ("exact", "exec"):
            raise ValueError(f"Unknown eval_mode: {self.eval_mode}")
        if self.db_root is not None:
            self._db_path = resolve_sqlite_path(db_root=self.db_root, db_id=self.db_id)
            self._tables, self._schema_text, self._n_columns = introspect_schema(db_path=self._db_path)
            self._n_tables = int(len(self._tables))
        else:
            self._db_path = None
            self._tables, self._schema_text = set(), ""
            self._n_tables, self._n_columns = 0, 0

    def reset(self) -> Observation:
        self._schema_known = False
        return Observation(
            state={
                "task": "text2sql",
                "uid": self.uid,
                "question": self.question,
                "db_id": self.db_id,
                "schema_known": False,
                "schema": None,
                "n_tables": int(self._n_tables),
                "n_columns": int(self._n_columns),
            }
        )

    def step(
        self, action: ProbingAction | TaskAction
    ) -> tuple[Observation, Reward, bool, dict[str, object]]:
        hallucinations: list[str] = []
        info: dict[str, object] = {}

        if isinstance(action, ProbingAction):
            if action.action_type != "read_schema":
                hallucinations.append("TH")
                info["error"] = f"Unknown probe action_type={action.action_type!r}"
                return (
                    Observation(state={"schema_known": self._schema_known, "schema": None}),
                    Reward(external=0.0, internal=0.0),
                    True,
                    {"hallucination_types": hallucinations, **info},
                )

            self._schema_known = True
            schema_text = self._schema_text
            schema_tokens = estimate_tokens(schema_text)
            cost = float(self.cost_per_1k_tokens * (schema_tokens / 1000.0))
            info.update({"probe_tokens": schema_tokens, "probe_cost": cost})
            return (
                Observation(
                    state={
                        "task": "text2sql",
                        "uid": self.uid,
                        "question": self.question,
                        "db_id": self.db_id,
                        "schema_known": True,
                        "schema": schema_text,
                        "n_tables": int(self._n_tables),
                        "n_columns": int(self._n_columns),
                    }
                ),
                Reward(external=0.0, internal=0.0),
                False,
                info,
            )

        if isinstance(action, TaskAction):
            if action.action_type != "submit_sql":
                hallucinations.append("TH")
                info["error"] = f"Unknown task action_type={action.action_type!r}"
                return (
                    Observation(state={"schema_known": self._schema_known, "schema": None}),
                    Reward(external=0.0, internal=0.0),
                    True,
                    {"hallucination_types": hallucinations, **info},
                )

            pred_sql = str(action.task_detail or "")
            info["pred_sql"] = pred_sql

            # Schema hallucination (references to unknown tables).
            if self._tables:
                refs = extract_table_refs(pred_sql)
                unknown = sorted(r for r in refs if r not in self._tables)
                if unknown:
                    hallucinations.append("SH")
                    info["unknown_tables"] = unknown

            success = False
            if self.eval_mode == "exec" and self._db_path is not None and self.gold_sql:
                ok_pred, pred_rows, pred_err = exec_query(db_path=self._db_path, sql=pred_sql)
                ok_gold, gold_rows, gold_err = exec_query(db_path=self._db_path, sql=str(self.gold_sql))
                info.update({"pred_exec_ok": ok_pred, "gold_exec_ok": ok_gold})
                if not ok_pred:
                    hallucinations.append("CH")
                    info["pred_exec_error"] = pred_err
                if not ok_gold:
                    info["gold_exec_error"] = gold_err
                if ok_pred and ok_gold and pred_rows is not None and gold_rows is not None:
                    success = sorted(pred_rows) == sorted(gold_rows)
            else:
                if self.gold_sql is not None:
                    success = _normalize_sql(pred_sql) == _normalize_sql(str(self.gold_sql))
                else:
                    success = False

            done = True
            reward = Reward(external=1.0 if success else 0.0, internal=0.0)
            if hallucinations:
                info["hallucination_types"] = hallucinations
            return (
                Observation(
                    state={
                        "task": "text2sql",
                        "uid": self.uid,
                        "question": self.question,
                        "db_id": self.db_id,
                        "schema_known": self._schema_known,
                        "schema": self._schema_text if self._schema_known else None,
                        "n_tables": int(self._n_tables),
                        "n_columns": int(self._n_columns),
                        "done": True,
                        "success": success,
                    }
                ),
                reward,
                done,
                info,
            )

        raise TypeError(f"Unsupported action type: {type(action)}")
