from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ActionKind = Literal["probe", "task"]


@dataclass(slots=True)
class ProbingAction:
    action_type: str
    target: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    kind: ActionKind = field(default="probe", init=False)


@dataclass(slots=True)
class TaskAction:
    action_type: str
    task_detail: str
    payload: dict[str, Any] = field(default_factory=dict)
    kind: ActionKind = field(default="task", init=False)


Action = ProbingAction | TaskAction


@dataclass(slots=True)
class Observation:
    state: dict[str, Any]
    context: dict[str, Any] | None = None


@dataclass(slots=True)
class Reward:
    external: float
    internal: float = 0.0

    def total(self, *, beta_internal: float = 1.0) -> float:
        return float(self.external + beta_internal * self.internal)

