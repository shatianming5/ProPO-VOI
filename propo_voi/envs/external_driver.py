from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Protocol

from ..core.types import Action, ProbingAction, TaskAction


class DriverProtocol(Protocol):
    """Protocol for external simulators (WebArena/WorkArena/etc.).

    The goal is to make simulator integration optional: this repo provides the
    wrapper logic, logging, and validation, but does not vendor any simulator.
    """

    name: str

    def reset(self, task: Mapping[str, Any]) -> "DriverResetResult":
        """Start a new episode for `task` and return initial observation."""

    def step(self, action: Mapping[str, Any]) -> "DriverStepResult":
        """Apply one action and return (obs, reward, done, info)."""

    def close(self) -> None:
        """Release any simulator resources (best-effort)."""


@dataclass(slots=True)
class DriverResetResult:
    observation: dict[str, Any]
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DriverStepResult:
    observation: dict[str, Any]
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class DriverError(RuntimeError):
    pass


def coerce_reset_result(obj: object) -> DriverResetResult:
    """Accept either DriverResetResult or a dict-like payload."""

    if isinstance(obj, DriverResetResult):
        return obj
    if isinstance(obj, Mapping):
        obs = obj.get("observation")
        if not isinstance(obs, Mapping):
            raise DriverError("reset result missing observation mapping")
        info = obj.get("info")
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        return DriverResetResult(observation=dict(obs), info=info_dict)
    if hasattr(obj, "observation"):
        obs = getattr(obj, "observation")
        info = getattr(obj, "info", {})
        if not isinstance(obs, Mapping):
            raise DriverError("reset result observation is not a mapping")
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        return DriverResetResult(observation=dict(obs), info=info_dict)
    raise DriverError(f"Unsupported reset result type: {type(obj)}")


def coerce_step_result(obj: object) -> DriverStepResult:
    """Accept either DriverStepResult or a dict-like payload."""

    if isinstance(obj, DriverStepResult):
        return obj
    if isinstance(obj, Mapping):
        obs = obj.get("observation")
        if not isinstance(obs, Mapping):
            raise DriverError("step result missing observation mapping")
        reward = float(obj.get("reward", 0.0))
        done = bool(obj.get("done", False))
        info = obj.get("info")
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        return DriverStepResult(observation=dict(obs), reward=reward, done=done, info=info_dict)
    if hasattr(obj, "observation") and hasattr(obj, "reward") and hasattr(obj, "done"):
        obs = getattr(obj, "observation")
        reward = float(getattr(obj, "reward"))
        done = bool(getattr(obj, "done"))
        info = getattr(obj, "info", {})
        if not isinstance(obs, Mapping):
            raise DriverError("step result observation is not a mapping")
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        return DriverStepResult(observation=dict(obs), reward=reward, done=done, info=info_dict)
    raise DriverError(f"Unsupported step result type: {type(obj)}")


def action_to_dict(action: Action) -> dict[str, Any]:
    if isinstance(action, ProbingAction):
        return {
            "kind": "probe",
            "action_type": str(action.action_type),
            "target": action.target,
            "payload": dict(action.payload),
        }
    if isinstance(action, TaskAction):
        return {
            "kind": "task",
            "action_type": str(action.action_type),
            "task_detail": str(action.task_detail),
            "payload": dict(action.payload),
        }
    raise TypeError(f"Unsupported action type: {type(action)}")


def dict_to_action(data: Mapping[str, Any]) -> Action:
    kind = str(data.get("kind") or "").strip().lower()
    action_type = str(data.get("action_type") or data.get("action") or "").strip()
    payload = data.get("payload")
    payload_dict = dict(payload) if isinstance(payload, Mapping) else {}

    if not action_type:
        raise ValueError("Missing action_type/action in action JSON")

    if kind == "probe":
        target = data.get("target") if data.get("target") is not None else data.get("selector")
        return ProbingAction(action_type=action_type, target=str(target) if target is not None else None, payload=payload_dict)

    if kind == "task":
        detail = data.get("task_detail")
        if detail is None:
            detail = data.get("detail")
        if detail is None:
            detail = data.get("text")
        return TaskAction(action_type=action_type, task_detail=str(detail or ""), payload=payload_dict)

    raise ValueError(f"Unsupported kind={kind!r} in action JSON (expected 'probe' or 'task')")


def extract_first_json(text: str) -> object:
    """Extract the first JSON value from `text` (robust to code fences)."""

    s = str(text).strip()
    if not s:
        raise ValueError("Empty model output; expected JSON")

    decoder = json.JSONDecoder()
    # Fast path: direct JSON.
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # Search for a JSON object/array within the text.
    for start in range(len(s)):
        if s[start] not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(s[start:])
            return value
        except json.JSONDecodeError:
            continue
    raise ValueError("Could not find JSON in model output")


def parse_action_from_text(text: str) -> Action:
    value = extract_first_json(text)
    if isinstance(value, list):
        if not value:
            raise ValueError("Empty JSON list; expected an action object")
        value = value[0]
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected JSON object for action, got {type(value)}")
    return dict_to_action(value)


def load_python_driver(spec: str, *, factory: str = "create_driver", kwargs: Mapping[str, Any] | None = None) -> DriverProtocol:
    """Load a driver from `python:<module>[:factory]` or `<module>[:factory]`."""

    s = str(spec).strip()
    if s.startswith("python:"):
        s = s[len("python:") :]
    module_name = s
    factory_name = factory
    if ":" in s:
        module_name, factory_name = s.rsplit(":", 1)
    module = import_module(module_name)
    fn = getattr(module, factory_name, None)
    if fn is None or not callable(fn):
        raise DriverError(f"Driver factory {factory_name!r} not found/callable in module {module_name!r}")
    driver = fn(**(dict(kwargs) if kwargs else {}))
    if not hasattr(driver, "reset") or not hasattr(driver, "step"):
        raise DriverError(f"Loaded object does not look like a driver: {driver!r}")
    return driver


@dataclass(slots=True)
class SubprocessJSONLDriver:
    """Driver wrapper talking to an external simulator over JSONL stdin/stdout.

    This is meant as a lowest-common-denominator integration path:
    you can wrap WebArena/WorkArena (or any simulator) in a tiny adapter process.
    """

    command: list[str]
    cwd: str | None = None
    env: dict[str, str] | None = None
    timeout_s: float = 120.0
    name: str = "subprocess-jsonl"

    _proc: subprocess.Popen[str] | None = field(init=False, default=None, repr=False)
    _selector: selectors.BaseSelector | None = field(init=False, default=None, repr=False)

    def _ensure_started(self) -> None:
        if self._proc is not None:
            return
        merged_env = dict(os.environ)
        if self.env:
            merged_env.update({str(k): str(v) for k, v in self.env.items()})
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            cwd=self.cwd,
            env=merged_env,
            bufsize=1,
        )
        if self._proc.stdin is None or self._proc.stdout is None:
            raise DriverError("Failed to open subprocess pipes")
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._proc.stdout, selectors.EVENT_READ)

    def _rpc(self, request: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        assert self._selector is not None

        self._proc.stdin.write(json.dumps(dict(request), ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        events = self._selector.select(timeout=float(self.timeout_s))
        if not events:
            raise TimeoutError(f"Timed out waiting for simulator response ({self.timeout_s}s)")
        line = self._proc.stdout.readline()
        if not line:
            code = self._proc.poll()
            raise DriverError(f"Simulator subprocess closed unexpectedly (returncode={code})")
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DriverError(f"Invalid JSONL response: {line!r}") from exc
        if not isinstance(resp, dict):
            raise DriverError(f"Invalid response type: {type(resp)}")
        return resp

    def reset(self, task: Mapping[str, Any]) -> DriverResetResult:
        resp = self._rpc({"op": "reset", "task": dict(task)})
        obs = resp.get("observation")
        if not isinstance(obs, dict):
            raise DriverError("reset response missing observation dict")
        info = resp.get("info")
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        return DriverResetResult(observation=dict(obs), info=info_dict)

    def step(self, action: Mapping[str, Any]) -> DriverStepResult:
        resp = self._rpc({"op": "step", "action": dict(action)})
        obs = resp.get("observation")
        if not isinstance(obs, dict):
            raise DriverError("step response missing observation dict")
        reward = float(resp.get("reward", 0.0))
        done = bool(resp.get("done", False))
        info = resp.get("info")
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        return DriverStepResult(observation=dict(obs), reward=reward, done=done, info=info_dict)

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
        finally:
            self._proc = None
            if self._selector is not None:
                try:
                    self._selector.close()
                except Exception:
                    pass
                self._selector = None


def resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()
