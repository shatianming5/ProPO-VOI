from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..core.types import Observation, ProbingAction, Reward, TaskAction
from ..data.webarena import WebArenaTask
from ..llm.base import estimate_tokens
from .external_driver import DriverError, DriverProtocol, action_to_dict, coerce_reset_result, coerce_step_result


def _extract_probe_text(obs: Mapping[str, Any]) -> str | None:
    for key in ("observation_text", "dom_text", "text", "html"):
        value = obs.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


_HEAVY_OBS_KEYS = ("observation_text", "dom_text", "text", "html")


def _filter_driver_obs(obs: Mapping[str, Any], *, allow_heavy: bool) -> dict[str, Any]:
    out = dict(obs)
    if allow_heavy:
        return out
    for k in _HEAVY_OBS_KEYS:
        if k in out:
            v = out.pop(k)
            if isinstance(v, str):
                out[f"{k}_len"] = int(len(v))
    return out


@dataclass(slots=True)
class WebArenaEnv:
    """WebArena wrapper around an external simulator driver.

    Probe action (expensive): `get_observation` (expects driver to return an `observation_text`/`dom_text` string).
    Task actions: any `TaskAction` is passed through to the driver.
    """

    task: WebArenaTask
    driver: DriverProtocol
    cost_per_1k_tokens: float = 1.0
    probe_action_type: str = "get_observation"
    max_probe_chars: int = 20_000

    _probe_known: bool = field(init=False, default=False)
    _probe_text: str | None = field(init=False, default=None)
    _last_driver_obs: dict[str, Any] = field(init=False, default_factory=dict)

    def reset(self) -> Observation:
        self._probe_known = False
        self._probe_text = None
        result = coerce_reset_result(
            self.driver.reset(
            {
                "uid": self.task.uid,
                "instruction": self.task.instruction,
                "start_url": self.task.start_url,
                "meta": dict(self.task.meta),
            }
            )
        )
        self._last_driver_obs = dict(result.observation)
        return Observation(state=self._build_state(driver_obs=self._last_driver_obs))

    def _build_state(self, *, driver_obs: Mapping[str, Any]) -> dict[str, Any]:
        instruction = str(self.task.instruction)
        est_probe_tokens = int(200 + 5 * len(instruction.split()))
        return {
            "task": "webarena",
            "uid": self.task.uid,
            "instruction": self.task.instruction,
            "start_url": self.task.start_url,
            "probe_known": bool(self._probe_known),
            "probe_text": self._probe_text,
            "est_probe_tokens": est_probe_tokens,
            "driver_obs": _filter_driver_obs(driver_obs, allow_heavy=False),
            "meta": dict(self.task.meta),
        }

    def step(
        self, action: ProbingAction | TaskAction
    ) -> tuple[Observation, Reward, bool, dict[str, object]]:
        info: dict[str, object] = {"driver_name": getattr(self.driver, "name", self.driver.__class__.__name__)}
        try:
            result = coerce_step_result(self.driver.step(action_to_dict(action)))
        except Exception as exc:
            info.update({"error": str(exc), "hallucination_types": ["TH"]})
            return (
                Observation(state=self._build_state(driver_obs=self._last_driver_obs)),
                Reward(external=0.0, internal=0.0),
                True,
                info,
            )

        self._last_driver_obs = dict(result.observation)
        obs_text = _extract_probe_text(self._last_driver_obs)

        if isinstance(action, ProbingAction) and str(action.action_type) == str(self.probe_action_type):
            self._probe_known = True
            if obs_text is not None:
                truncated = obs_text[: int(self.max_probe_chars)]
                self._probe_text = truncated
                tokens = int(estimate_tokens(truncated))
            else:
                tokens = 0
            cost = float(self.cost_per_1k_tokens * (tokens / 1000.0))
            info.update({"probe_tokens": tokens, "probe_cost": cost})

        # Allow driver to set/override hallucination tags.
        if isinstance(result.info, Mapping):
            info.update({str(k): v for k, v in result.info.items()})

        next_obs = Observation(state=self._build_state(driver_obs=self._last_driver_obs))
        reward = Reward(external=float(result.reward), internal=0.0)
        return next_obs, reward, bool(result.done), info


@dataclass(slots=True)
class MockWebArenaDriver:
    """Offline driver used for unit tests (no browser, no downloads).

    Rule:
    - `get_observation` sets probed=True
    - `finish` succeeds iff (task.meta.requires_probe == False) or probed=True
    """

    name: str = "mock-webarena"
    requires_probe_default: bool = True

    _task: dict[str, Any] | None = field(init=False, default=None, repr=False)
    _probed: bool = field(init=False, default=False, repr=False)

    def reset(self, task: Mapping[str, Any]) -> DriverResetResult:
        self._task = dict(task)
        self._probed = False
        start_url = task.get("start_url")
        return {"observation": {"url": start_url, "title": "mock"}, "info": {}}

    def step(self, action: Mapping[str, Any]) -> DriverStepResult:
        if self._task is None:
            raise DriverError("Driver not reset")
        kind = str(action.get("kind") or "")
        action_type = str(action.get("action_type") or "")
        meta = self._task.get("meta") if isinstance(self._task.get("meta"), Mapping) else {}
        requires_probe = bool(meta.get("requires_probe", self.requires_probe_default))

        if kind == "probe" and action_type == "get_observation":
            self._probed = True
            return {
                "observation": {"url": self._task.get("start_url"), "observation_text": "DOM: <button>Finish</button>"},
                "reward": 0.0,
                "done": False,
                "info": {},
            }

        if kind == "task" and action_type == "finish":
            ok = (not requires_probe) or self._probed
            return {
                "observation": {"url": self._task.get("start_url"), "done": True, "success": ok},
                "reward": 1.0 if ok else 0.0,
                "done": True,
                "info": {},
            }

        if action_type:
            # Unknown but syntactically valid action: no-op.
            return {"observation": {"url": self._task.get("start_url")}, "reward": 0.0, "done": False, "info": {}}

        return {
            "observation": {"url": self._task.get("start_url")},
            "reward": 0.0,
            "done": True,
            "info": {"hallucination_types": ["TH"], "error": "Missing action_type"},
        }

    def close(self) -> None:
        self._task = None
        self._probed = False
