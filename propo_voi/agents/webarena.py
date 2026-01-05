from __future__ import annotations

from dataclasses import dataclass, field

from ..core.belief import BernoulliBelief
from ..core.types import Action, Observation, ProbingAction, TaskAction
from ..envs.external_driver import parse_action_from_text
from ..llm.base import LLMBackend
from ..models.logreg import LogisticRegression


def build_webarena_prompt(*, observation: Observation, allow_probe: bool) -> str:
    state = observation.state
    uid = state.get("uid")
    instruction = state.get("instruction")
    start_url = state.get("start_url")
    probe_known = bool(state.get("probe_known") or False)
    probe_text = state.get("probe_text") if probe_known else None
    driver_obs = state.get("driver_obs")

    parts: list[str] = [
        "Task: WebArena (external simulator)",
        f"UID: {uid}",
        f"Instruction: {instruction}",
    ]
    if start_url:
        parts.append(f"StartURL: {start_url}")
    if driver_obs:
        parts.append(f"DriverObs: {driver_obs}")
    if probe_known and probe_text:
        parts.append("ObservationText:")
        parts.append(str(probe_text))

    parts.append("You must output ONE JSON object with fields:")
    parts.append('- kind: "probe" or "task"')
    parts.append('- action_type: string')
    parts.append('- target: string|null (optional)')
    parts.append('- task_detail: string (for kind=task)')
    parts.append("- payload: object (optional)")
    if not allow_probe:
        parts.append('IMPORTANT: kind must be "task" (probing is disallowed for this agent).')
    return "\n".join(str(p) for p in parts)


def extract_webarena_features(*, observation: Observation, probe_known_override: bool | None = None) -> list[float]:
    state = observation.state
    instr = str(state.get("instruction") or "")
    start_url = str(state.get("start_url") or "")
    probe_known = bool(state.get("probe_known") or False)
    if probe_known_override is not None:
        probe_known = bool(probe_known_override)
    meta = state.get("meta") if isinstance(state.get("meta"), dict) else {}

    instr_words = len(instr.split())
    url_len = len(start_url)
    meta_size = len(meta)
    est_probe_tokens = int(state.get("est_probe_tokens") or 0)
    return [
        float(instr_words) / 40.0,
        float(url_len) / 80.0,
        float(meta_size) / 20.0,
        float(est_probe_tokens) / 2000.0,
        1.0 if probe_known else 0.0,
    ]


@dataclass(slots=True)
class DirectWebArenaAgent:
    """Baseline: never probe; use an LLM policy for task actions."""

    llm: LLMBackend
    temperature: float = 0.0
    max_tokens: int | None = None

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, _observation: Observation) -> None:
        return

    def act(self, observation: Observation) -> Action:
        prompt = build_webarena_prompt(observation=observation, allow_probe=False)
        resp = self.llm.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens, n=1)[0]
        action = parse_action_from_text(resp.text)
        if isinstance(action, ProbingAction):
            # Enforce baseline definition: probing is disallowed.
            return TaskAction(
                action_type="finish",
                task_detail="",
                payload={
                    "llm_name": self.llm.name,
                    "prompt_tokens": int(resp.prompt_tokens),
                    "completion_tokens": int(resp.completion_tokens),
                    "total_tokens": int(resp.total_tokens),
                    "latency_s": float(resp.latency_s),
                    "hallucination_types": ["TH"],
                    "error": "Probe action returned by a no-probe agent",
                },
            )
        action.payload.update(
            {
                "llm_name": self.llm.name,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "total_tokens": int(resp.total_tokens),
                "latency_s": float(resp.latency_s),
            }
        )
        return action


@dataclass(slots=True)
class ProbeFirstWebArenaAgent:
    """Baseline: always take one `get_observation` probe, then use an LLM policy."""

    llm: LLMBackend
    probe_action_type: str = "get_observation"
    temperature: float = 0.0
    max_tokens: int | None = None

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, observation: Observation) -> None:
        if observation.state.get("probe_known"):
            self.belief = BernoulliBelief(0.9)

    def act(self, observation: Observation) -> Action:
        if not observation.state.get("probe_known"):
            return ProbingAction(action_type=str(self.probe_action_type), payload={})
        prompt = build_webarena_prompt(observation=observation, allow_probe=False)
        resp = self.llm.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens, n=1)[0]
        action = parse_action_from_text(resp.text)
        if isinstance(action, ProbingAction):
            return TaskAction(
                action_type="finish",
                task_detail="",
                payload={
                    "llm_name": self.llm.name,
                    "prompt_tokens": int(resp.prompt_tokens),
                    "completion_tokens": int(resp.completion_tokens),
                    "total_tokens": int(resp.total_tokens),
                    "latency_s": float(resp.latency_s),
                    "hallucination_types": ["TH"],
                    "error": "Probe action returned after forced probe step",
                },
            )
        action.payload.update(
            {
                "llm_name": self.llm.name,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "total_tokens": int(resp.total_tokens),
                "latency_s": float(resp.latency_s),
            }
        )
        return action


@dataclass(slots=True)
class VOIWebArenaAgent:
    """ProPO-VOI-style agent: probe if VOI(get_observation) > threshold.

    Belief is estimated by a trained success probability model:
    VOI = V_ext * (p_succ(probe=1) - p_succ(probe=0)) - cost(probe)
    """

    llm: LLMBackend
    success_model: LogisticRegression
    probe_action_type: str = "get_observation"
    ext_value: float = 1.0
    voi_threshold: float = 0.0
    cost_per_1k_tokens: float = 1.0
    temperature: float = 0.0
    max_tokens: int | None = None

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def _p_success(self, observation: Observation, *, probe_known: bool) -> float:
        feats = extract_webarena_features(observation=observation, probe_known_override=probe_known)
        return float(self.success_model.predict_proba(feats))

    def _estimate_probe_cost(self, observation: Observation) -> float:
        est_tokens = int(observation.state.get("est_probe_tokens") or 0)
        return float(self.cost_per_1k_tokens * (est_tokens / 1000.0))

    def observe(self, observation: Observation) -> None:
        probe_known = bool(observation.state.get("probe_known") or False)
        p = self._p_success(observation, probe_known=probe_known)
        self.belief = BernoulliBelief(p1=p)

    def act(self, observation: Observation) -> Action:
        probe_known = bool(observation.state.get("probe_known") or False)
        if not probe_known:
            p0 = self._p_success(observation, probe_known=False)
            p1 = self._p_success(observation, probe_known=True)
            cost = self._estimate_probe_cost(observation)
            voi = float(self.ext_value * (p1 - p0) - cost)
            if voi > self.voi_threshold:
                return ProbingAction(
                    action_type=str(self.probe_action_type),
                    payload={
                        "voi": float(voi),
                        "p_succ_no_probe": float(p0),
                        "p_succ_probe": float(p1),
                        "est_probe_cost": float(cost),
                    },
                )

        prompt = build_webarena_prompt(observation=observation, allow_probe=False)
        resp = self.llm.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens, n=1)[0]
        action = parse_action_from_text(resp.text)
        if isinstance(action, ProbingAction):
            return TaskAction(
                action_type="finish",
                task_detail="",
                payload={
                    "llm_name": self.llm.name,
                    "prompt_tokens": int(resp.prompt_tokens),
                    "completion_tokens": int(resp.completion_tokens),
                    "total_tokens": int(resp.total_tokens),
                    "latency_s": float(resp.latency_s),
                    "hallucination_types": ["TH"],
                    "error": "Probe action returned by a post-decision policy",
                },
            )
        action.payload.update(
            {
                "llm_name": self.llm.name,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "total_tokens": int(resp.total_tokens),
                "latency_s": float(resp.latency_s),
            }
        )
        return action

