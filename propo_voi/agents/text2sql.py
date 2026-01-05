from __future__ import annotations

from dataclasses import dataclass, field

from ..core.belief import BernoulliBelief
from ..core.types import Action, Observation, ProbingAction, TaskAction
from ..llm.base import LLMBackend
from ..models.logreg import LogisticRegression


def build_text2sql_prompt(*, observation: Observation, include_schema: bool) -> str:
    state = observation.state
    uid = state.get("uid")
    db_id = state.get("db_id")
    question = state.get("question")
    schema = state.get("schema") if include_schema else None

    parts = ["Task: Text-to-SQL"]
    if uid is not None:
        parts.append(f"UID: {uid}")
    if db_id is not None:
        parts.append(f"DB_ID: {db_id}")
    parts.append(f"Question: {question}")
    if include_schema and schema:
        parts.append("SCHEMA:")
        parts.append(str(schema))
    parts.append("Return ONLY the SQL query.")
    return "\n".join(str(p) for p in parts)


def _estimate_schema_tokens_from_counts(n_tables: int, n_columns: int) -> int:
    # Crude heuristic, used only for VOI cost estimation before actual probe.
    return int(5 + 8 * n_tables + 2 * n_columns)


def extract_text2sql_features(*, observation: Observation, schema_known_override: bool | None = None) -> list[float]:
    state = observation.state
    question = str(state.get("question") or "")
    n_tables = int(state.get("n_tables") or 0)
    n_columns = int(state.get("n_columns") or 0)
    schema_known = bool(state.get("schema_known") or False)
    if schema_known_override is not None:
        schema_known = bool(schema_known_override)

    q_len = len(question.split())
    return [
        float(q_len) / 20.0,
        float(n_tables) / 20.0,
        float(n_columns) / 100.0,
        1.0 if schema_known else 0.0,
    ]


@dataclass(slots=True)
class DirectText2SQLAgent:
    """Baseline: never probe, always generate SQL directly."""

    llm: LLMBackend
    temperature: float = 0.0
    max_tokens: int | None = None

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, _observation: Observation) -> None:
        return

    def act(self, observation: Observation) -> Action:
        prompt = build_text2sql_prompt(observation=observation, include_schema=False)
        resp = self.llm.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens, n=1)[0]
        sql = resp.text.strip()
        return TaskAction(
            action_type="submit_sql",
            task_detail=sql,
            payload={
                "llm_name": self.llm.name,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "total_tokens": int(resp.total_tokens),
                "latency_s": float(resp.latency_s),
            },
        )


@dataclass(slots=True)
class SchemaFirstText2SQLAgent:
    """Baseline: always read schema once, then generate SQL with schema."""

    llm: LLMBackend
    temperature: float = 0.0
    max_tokens: int | None = None

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, observation: Observation) -> None:
        if observation.state.get("schema_known"):
            self.belief = BernoulliBelief(0.9)

    def act(self, observation: Observation) -> Action:
        if not observation.state.get("schema_known"):
            return ProbingAction(action_type="read_schema", payload={})

        prompt = build_text2sql_prompt(observation=observation, include_schema=True)
        resp = self.llm.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens, n=1)[0]
        sql = resp.text.strip()
        return TaskAction(
            action_type="submit_sql",
            task_detail=sql,
            payload={
                "llm_name": self.llm.name,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "total_tokens": int(resp.total_tokens),
                "latency_s": float(resp.latency_s),
            },
        )


@dataclass(slots=True)
class VOIText2SQLAgent:
    """ProPO-VOI-style agent: probe if estimated VOI(read_schema) > threshold.

    Uses a trained success-probability model as belief estimator:
    VOI = V_ext * (p_succ(schema=1) - p_succ(schema=0)) - cost(schema_read)
    """

    llm: LLMBackend
    success_model: LogisticRegression
    ext_value: float = 1.0
    voi_threshold: float = 0.0
    cost_per_1k_tokens: float = 1.0
    temperature: float = 0.0
    max_tokens: int | None = None

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def _p_success(self, observation: Observation, *, schema_known: bool) -> float:
        feats = extract_text2sql_features(observation=observation, schema_known_override=schema_known)
        return float(self.success_model.predict_proba(feats))

    def _estimate_probe_cost(self, observation: Observation) -> float:
        n_tables = int(observation.state.get("n_tables") or 0)
        n_columns = int(observation.state.get("n_columns") or 0)
        est_tokens = _estimate_schema_tokens_from_counts(n_tables, n_columns)
        return float(self.cost_per_1k_tokens * (est_tokens / 1000.0))

    def observe(self, observation: Observation) -> None:
        schema_known = bool(observation.state.get("schema_known") or False)
        p = self._p_success(observation, schema_known=schema_known)
        self.belief = BernoulliBelief(p1=p)

    def act(self, observation: Observation) -> Action:
        schema_known = bool(observation.state.get("schema_known") or False)
        if not schema_known:
            p0 = self._p_success(observation, schema_known=False)
            p1 = self._p_success(observation, schema_known=True)
            cost = self._estimate_probe_cost(observation)
            voi = float(self.ext_value * (p1 - p0) - cost)
            if voi > self.voi_threshold:
                return ProbingAction(
                    action_type="read_schema",
                    payload={
                        "voi": float(voi),
                        "p_succ_no_probe": float(p0),
                        "p_succ_probe": float(p1),
                        "est_probe_cost": float(cost),
                    },
                )

        prompt = build_text2sql_prompt(observation=observation, include_schema=schema_known)
        resp = self.llm.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens, n=1)[0]
        sql = resp.text.strip()
        return TaskAction(
            action_type="submit_sql",
            task_detail=sql,
            payload={
                "llm_name": self.llm.name,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "total_tokens": int(resp.total_tokens),
                "latency_s": float(resp.latency_s),
            },
        )

