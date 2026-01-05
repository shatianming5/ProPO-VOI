from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agents.text2sql import (
    DirectText2SQLAgent,
    SchemaFirstText2SQLAgent,
    VOIText2SQLAgent,
    extract_text2sql_features,
)
from ..core.trajectory import Episode
from ..data.text2sql import Text2SQLExample, load_text2sql_json
from ..envs.text2sql_env import EvalMode, Text2SQLEnv
from ..eval.metrics import EpisodeSummary, aggregate_metrics, summarize_episode
from ..llm.base import LLMBackend
from ..models.logreg import LogisticRegression, TrainingSample
from ..rollout import rollout_episode


@dataclass(slots=True, frozen=True)
class Text2SQLEvalConfig:
    data_path: Path
    db_root: Path | None = None
    eval_mode: EvalMode = "exact"
    max_steps: int = 3
    cost_per_1k_tokens: float = 1.0


@dataclass(slots=True, frozen=True)
class Text2SQLTrainVOIConfig(Text2SQLEvalConfig):
    epochs: int = 100
    lr: float = 0.5
    l2: float = 0.0


def _episodes_to_records(
    *,
    examples: list[Text2SQLExample],
    episodes: list[Episode],
    summaries: list[EpisodeSummary],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ex, ep, summary in zip(examples, episodes, summaries, strict=True):
        pred_sql = None
        hallucinations: list[str] = []
        for tr in ep.transitions:
            if "pred_sql" in tr.info:
                pred_sql = tr.info.get("pred_sql")
            if "hallucination_types" in tr.info:
                hallucinations = [str(x) for x in (tr.info.get("hallucination_types") or [])]
        out.append(
            {
                "uid": ex.uid,
                "db_id": ex.db_id,
                "success": bool(summary.success),
                "steps": int(summary.steps),
                "probes": int(summary.probes),
                "total_tokens": int(summary.total_tokens),
                "hallucination_types": list(summary.hallucination_types),
                "pred_sql": pred_sql,
                "gold_sql": ex.query,
            }
        )
    return out


def evaluate_text2sql(
    *,
    llm: LLMBackend,
    agent_kind: str,
    config: Text2SQLEvalConfig,
    success_model: LogisticRegression | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    examples = load_text2sql_json(config.data_path)
    episodes: list[Episode] = []
    summaries: list[EpisodeSummary] = []

    if agent_kind == "direct":
        agent = DirectText2SQLAgent(llm=llm)
    elif agent_kind == "schema_first":
        agent = SchemaFirstText2SQLAgent(llm=llm)
    elif agent_kind == "voi":
        if success_model is None:
            raise ValueError("success_model is required for agent_kind=voi")
        agent = VOIText2SQLAgent(llm=llm, success_model=success_model, cost_per_1k_tokens=config.cost_per_1k_tokens)
    else:
        raise ValueError(f"Unknown agent_kind: {agent_kind}")

    for ex in examples:
        env = Text2SQLEnv(
            uid=ex.uid,
            question=ex.question,
            db_id=ex.db_id,
            gold_sql=ex.query,
            db_root=config.db_root,
            eval_mode=config.eval_mode,
            cost_per_1k_tokens=config.cost_per_1k_tokens,
        )
        episode, _stats = rollout_episode(
            env=env,
            agent=agent,
            max_steps=int(config.max_steps),
            beta_internal=0.0,
            group_id=ex.db_id,
            info_hook=lambda _obs, act: dict(getattr(act, "payload", {})),
        )
        episodes.append(episode)
        summaries.append(summarize_episode(episode))

    metrics = aggregate_metrics(summaries)
    records = _episodes_to_records(examples=examples, episodes=episodes, summaries=summaries)
    return metrics, records


def train_voi_text2sql(
    *,
    llm: LLMBackend,
    config: Text2SQLTrainVOIConfig,
) -> tuple[LogisticRegression, dict[str, Any]]:
    examples = load_text2sql_json(config.data_path)
    direct = DirectText2SQLAgent(llm=llm)
    schema_first = SchemaFirstText2SQLAgent(llm=llm)

    samples: list[TrainingSample] = []

    for ex in examples:
        env0 = Text2SQLEnv(
            uid=ex.uid,
            question=ex.question,
            db_id=ex.db_id,
            gold_sql=ex.query,
            db_root=config.db_root,
            eval_mode=config.eval_mode,
            cost_per_1k_tokens=config.cost_per_1k_tokens,
        )
        obs0 = env0.reset()
        x0 = extract_text2sql_features(observation=obs0, schema_known_override=False)
        ep0, _ = rollout_episode(
            env=env0,
            agent=direct,
            max_steps=int(config.max_steps),
            beta_internal=0.0,
            group_id=ex.db_id,
            info_hook=lambda _obs, act: dict(getattr(act, "payload", {})),
            initial_observation=obs0,
        )
        y0 = 1 if summarize_episode(ep0).success else 0
        samples.append(TrainingSample(features=x0, label=y0))

        env1 = Text2SQLEnv(
            uid=ex.uid,
            question=ex.question,
            db_id=ex.db_id,
            gold_sql=ex.query,
            db_root=config.db_root,
            eval_mode=config.eval_mode,
            cost_per_1k_tokens=config.cost_per_1k_tokens,
        )
        obs1 = env1.reset()
        x1 = extract_text2sql_features(observation=obs1, schema_known_override=True)
        ep1, _ = rollout_episode(
            env=env1,
            agent=schema_first,
            max_steps=int(config.max_steps),
            beta_internal=0.0,
            group_id=ex.db_id,
            info_hook=lambda _obs, act: dict(getattr(act, "payload", {})),
            initial_observation=obs1,
        )
        y1 = 1 if summarize_episode(ep1).success else 0
        samples.append(TrainingSample(features=x1, label=y1))

    model = LogisticRegression.init(n_features=len(samples[0].features))
    losses = model.fit(samples, epochs=int(config.epochs), lr=float(config.lr), l2=float(config.l2))
    train_report = {
        "samples": len(samples),
        "epochs": int(config.epochs),
        "lr": float(config.lr),
        "l2": float(config.l2),
        "loss_start": float(losses[0]) if losses else None,
        "loss_end": float(losses[-1]) if losses else None,
    }
    return model, train_report
