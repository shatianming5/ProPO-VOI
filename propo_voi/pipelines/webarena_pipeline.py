from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agents.webarena import DirectWebArenaAgent, ProbeFirstWebArenaAgent, VOIWebArenaAgent, extract_webarena_features
from ..core.trajectory import Episode
from ..data.webarena import WebArenaTask, load_webarena_tasks
from ..envs.external_driver import DriverProtocol
from ..envs.webarena_env import MockWebArenaDriver, WebArenaEnv
from ..eval.metrics import EpisodeSummary, aggregate_metrics, summarize_episode
from ..llm.base import LLMBackend
from ..models.logreg import LogisticRegression, TrainingSample
from ..rollout import rollout_episode


@dataclass(slots=True, frozen=True)
class WebArenaEvalConfig:
    data_path: Path
    max_steps: int = 16
    cost_per_1k_tokens: float = 1.0


@dataclass(slots=True, frozen=True)
class WebArenaTrainVOIConfig(WebArenaEvalConfig):
    epochs: int = 100
    lr: float = 0.5
    l2: float = 0.0


def _episodes_to_records(
    *,
    tasks: list[WebArenaTask],
    episodes: list[Episode],
    summaries: list[EpisodeSummary],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for task, ep, summary in zip(tasks, episodes, summaries, strict=True):
        final_url = None
        errors: list[str] = []
        for tr in ep.transitions:
            state = tr.next_observation.state
            driver_obs = state.get("driver_obs") if isinstance(state.get("driver_obs"), dict) else {}
            if isinstance(driver_obs, dict) and "url" in driver_obs:
                final_url = driver_obs.get("url")
            if "error" in tr.info:
                errors.append(str(tr.info.get("error")))

        out.append(
            {
                "uid": task.uid,
                "instruction": task.instruction,
                "start_url": task.start_url,
                "success": bool(summary.success),
                "steps": int(summary.steps),
                "probes": int(summary.probes),
                "total_tokens": int(summary.total_tokens),
                "hallucination_types": list(summary.hallucination_types),
                "final_url": final_url,
                "errors": errors[-3:],
            }
        )
    return out


def evaluate_webarena(
    *,
    llm: LLMBackend,
    agent_kind: str,
    config: WebArenaEvalConfig,
    driver: DriverProtocol | None = None,
    success_model: LogisticRegression | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks = load_webarena_tasks(config.data_path)
    episodes: list[Episode] = []
    summaries: list[EpisodeSummary] = []

    if driver is None:
        driver = MockWebArenaDriver()

    if agent_kind == "direct":
        agent = DirectWebArenaAgent(llm=llm)
    elif agent_kind == "probe_first":
        agent = ProbeFirstWebArenaAgent(llm=llm)
    elif agent_kind == "voi":
        if success_model is None:
            raise ValueError("success_model is required for agent_kind=voi")
        agent = VOIWebArenaAgent(llm=llm, success_model=success_model, cost_per_1k_tokens=config.cost_per_1k_tokens)
    else:
        raise ValueError(f"Unknown agent_kind: {agent_kind}")

    for t in tasks:
        env = WebArenaEnv(task=t, driver=driver, cost_per_1k_tokens=config.cost_per_1k_tokens)
        episode, _stats = rollout_episode(
            env=env,
            agent=agent,
            max_steps=int(config.max_steps),
            beta_internal=0.0,
            group_id=t.uid,
            info_hook=lambda _obs, act: dict(getattr(act, "payload", {})),
        )
        episodes.append(episode)
        summaries.append(summarize_episode(episode))

    metrics = aggregate_metrics(summaries)
    records = _episodes_to_records(tasks=tasks, episodes=episodes, summaries=summaries)
    return metrics, records


def train_voi_webarena(
    *,
    llm: LLMBackend,
    config: WebArenaTrainVOIConfig,
    driver: DriverProtocol | None = None,
) -> tuple[LogisticRegression, dict[str, Any]]:
    tasks = load_webarena_tasks(config.data_path)
    direct = DirectWebArenaAgent(llm=llm)
    probe_first = ProbeFirstWebArenaAgent(llm=llm)

    if driver is None:
        driver = MockWebArenaDriver()

    samples: list[TrainingSample] = []
    for task in tasks:
        env0 = WebArenaEnv(task=task, driver=driver, cost_per_1k_tokens=config.cost_per_1k_tokens)
        obs0 = env0.reset()
        x0 = extract_webarena_features(observation=obs0, probe_known_override=False)
        ep0, _ = rollout_episode(
            env=env0,
            agent=direct,
            max_steps=int(config.max_steps),
            beta_internal=0.0,
            group_id=task.uid,
            info_hook=lambda _obs, act: dict(getattr(act, "payload", {})),
            initial_observation=obs0,
        )
        y0 = 1 if summarize_episode(ep0).success else 0
        samples.append(TrainingSample(features=x0, label=y0))

        env1 = WebArenaEnv(task=task, driver=driver, cost_per_1k_tokens=config.cost_per_1k_tokens)
        obs1 = env1.reset()
        x1 = extract_webarena_features(observation=obs1, probe_known_override=True)
        ep1, _ = rollout_episode(
            env=env1,
            agent=probe_first,
            max_steps=int(config.max_steps),
            beta_internal=0.0,
            group_id=task.uid,
            info_hook=lambda _obs, act: dict(getattr(act, "payload", {})),
            initial_observation=obs1,
        )
        y1 = 1 if summarize_episode(ep1).success else 0
        samples.append(TrainingSample(features=x1, label=y1))

    model = LogisticRegression.init(n_features=len(samples[0].features))
    losses = model.fit(samples, epochs=int(config.epochs), lr=float(config.lr), l2=float(config.l2))
    report = {
        "samples": len(samples),
        "epochs": int(config.epochs),
        "lr": float(config.lr),
        "l2": float(config.l2),
        "loss_start": float(losses[0]) if losses else None,
        "loss_end": float(losses[-1]) if losses else None,
    }
    return model, report
