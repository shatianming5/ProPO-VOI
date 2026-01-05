from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.trajectory import Episode
from ..core.types import ProbingAction
from ..core.math import safe_div


def _as_list(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


@dataclass(slots=True, frozen=True)
class EpisodeSummary:
    success: bool
    steps: int
    probes: int
    total_tokens: int
    hallucination_types: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "steps": self.steps,
            "probes": self.probes,
            "total_tokens": self.total_tokens,
            "hallucination_types": list(self.hallucination_types),
        }


def summarize_episode(episode: Episode) -> EpisodeSummary:
    steps = len(episode.transitions)
    probes = 0
    total_tokens = 0
    hallucinations: set[str] = set()

    external_return = 0.0
    for tr in episode.transitions:
        external_return += float(tr.reward.external)
        if isinstance(tr.action, ProbingAction):
            probes += 1
        info = tr.info or {}
        total_tokens += int(info.get("total_tokens", 0))
        total_tokens += int(info.get("probe_tokens", 0))
        for t in _as_list(info.get("hallucination_types")):
            hallucinations.add(str(t))

    success = bool(external_return > 0.0)
    return EpisodeSummary(
        success=success,
        steps=steps,
        probes=probes,
        total_tokens=total_tokens,
        hallucination_types=tuple(sorted(hallucinations)),
    )


def aggregate_metrics(summaries: list[EpisodeSummary]) -> dict[str, Any]:
    n = len(summaries)
    successes = sum(1 for s in summaries if s.success)
    hallucinated = sum(1 for s in summaries if len(s.hallucination_types) > 0)
    total_tokens = sum(int(s.total_tokens) for s in summaries)
    total_steps = sum(int(s.steps) for s in summaries)
    total_probes = sum(int(s.probes) for s in summaries)

    per_type: dict[str, int] = {}
    for s in summaries:
        for t in s.hallucination_types:
            per_type[t] = per_type.get(t, 0) + 1

    spt = 0.0
    if total_tokens > 0:
        spt = float(1000.0 * safe_div(float(successes), float(total_tokens)))

    return {
        "episodes": n,
        "successes": successes,
        "sr": float(safe_div(float(successes), float(n))),
        "hcr": float(safe_div(float(hallucinated), float(n))),
        "spt": spt,
        "total_tokens": int(total_tokens),
        "avg_tokens": float(safe_div(float(total_tokens), float(n))),
        "avg_steps": float(safe_div(float(total_steps), float(n))),
        "probe_ratio": float(safe_div(float(total_probes), float(total_steps))),
        "hallucination_rates": {k: float(safe_div(float(v), float(n))) for k, v in sorted(per_type.items())},
    }

