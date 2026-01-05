from __future__ import annotations

from dataclasses import dataclass, field

from .types import Action, Observation, Reward


@dataclass(slots=True)
class Transition:
    observation: Observation
    action: Action
    reward: Reward
    next_observation: Observation
    done: bool
    info: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class Episode:
    transitions: list[Transition] = field(default_factory=list)

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    @property
    def done(self) -> bool:
        return bool(self.transitions and self.transitions[-1].done)

