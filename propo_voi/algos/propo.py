from __future__ import annotations

from dataclasses import dataclass, field

from ..core.belief import BernoulliBelief
from ..core.types import Action, Observation, TaskAction
from ..envs.toy_hidden_bit import HiddenBitEnv


@dataclass(slots=True)
class ProPOAgent:
    """ProPO baseline: fixed-threshold probing (no VOI)."""

    env: HiddenBitEnv
    entropy_threshold_bits: float = 0.5

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, observation: Observation) -> None:
        revealed = observation.state.get("revealed_bit")
        if revealed is None:
            return
        self.belief = self.belief.update_reveal(int(revealed))

    def act(self, observation: Observation) -> Action:
        if observation.state.get("revealed_bit") is None:
            if self.belief.entropy_bits() > self.entropy_threshold_bits:
                return self.env.probe_action()
        guess = 1 if self.belief.p1 >= 0.5 else 0
        return TaskAction(action_type="guess", task_detail=str(guess))

