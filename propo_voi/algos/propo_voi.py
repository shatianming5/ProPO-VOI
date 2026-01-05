from __future__ import annotations

from dataclasses import dataclass, field

from ..core.belief import BernoulliBelief
from ..core.types import Action, Observation, ProbingAction, TaskAction
from ..core.voi import value_of_information
from ..envs.toy_hidden_bit import HiddenBitEnv


@dataclass(slots=True)
class ProPOVOIAgent:
    """A minimal, runnable ProPO-VOI implementation for logic validation.

    This implementation focuses on the probing decision (VOI gating) and the
    data generated for training/evaluation, rather than large-scale deep RL.
    """

    env: HiddenBitEnv
    voi_threshold: float = 0.0
    ext_value: float = 1.0

    belief: BernoulliBelief = field(default_factory=BernoulliBelief)

    def reset(self) -> None:
        self.belief = BernoulliBelief(0.5)

    def observe(self, observation: Observation) -> None:
        revealed = observation.state.get("revealed_bit")
        if revealed is None:
            return
        self.belief = self.belief.update_reveal(int(revealed))

    def success_probability(self, belief: BernoulliBelief) -> float:
        # If we must guess now, the best strategy is MAP guess: P(success)=max(p0,p1).
        return float(max(belief.p0, belief.p1))

    def compute_voi(self) -> float:
        outcomes = self.env.probe_outcomes(self.belief)
        return value_of_information(
            prior=self.belief,
            outcomes=outcomes,
            success_probability=self.success_probability,
            cost=float(self.env.probe_cost),
            ext_value=float(self.ext_value),
        )

    def act(self, observation: Observation) -> Action:
        if observation.state.get("revealed_bit") is None:
            voi = self.compute_voi()
            if voi > self.voi_threshold:
                return self.env.probe_action()

        guess = 1 if self.belief.p1 >= 0.5 else 0
        return TaskAction(action_type="guess", task_detail=str(guess))


def is_probe(action: Action) -> bool:
    return isinstance(action, ProbingAction)
