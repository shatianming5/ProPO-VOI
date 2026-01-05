from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..core.belief import BernoulliBelief
from ..core.types import Observation, ProbingAction, Reward, TaskAction
from ..core.voi import ProbeOutcome


@dataclass(slots=True)
class HiddenBitEnv:
    """A tiny partially-observable environment for logic-level verification.

    Hidden state is a bit in {0,1}. The agent may:
    - Probe via ProbingAction("peek") which reveals the bit with a cost.
    - Act via TaskAction("guess", task_detail="0"|"1") to terminate with reward 1 if correct else 0.
    """

    probe_cost: float = 0.1
    seed: int | None = None

    _rng: random.Random = field(init=False)
    _hidden_bit: int | None = field(init=False, default=None)
    _revealed: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def reset(self) -> Observation:
        self._hidden_bit = int(self._rng.random() < 0.5)
        self._revealed = False
        return Observation(state={"revealed_bit": None})

    def step(self, action: ProbingAction | TaskAction) -> tuple[Observation, Reward, bool, dict[str, object]]:
        if self._hidden_bit is None:
            raise RuntimeError("Call reset() before step().")

        if isinstance(action, ProbingAction):
            if action.action_type != "peek":
                raise ValueError(f"Unknown probe action_type={action.action_type!r}")
            self._revealed = True
            obs = Observation(state={"revealed_bit": int(self._hidden_bit)})
            # External reward is not given for probing; intrinsic IG is computed by the algorithm.
            return obs, Reward(external=0.0, internal=0.0), False, {"probe_cost": float(self.probe_cost)}

        if isinstance(action, TaskAction):
            if action.action_type != "guess":
                raise ValueError(f"Unknown task action_type={action.action_type!r}")
            guess = int(action.task_detail)
            done = True
            external = 1.0 if guess == int(self._hidden_bit) else 0.0
            obs = Observation(state={"revealed_bit": int(self._hidden_bit) if self._revealed else None})
            return obs, Reward(external=external, internal=0.0), done, {"correct": bool(external == 1.0)}

        raise TypeError(f"Unsupported action type: {type(action)}")

    def probe_action(self) -> ProbingAction:
        return ProbingAction(action_type="peek")

    def probe_outcomes(self, belief: BernoulliBelief) -> list[ProbeOutcome[BernoulliBelief]]:
        # After peeking, the belief collapses to the true bit; outcomes follow the current belief.
        return [
            ProbeOutcome(probability=belief.p0, posterior=belief.update_reveal(0), meta={"revealed_bit": 0}),
            ProbeOutcome(probability=belief.p1, posterior=belief.update_reveal(1), meta={"revealed_bit": 1}),
        ]
