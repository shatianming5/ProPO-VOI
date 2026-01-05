from __future__ import annotations

from dataclasses import dataclass

from .math import clamp, entropy_bits_bernoulli


@dataclass(slots=True)
class BernoulliBelief:
    """Belief for a hidden bit (state in {0,1}).

    p1 is P(bit == 1).
    """

    p1: float = 0.5

    def __post_init__(self) -> None:
        self.p1 = clamp(float(self.p1), 0.0, 1.0)

    @property
    def p0(self) -> float:
        return 1.0 - self.p1

    def entropy_bits(self) -> float:
        return entropy_bits_bernoulli(self.p1)

    def update_reveal(self, bit: int) -> "BernoulliBelief":
        return BernoulliBelief(1.0 if int(bit) == 1 else 0.0)

