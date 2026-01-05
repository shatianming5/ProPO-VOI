from __future__ import annotations

import unittest

from propo_voi.core.belief import BernoulliBelief
from propo_voi.core.voi import value_of_information
from propo_voi.envs import HiddenBitEnv


class TestVOI(unittest.TestCase):
    def test_value_of_information_positive_when_cost_low(self) -> None:
        env = HiddenBitEnv(probe_cost=0.1, seed=0)
        belief = BernoulliBelief(0.5)
        voi = value_of_information(
            prior=belief,
            outcomes=env.probe_outcomes(belief),
            success_probability=lambda b: max(b.p0, b.p1),
            cost=env.probe_cost,
            ext_value=1.0,
        )
        self.assertAlmostEqual(voi, 0.4, places=7)

    def test_value_of_information_negative_when_cost_high(self) -> None:
        env = HiddenBitEnv(probe_cost=0.6, seed=0)
        belief = BernoulliBelief(0.5)
        voi = value_of_information(
            prior=belief,
            outcomes=env.probe_outcomes(belief),
            success_probability=lambda b: max(b.p0, b.p1),
            cost=env.probe_cost,
            ext_value=1.0,
        )
        self.assertAlmostEqual(voi, -0.1, places=7)

