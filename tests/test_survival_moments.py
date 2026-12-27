import json
import math
import unittest
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy.families.state_statistics import joint_statistics
from rmtpy.survival_moments import SurvivalMoments, status


def accumulate(rows, initial=0):
    total = SurvivalMoments()
    for row in rows:
        total = total.merge(SurvivalMoments.observation(row, initial))
    return total


def standalone(rows, initial=0, partner=None):
    return joint_statistics(
        rows, initial=initial, partner=partner, state_ids=range(len(rows))
    )


class SurvivalReduction(unittest.TestCase):
    def test_one_fixed_coordinate_even_when_omissions_cross_half(self):
        rows = [(0.125, 0.875 + 2.0**-40), (0.75, 0.25), (0.75, 0.25)]
        prefix = accumulate(rows[:1])
        self.assertEqual(prefix.exact()[2], "direct")
        saved = json.loads(json.dumps(prefix.record()))
        resumed = accumulate(rows[1:]).merge(SurvivalMoments.restore(saved))
        self.assertEqual(resumed, accumulate(rows))
        leaves = [
            sum(Fraction(y) for _, y in rows[:i] + rows[i + 1 :]) / 2 for i in range(3)
        ]
        variance = Fraction(2, 3) * sum((x - sum(leaves) / 3) ** 2 for x in leaves)
        self.assertEqual(resumed.exact(), (Fraction(13, 24), variance, "complement"))
        self.assertEqual(resumed.estimates()[0]["estimate"], 13 / 24)

    def test_exact_half_and_above_half_rounded_to_the_same_point(self):
        tie = accumulate([(0.125, 0.875 + 2.0**-40), (0.875, 0.125)])
        self.assertEqual(tie.exact(), (Fraction(1, 2), Fraction(9, 64), "direct"))
        above = accumulate([(0.5, 0.5), (math.nextafter(0.5, 1.0), 0.5)])
        self.assertGreater(above.exact()[0], Fraction(1, 2))
        self.assertEqual(above.exact()[2], "complement")
        self.assertEqual(above.estimates()[0], dict(estimate=0.5, se=0.0))

    def test_support_and_range(self):
        empty = SurvivalMoments()
        self.assertEqual(empty.exact(), (None, None, "unavailable"))
        self.assertEqual(
            empty.estimates(),
            (
                dict(estimate=None, se=None),
                dict(retained=0, sizes=[], status="no_support"),
            ),
        )
        one = accumulate([(0.25, 0.75)], 1)
        self.assertEqual(
            one.estimates(),
            (
                dict(estimate=0.75, se=None),
                dict(retained=1, sizes=[], status="one_observation"),
            ),
        )
        self.assertIsNone(one.spread())
        tiny = math.ulp(0.0)
        for initial in (0, 1):
            pair = accumulate([(1.0, 0.0), (1.0, tiny)], initial)
            self.assertGreater(pair.exact()[1], 0)
            self.assertEqual(pair.spread(), tiny)
            self.assertEqual(
                pair.estimates(),
                (
                    dict(estimate=None if initial else 1.0, se=None),
                    dict(retained=2, sizes=[], status="range"),
                ),
            )

    def test_subnormal_ties_and_genuine_zero(self):
        tiny = math.ulp(0.0)
        for multiples in range(12):
            total = accumulate([(1.0, 0.0), (1.0, multiples * tiny)])
            self.assertEqual(SurvivalMoments.restore(total.record()), total)
            expected = round(multiples / 2) * tiny
            self.assertEqual(
                total.estimates()[0]["se"], None if multiples == 1 else expected
            )

    def test_invalid_input_and_display(self):
        for row, initial in (
            ((), 0),
            ((1, 0), -1),
            ((1, 0), True),
            ((1, 0), 2),
            ((-0.1, 1.1), 1),
            ((1, math.inf), 0),
            ((math.nan, 0), 0),
        ):
            with self.assertRaises(ValueError):
                SurvivalMoments.observation(row, initial)
        for n, point, error in (
            (True, 1.0, None),
            (-1, None, None),
            (0, 0.0, None),
            (1, 0.0, 0.0),
            (2, True, 0.0),
            (2, math.nan, 0.0),
            (2, 1.0, -0.1),
            (2, 1.0, math.inf),
        ):
            with self.assertRaises(ValueError):
                status(dict(estimate=point, se=error), n)

    def test_corrupt_or_noncanonical_checkpoint(self):
        for record in (
            [],
            [1, "0", "0", "0"],
            [True, "1", "1", "0", "0"],
            [0, "0", "0", "1", "1"],
            [1, 1, "1", "0", "0"],
            [1, "1", "2", "0", "0"],
            [1, "1/3", "1/9", "0", "0"],
            [2, "1", "1/4", "1", "1"],
            [2, "-1", "1", "0", "0"],
            [2, "1", "1", "1", "2"],
            [2, "1", "1", "2/2", "1"],
            [2, "1", "1", "1", "1/0"],
            [2, "1", "1", "1", "1e0"],
        ):
            with self.assertRaises(ValueError):
                SurvivalMoments.restore(record)


class StandaloneSurvival(unittest.TestCase):
    def test_repeated_and_adjacent_probabilities_at_four_times(self):
        p = np.tile([0.1, 0.55, 0.25, 0.75], (31, 1))
        p[-1, 2:] = np.nextafter(p[-1, 2:], 1.0)
        rows = np.stack([1 - p, p], axis=1)
        original = rows.copy()
        values = standalone(rows, initial=1)
        expected = np.array([0.0, 0.0, math.ulp(0.25) / 31, math.ulp(0.75) / 31])
        assert_array_equal(values["survival_se"], expected)
        assert_allclose(
            values["survival_spread"], expected * math.sqrt(31), rtol=2e-15, atol=0
        )
        for suffix in ("", "_se", "_spread"):
            assert_array_equal(
                values["survival" + suffix], values["populations" + suffix][1]
            )
        assert_array_equal(rows, original)

    def test_tiny_seed_or_complement_and_collective_trace_failure(self):
        tail = (np.arange(1.0, 5.0) ** 2) * 2.0**-600
        rows = np.ones((4, 2, 3))
        rows[:, 0, 0] = rows[:, 1, 1] = tail
        rows[:, 1, 2] = 0
        rows[-1, 1, 2] = 1e-7
        values = standalone(rows)
        se = math.sqrt(129 / 12) * 2.0**-600
        assert_array_equal(values["trace_unresolved"], [0, 0, 1])
        assert_array_equal(values["survival"], [7.5 * 2.0**-600, 1, np.nan])
        assert_array_equal(values["survival_se"], [se, se, np.nan])
        assert_array_equal(values["survival_spread"], [2 * se, 2 * se, np.nan])

    def test_measured_partner_included_below_rounding_of_other_mass(self):
        leak = 2.0**-600
        rows = np.array([(0.75, 0.25, x, 0.0) for x in (leak, 2 * leak)])[:, :, None]
        values = standalone(rows, partner=2)
        self.assertEqual(values["leakage"][0], 1.5 * leak)
        self.assertEqual(values["survival_se"][0], leak / 2)
        self.assertEqual(values["populations_se"][0, 0], leak / 2)
        self.assertEqual(values["survival_spread"][0], math.sqrt(0.5) * leak)
