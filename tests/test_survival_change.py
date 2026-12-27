import json
import math
import unittest
from fractions import Fraction

from rmtpy.survival_change import ChangeMoments

FORWARD, REVERSE = (1, 0), (0, 1)


def accumulate(rows, initial=0):
    total = ChangeMoments()
    for a, b in rows:
        total = total.merge(ChangeMoments.observation(a, b, initial))
    return total


def pairs(first, second):
    return [((a, 1 - a), (b, 1 - b)) for a, b in zip(first, second, strict=True)]


class PairedSurvivalReduction(unittest.TestCase):
    def test_common_support_and_one_observation(self):
        omitted = accumulate([(None, (0, 1)), ((1, 0), None), (None, None)])
        self.assertEqual(omitted.exact(FORWARD), (None, None, ("unavailable",) * 2))
        self.assertEqual(
            omitted.estimates(REVERSE),
            (
                dict(estimate=None, se=None),
                dict(retained=0, sizes=[], status="no_support"),
            ),
        )
        one = omitted.merge(ChangeMoments.observation((0, 1), (1, 0), 1))
        self.assertEqual(
            one.estimates(FORWARD),
            (
                dict(estimate=-1.0, se=None),
                dict(retained=1, sizes=[], status="one_observation"),
            ),
        )
        self.assertEqual(one.exact(REVERSE), (1, None, ("complement", "direct")))

    def test_pairing_changes_only_the_error(self):
        x = [0.25, 0.25, 0.75, 0.75]
        for y, variance in ((x, 0), (x[::-1], Fraction(1, 12))):
            total = accumulate(pairs(x, y))
            for order in (FORWARD, REVERSE):
                self.assertEqual(total.exact(order), (0, variance, ("direct", "direct")))

    def test_mixed_constant_change_and_reversal(self):
        rows = pairs([1 / 8, 1 / 4, 3 / 8], [5 / 8, 3 / 4, 7 / 8])
        total = accumulate(rows)
        self.assertEqual(total.exact(FORWARD), (0.5, 0, ("direct", "complement")))
        self.assertEqual(total.exact(REVERSE), (-0.5, 0, ("direct", "complement")))
        swapped = accumulate([(b, a) for a, b in rows])
        self.assertEqual(swapped.exact(FORWARD), (-0.5, 0, ("complement", "direct")))

    def test_exact_tie_and_large_shared_variation(self):
        x = [0.125, 0.875, 0.25, 0.75]
        y = x.copy()
        y[-1] = math.nextafter(y[-1], 1)
        total = accumulate(pairs(x, y))
        unit = Fraction(math.ulp(x[-1])) / 4
        self.assertEqual(total.exact(FORWARD), (unit, unit**2, ("direct", "complement")))
        self.assertEqual(
            total.estimates(REVERSE)[0], dict(estimate=-float(unit), se=float(unit))
        )

    def test_pooled_choices_survive_resume_and_omissions(self):
        defect = 2.0**-49
        rows = [
            ((0.125, 0.875 + defect), (0.875, 0.125)),
            ((0.75, 0.25), (0.25, 0.75)),
            ((0.75, 0.25), (0.25, 0.75)),
        ]
        first = accumulate(rows[:1])
        self.assertEqual(first.exact(FORWARD)[2], ("direct", "complement"))
        saved = json.loads(json.dumps(first.record()))
        self.assertEqual(len(saved), 9)
        total = accumulate(rows[1:]).merge(ChangeMoments.restore(saved))
        self.assertEqual(total, accumulate(rows[::-1]))
        changes = [Fraction(3, 4) + Fraction(defect), Fraction(-1, 2), Fraction(-1, 2)]
        mean = sum(changes) / 3
        leaves = [(sum(changes) - x) / 2 for x in changes]
        variance = Fraction(2, 3) * sum((x - mean) ** 2 for x in leaves)
        self.assertEqual(total.exact(FORWARD), (mean, variance, ("complement", "direct")))

    def test_nonseed_mass_below_rounding_and_partner(self):
        tail = 2.0**-600
        rows = [((0.25, 0.75, 0), (0.25, 0.75, j * tail)) for j in (1, 3)]
        total = accumulate(rows, initial=1)
        self.assertEqual(total, ChangeMoments.restore(total.record()))
        self.assertEqual(total.estimates(FORWARD)[0], dict(estimate=-2 * tail, se=tail))
        self.assertEqual(total.estimates(REVERSE)[0], dict(estimate=2 * tail, se=tail))

    def test_subnormal_point_and_error_are_independent(self):
        tiny = math.ulp(0.0)
        for first, second, point, error in (
            ([0, 0], [0, tiny], None, None),
            ([0, 0], [0, 2 * tiny], tiny, tiny),
            ([tiny, 0], [0, 2 * tiny], None, 2 * tiny),
            ([0, tiny], [0.25, 0.25], 0.25, None),
            ([0, 0], [0, 0], 0.0, 0.0),
        ):
            total = accumulate(pairs(first, second))
            status = "range" if None in (point, error) else "ok"
            self.assertEqual(
                total.estimates(FORWARD),
                (
                    dict(estimate=point, se=error),
                    dict(retained=2, sizes=[], status=status),
                ),
            )

    def test_invalid_basis_component_or_order(self):
        for a, b, index in (
            ((1, 0), (1,), 0),
            ((1, 0), (1, 0), True),
            ((1, 0), (1, 0), 2),
            ((1, 0), (math.nan, 0), 0),
            ((math.inf, 0), (1, 0), 0),
            ((1, 0), (1, -0.25), 0),
        ):
            with self.assertRaises(ValueError):
                ChangeMoments.observation(a, b, index)
        for order in ((1, 1), (0, False), (True, 0), (1.0, 0), (0, 2), (1,), None):
            with self.assertRaises(ValueError):
                ChangeMoments().estimates(order)

    def test_checkpoint_consistency_and_canonical_form(self):
        total = accumulate(pairs([0, 1], [1, 0]))
        good = [2, "1", "1", "1", "1", "2", "2", "2", "2"]
        self.assertEqual(total.record(), good)
        for record in (
            good[:-1],
            tuple(good),
            [0, *good[1:]],
            [True, *good[1:]],
            [-1, *good[1:]],
            [2, "1/3", *good[2:]],
            [2, "-1", *good[2:]],
            [2, "2/2", *good[2:]],
            [2, "1e0", *good[2:]],
            [*good[:-1], "1/0"],
            [*good[:-1], 2],
            [*good[:-1], "1/3"],
            [*good[:-1], "3"],
            [2, "0", "2", "2", "0", "1", "2", "2", "2"],
            [1, "1", "0", "1", "0", "1", "0", "0", "0"],
        ):
            with self.assertRaises(ValueError):
                ChangeMoments.restore(record)
