from decimal import Decimal, localcontext
from fractions import Fraction
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from rmtpy.ensembles import GUE
from rmtpy.families import pole_statistics, resonances
from tests.resonance_support import estimate, saved


def root(value):
    with localcontext() as context:
        context.prec = 80
        return float((Decimal(value.numerator) / value.denominator).sqrt())


def explicit_deletions(x, y, center):
    def ratio(rows):
        a, b, d = zip(*rows, strict=True)
        n = len(rows)
        u, v = sum(a) / n, sum(b) / n
        products = [(p - u) * (q - v) for p, q in zip(a, b, strict=True)]
        return sum(products) / (n - 1) / (sum(d) / n) ** 2

    rows = list(zip(*(map(Fraction, z) for z in (x, y, center)), strict=True))
    n = len(rows)
    deleted = [ratio(rows[:i] + rows[i + 1 :]) for i in range(n)]
    mean = sum(deleted) / n
    variance = (n - 1) * sum((r - mean) ** 2 for r in deleted) / n
    return float(ratio(rows)), root(variance)


def check_pairs(first, second, center):
    expected = [
        explicit_deletions(x, y, center) for x, y in zip(first.T, second.T, strict=True)
    ]
    actual = pole_statistics.correlation(first, second, center)
    assert_allclose(actual, np.array(expected).T, rtol=2e-12, atol=0)


class DelayPrecision(TestCase):
    def setUp(self):
        self.store = self.enterContext(TemporaryDirectory())

    def test_reopened_four_draw_gue(self):
        contacts = np.array(
            [
                [0.5, 0.125 + 0.25j],
                [0.375j, 0.625],
                [-0.5 + 0.25j, 0.25j],
                [0.125, -0.25 + 0.5j],
            ]
        )
        ensemble = GUE(num_majoranas=6, seed=231, dtype="float64")
        plan = api.plan(
            ensemble,
            "resonances",
            sequence=ensemble.sequence,
            measurements=dict(
                fields=("poles",),
                coordinate="raw",
                contacts=contacts,
                multipliers=[2.0**-300],
            ),
        )
        sample = api.sample(plan, indices=(1, 2, 3, 4), workers=1)
        run = api.load(api.save(sample, store=self.store).id, store=self.store)
        with patch.object(resonances, "solve", side_effect=AssertionError):
            for method, options, expected in (
                (
                    "visible_delay",
                    dict(energies=[0.0]),
                    dict(
                        delay=9.412024013601913e-182,
                        delay_spread=2.9857688707765946e-182,
                        delay_se=1.4928844353882973e-182,
                    ),
                ),
                (
                    "delay_correlation",
                    dict(center=0.0, separations=[0.0]),
                    dict(
                        correlation=0.10063436685345356,
                        correlation_se=0.09268686512853276,
                    ),
                ),
            ):
                result = estimate(run, method, **options)
                result = api.load(api.attach(run, result), store=self.store)
                self.assertEqual(result.retained, 4)
                for name, target in expected.items():
                    with self.subTest(name=name):
                        assert_allclose(result.values[name], [target], rtol=2e-11, atol=0)
                        assert_array_equal(result.point_status(name), ["ok"])

    def test_one_visible_pole_near_and_far(self):
        s = 2.0**-600
        contacts = np.array([[2.0**-300], [0.0]])
        for centers in ([0, s / 2, -s / 2, s], [1, 2, 3, 4]):
            with self.subTest(centers=centers):
                poles = [resonances.solve(np.diag([c, 5.0]), contacts) for c in centers]
                traces = np.stack([pole.trace([0.0]) for pole in poles])
                width = Fraction(s)
                exact = [width / (Fraction(c) ** 2 + width**2 / 4) for c in centers]
                assert_allclose(traces[:, 0], list(map(float, exact)), rtol=2e-12, atol=0)
                check_pairs(traces, traces, traces[:, 0])

    def test_signed_slots_and_changes_of_units(self):
        x, y = np.array([[4.0, 2.0, 1.0, 3.0], [1.0, 2.0, 5.0, 7.0]])
        for power in (-600, 0, 600):
            with self.subTest(power=power):
                a, b = np.ldexp([x, y], power)
                check_pairs(np.c_[a, a, b, a], np.c_[a, b, a, b], a)
        check_pairs(
            np.c_[x, x * 2.0**900, y * 2.0**-900],
            np.c_[y, y * 2.0**-900, x * 2.0**900],
            x,
        )

    def test_dominant_draw_deletion_and_sum_overflow(self):
        for scale, rest in ((2.0**600, 2.0**-600), (2.0**60, 1.0), (1.5e308, 4.0e307)):
            with self.subTest(scale=scale):
                x = np.array([rest, scale, 2 * rest, 3 * rest])
                y = x[[2, 1, 3, 0]]
                check_pairs(np.c_[x, x, x, np.ones(4)], np.c_[x, y, np.ones(4), y], x)

    def test_cancellation_in_point_or_deletion_spread(self):
        x = np.array([1.0, 1.0, 3.0, 3.0])
        y = np.array([1.0, 3.0, 1.0, np.nextafter(3.0, 4.0)])
        z = y[[0, 2, 1, 3]]
        check_pairs(np.c_[x, x, x, y], np.c_[y, z, x, x], np.ones(4))

    def test_sample_spread_and_mean_error(self):
        run = saved(self.store)
        x = np.array([1.0, 2.0, 4.0, 7.0])
        near = 1 + np.spacing(1.0) * x
        traces = np.c_[
            np.ldexp(x, -600),
            np.ldexp(x, 600),
            near,
            1.0e308 + 1.0e306 * x,
            x * 0 + 1.0e308,
            [np.finfo(float).max, np.finfo(float).smallest_subnormal, 1.0, 0.0],
        ]
        with (
            patch.object(resonances.Solution, "trace", side_effect=traces),
            np.errstate(all="raise"),
        ):
            view = estimate(run, "visible_delay", energies=np.arange(traces.shape[1]))
        for j, column in enumerate(traces.T):
            values = [Fraction(t) / 2 for t in column]
            mean = sum(values) / 4
            variance = sum((x - mean) ** 2 for x in values) / 3
            for field, target in dict(
                trace_mean=float(2 * mean),
                delay=float(mean),
                delay_spread=root(variance),
                delay_se=root(variance / 4),
            ).items():
                with self.subTest(j=j, field=field):
                    assert_allclose(view.values[field][j], target, atol=0, rtol=2.0e-12)

    def test_all_probe_membership_low_support_and_zero_center(self):
        run = saved(self.store)
        for middle, reason, error in (
            ([0.0, 0.0, 0.0, 0.0], "zero_center_delay", "zero_center_delay_in_deletion"),
            ([0.0, 0.0, 1.0, 0.0], "ok", "zero_center_delay_in_deletion"),
            ([1.0, 1.0, 1.0, 1.0], "ok", "ok"),
            ([1.0, 1.0, 2.0**60, 1.0], "ok", "ok"),
        ):
            with self.subTest(middle=middle):
                rows = np.c_[np.ones((4, 2)), middle]
                with patch.object(resonances.Solution, "trace", side_effect=rows):
                    view = estimate(run, "delay_correlation", separations=[0.1])
                assert_array_equal(view.point_status("correlation"), [reason])
                assert_array_equal(view.point_status("correlation_se"), [error])
                if error == "ok":
                    assert_array_equal(view.values["correlation_se"], [0.0])
        for n in (0, 1, 2):
            with self.subTest(n=n):
                rows = np.ones((4, 3))
                rows[n:, 1] = np.nan
                with patch.object(resonances.Solution, "trace", side_effect=rows):
                    view = estimate(run, "delay_correlation", separations=[0.1])
                self.assertEqual(view.details["positions"], list(range(n)))
                self.assertEqual((view.excluded, view.failed), (4 - n, 0))
                assert_array_equal(
                    view.point_status("correlation_se"), ["insufficient_draws"]
                )
                assert_array_equal(
                    view.point_status("correlation"),
                    ["ok" if n == 2 else "insufficient_draws"],
                )
                with patch.object(resonances.Solution, "trace", side_effect=rows):
                    delay = estimate(run, "visible_delay", energies=[0.1, 0.0, 0.1])
                assert_array_equal(
                    delay.point_status("delay"), "ok" if n else "no_visible_trace"
                )
                assert_array_equal(
                    delay.point_status("delay_se"),
                    "ok" if n == 2 else "insufficient_draws",
                )

    def test_only_error_exceeds_range(self):
        run = saved(self.store)
        x = np.array([2.0**600, 1.0, 2.0, 3.0])
        center = np.array([2.0**600, 2.0**-600, 2.0**-600, 2.0**-600])
        with patch.object(resonances.Solution, "trace", side_effect=np.c_[x, x, center]):
            view = estimate(run, "delay_correlation", separations=[0.1])
        assert_allclose(view.values["correlation"], [4.0], atol=0, rtol=1.0e-14)
        assert_array_equal(view.point_status("correlation_se"), ["unrepresentable"])
        tiny = np.finfo(float).smallest_subnormal
        rows = np.repeat(
            np.array([tiny, 2 * tiny, 4 * tiny, 6 * tiny])[:, None], 3, axis=1
        )
        with patch.object(resonances.Solution, "trace", side_effect=rows):
            view = estimate(run, "delay_correlation", separations=[0.0])
        assert_array_equal(
            view.point_status("center_delay"), ["unrepresentable", "ok", "ok", "ok"]
        )
        assert_array_equal(view.point_status("correlation"), ["ok"])
        assert_array_equal(view.point_status("correlation_se"), ["ok"])
