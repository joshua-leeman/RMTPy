from dataclasses import replace
from tempfile import TemporaryDirectory

import numpy as np

from tests.support import PlotTestCase
from tests.transmission_support import draw, estimate, predict, saved


class CorrelationAxisTests(PlotTestCase):
    def setUp(self):
        super().setUp()
        run = saved(self.enterContext(TemporaryDirectory()))
        self.estimate = estimate(run)
        self.prediction = predict(run, zero_gap=True, inner_order=8)

    def render(self, lower, upper, error, reference, ready=True, **options):
        def curve(record, values):
            return replace(record, values=record.values | values, calculation_digest=None)

        y = np.linspace(lower, upper, 3) * (1 + 1j)
        data = curve(
            self.estimate,
            dict(
                cov=np.broadcast_to(y[:, None], self.estimate.values["cov"].shape).copy(),
                cov_se=np.full_like(self.estimate.values["cov_se"], error),
            ),
        )
        model = curve(
            self.prediction,
            dict(cov=np.full_like(self.prediction.values["cov"], reference * (1 + 1j))),
        )
        return draw(data, "cov", [model] if ready else [], **options)

    def assert_ticks(self, plot) -> None:
        ticks = plot.get_yticks()
        self.assertGreaterEqual(len(ticks), 3)
        steps = np.diff(ticks)
        np.testing.assert_allclose(steps, steps[0])
        labels = [label.get_text() for label in plot.get_yticklabels()]
        self.assertEqual(len(labels), len(set(labels)))
        np.testing.assert_allclose(
            [float(label.strip("$")) for label in labels],
            ticks,
            atol=steps[0] * 1e-9,
        )
        self.assertEqual(len(plot.yaxis.get_minorticklocs()), 0)

    def assert_automatic_range(self, plot) -> None:
        self.assert_ticks(plot)
        lower, upper = plot.get_ylim()
        ticks = plot.get_yticks()
        padding = 0.05 * (ticks[-1] - ticks[0])
        np.testing.assert_allclose(
            (lower, upper), (ticks[0] - padding, ticks[-1] + padding)
        )
        values = np.concatenate(
            [np.asarray(line.get_ydata(), dtype=float).ravel() for line in plot.lines]
        )
        finite = values[np.isfinite(values)]
        self.assertLessEqual(lower, np.min(finite))
        self.assertGreaterEqual(upper, np.max(finite))

    def test_finished_axes_cover_positive_signed_near_zero_and_pending_theory(self):
        cases = (
            (0.02, 1.85, 0.01, 1.0, True),
            (-0.002, 0.003, 0.001, 0.0001, True),
            (-1e-10, 1e-10, 1e-11, 0.0, True),
            (0.0, 0.0, 0.0, 0.0, True),
            (-0.001, 0.003, 0.0001, 100.0, False),
        )
        for i, case in enumerate(cases):
            for part in ("real", "imag"):
                axis = self.render(*case, component=part)
                self.assert_automatic_range(axis)
                if i in (2, 3):
                    np.testing.assert_allclose(axis.get_ylim(), [-0.011, 0.011])
                if not case[-1]:
                    self.assertLess(axis.get_ylim()[1], 0.1)

    def test_zero_separation_peak_has_ticks_across_the_full_range(self):
        axis = self.render(0.02, 1.85, 0.001, 1.0)
        np.testing.assert_array_equal(axis.get_yticks(), [0, 0.5, 1, 1.5, 2])
        np.testing.assert_allclose(axis.get_ylim(), [-0.1, 2.1])
        self.assert_automatic_range(axis)

    def test_automatic_ranges_refresh_and_ignore_hidden_or_invalid_errors(self):
        for part in ("real", "imag"):
            wide = self.render(0.01, 0.1, 10.0, 0.05, component=part)
            hidden = self.render(
                0.01, 0.1, 10.0, 0.05, component=part, show_uncertainty=False
            )
            self.assertLess(np.ptp(hidden.get_ylim()), np.ptp(wide.get_ylim()) / 10)
            self.assert_automatic_range(wide)
            self.assert_automatic_range(hidden)
            for error in (np.nan, np.inf, -1.0):
                axis = self.render(0.01, 0.1, error, 0.05, component=part)
                np.testing.assert_array_equal(axis.get_ylim(), hidden.get_ylim())
            self.assertLess(
                self.render(-0.001, 0.002, -1.0, 0.0001, component=part).get_ylim()[1],
                0.02,
            )

    def test_explicit_limits_get_matching_ticks_without_padding(self):
        for part in ("real", "imag"):
            for _ in range(2):
                axis = self.render(
                    -0.001, 0.002, 0.0001, 0.0001, component=part, ylim=(-0.003, 0.002)
                )
                np.testing.assert_array_equal(axis.get_ylim(), [-0.003, 0.002])
                self.assert_ticks(axis)
