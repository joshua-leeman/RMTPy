from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from tests.support import PlotTestCase
from tests.transmission_support import draw, estimate, predict, retained, saved, series


class TransmissionPlotTests(PlotTestCase):
    def test_fixed_default_range_preserves_estimates_and_explicit_limits(self):
        data = series(T=[-0.25, 1.0, 2.0], T_se=0.0)
        ax = draw(data)
        self.assertLessEqual(ax.get_ylim()[0], -0.25)
        self.assertGreaterEqual(ax.get_ylim()[1], 2)
        assert_array_equal(ax.lines[0].get_ydata(), [-0.25, 1, 2])
        assert_array_equal(draw(data, ylim=(-0.8, 2.1)).get_ylim(), (-0.8, 2.1))

    def test_markers_errorbars_dense_theory_and_rendered_legend(self):
        with TemporaryDirectory() as root:
            run = saved(root, energies=np.linspace(-0.75, 0.9, 27))
            data = retained(run, estimate(run))
            grid = np.linspace(-0.75, 0.9, 81)
            model = retained(run, predict(run, energies=grid))
            with self.assertRaises(ValueError):
                predict(run, energies=[0.0, 2**53 + 1])
            with patch("rmtpy.sampling.draw", side_effect=AssertionError):
                axis = draw(data, predictions=[model])
                axis.figure.savefig(Path(root) / "T.png")
            labels = [x.get_text() for x in axis.legend_.get_texts()]
            self.assertTrue(any("Finite-opening Gaussian" in label for label in labels))
            self.assertTrue(any("Corrected" in label for label in labels))
            self.assertTrue(any("Plug-in" in label for label in labels))
            assert_array_equal(axis.lines[-1].get_ydata(), model.values["T"][:, 0])
            assert_array_equal(axis.lines[-1].get_xdata(), grid)
            self.assertLess(axis.get_xlim()[0], data.times.min())
            self.assertGreater(axis.get_xlim()[1], data.times.max())
            for i, artist in enumerate(axis.containers):
                self.assertTrue(artist.has_yerr)
                assert_array_equal(
                    artist.lines[0].get_ydata(), data.values["T"][i, 0, :, 0]
                )
                assert_array_equal(artist.lines[0].get_xdata(), data.times)

    def test_partial_missing_invalid_and_zero_errors_preserve_measurements(self):
        for invalid in (np.nan, np.inf, -1):
            axis = draw(series(T=0.2, T_se=[0, 0.1, invalid]))
            artist = axis.containers[0]
            segments = artist.lines[2][0].get_segments()
            assert_array_equal(artist.lines[0].get_ydata(), [0.2] * 3)
            assert_allclose(segments[0][:, 1], [0.2, 0.2])
            assert_allclose(segments[1][:, 1], [0.1, 0.3])
            self.assertFalse(len(segments[2]))

    def test_unavailable_errors_keep_points_and_plain_label(self):
        axis = draw(series(T=0.7, T_se=np.nan))
        for artist in axis.containers:
            self.assertFalse(artist.has_yerr)
            self.assertNotIn("SE", artist.get_label())
            assert_array_equal(artist.lines[0].get_ydata(), [0.7] * 3)


class WeisskopfPlotTests(PlotTestCase):
    def panels(self, data, predictions=(), **settings):
        figure, axes = plt.subplots(2, sharex=True, figsize=(7, 7))
        api.plot(data, axes=axes, predictions=predictions, quantity="escape", **settings)
        figure.canvas.draw()
        return axes

    def test_stacked_axes_markers_errors_theory_and_legend(self):
        with TemporaryDirectory() as root:
            run = saved(root, count=18)
            data = retained(run, estimate(run))
            model = retained(run, predict(run))
            for uncertainty in (True, False):
                with self.subTest(uncertainty=uncertainty):
                    linear, log = self.panels(data, [model], show_uncertainty=uncertainty)
                    self.assertTrue(linear.get_shared_x_axes().joined(linear, log))
                    self.assertEqual(log.get_yscale(), "log")
                    assert_allclose(log.get_ylim(), [1e-5, 1e5])
                    assert_allclose(log.get_yticks(), 10.0 ** np.arange(-4, 5, 2))
                    self.assertEqual(
                        tuple(t.get_text() for t in log.get_yticklabels()),
                        ("$10^{-4}$", "$10^{-2}$", "$10^{0}$", "$10^{+2}$", "$10^{+4}$"),
                    )
                    for axis in (linear, log):
                        self.assertIn("spacings", axis.get_ylabel())
                        self.assertEqual(len(axis.legend_.get_texts()), 3)
                        self.assertTrue(
                            axis.legend_.get_texts()[0].get_text().startswith("Corrected")
                        )
                        self.assertTrue(
                            axis.legend_.get_texts()[1].get_text().startswith("Plug-in")
                        )
                        assert_array_equal(
                            axis.lines[-1].get_ydata(), model.values["escape"]
                        )
                        for k, artist in enumerate(axis.containers):
                            line = artist.lines[0]
                            self.assertEqual(artist.has_yerr, uncertainty)
                            if k == 0:
                                self.assertEqual(line.get_color(), "black")
                                self.assertEqual(line.get_marker(), "o")
                                self.assertEqual(line.get_markersize(), 3)
                            y = data.values["escape"][k, 0]
                            assert_array_equal(line.get_ydata(), y)
                            assert_array_equal(line.get_xdata(), data.times)
                            if uncertainty:
                                se = data.values["escape_se"][k, 0]
                                assert_allclose(
                                    np.asarray(artist.lines[2][0].get_segments())[
                                        :, :, 1
                                    ],
                                    np.column_stack((y - se, y + se)),
                                )

    def test_nonpositive_values_missing_errors_and_crossing_zero(self):
        linear, log = self.panels(
            series(escape=[-0.5, 0, 0.2], escape_se=[np.nan, 0.1, 0.4])
        )
        assert_array_equal(linear.lines[0].get_ydata(), [-0.5, 0, 0.2])
        assert_array_equal(log.lines[0].get_ydata(), [0.2])
        self.assertIn("2 omitted", log.containers[0].get_label())
        assert_allclose(
            log.containers[0].lines[2][0].get_segments()[0][:, 1], [-0.2, 0.6]
        )

    def test_pending_theory_with_zero_or_nonfinite_measurements(self):
        for value in (np.nan, 0.0):
            linear, log = self.panels(series(escape=value, escape_se=np.nan))
            self.assertEqual(len(linear.lines), 2)
            self.assertEqual(log.lines[0].get_ydata().size, 0)
            self.assertFalse(linear.containers[0].has_yerr)

    def test_linear_autoscaling_includes_theory_and_error_endpoints(self):
        linear, _ = self.panels(series(escape=0.4, escape_se=1.2))
        self.assertGreater(linear.get_ylim()[1], 1.6)
        self.assertLess(linear.get_ylim()[0], -0.8)

    def test_negative_central_values_keep_the_linear_panel_signed(self):
        linear, log = self.panels(series(escape=-2.0, escape_se=0.1))
        self.assertLess(linear.get_ylim()[0], -2)
        self.assertFalse(len(log.lines[0].get_ydata()))
