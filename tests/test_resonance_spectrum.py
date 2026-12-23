import tempfile
import unittest

import numpy as np
from matplotlib.figure import Figure
from scipy.special import jn_zeros

from rmtpy import api
from tests.resonance_support import compare_payload, estimate, saved
from tests.support import PlotTestCase, no_sampling


class SpectrumIntegrationTests(unittest.TestCase):
    def test_restored_configuration_times_and_individual_form_factor_archive(self):
        with tempfile.TemporaryDirectory() as root:
            run = saved(root)
            d = run.plan.dimension
            for name, times, window in (
                (
                    "raw",
                    jn_zeros(1, 1)[0]
                    / run.plan.generation.radius
                    * d ** np.linspace(-0.5, 1.5, 13),
                    None,
                ),
                (
                    "ensemble",
                    2 * np.pi * d ** np.linspace(-1.5, 0.5, 13),
                    dict(kind="gaussian", center=0, width=0.2 * d),
                ),
            ):
                data = estimate(
                    run, "open_powers", times=times, coordinate=name, window=window
                )
                key = api.attach(run, data)
                with no_sampling():
                    other = api.load(key, store=root)
                self.assertEqual(other.details["window"], window)
                np.testing.assert_equal(other.times, times)
                compare_payload(self, data, other)


class SpectrumPlotTests(PlotTestCase):
    def test_restored_form_factor_plot_classes(self):
        with tempfile.TemporaryDirectory() as root:
            run = saved(root)
            for coordinate in ("raw", "ensemble"):
                times = [0.0, 0.25, 1.0]
                curve = estimate(
                    run, "open_powers", times=times, coordinate=coordinate, window=None
                )
                ax = Figure().subplots()
                lines = api.plot(curve, predictions=[], axes=ax)
                self.assertIn("Resonance form factors", ax.get_title())
                self.assertEqual(len(lines), 6)
                for i, name in enumerate(("ordinary", "connected", "plugin")):
                    for j in range(2):
                        np.testing.assert_equal(lines[2 * i + j].get_xdata(), times)
                        np.testing.assert_equal(
                            lines[2 * i + j].get_ydata(), curve.values[name][0, j]
                        )
