import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from rmtpy.simulations.scattering_correlations.scattering_correlations import (
    ScatteringCorrelationsPlot,
)
from rmtpy.simulations.scattering_correlations.scattering_fluctuations import (
    ScatteringFluctuationsPlot,
)
from rmtpy.simulations.transmission_coefficients.zero_separation_correlations import (
    ZeroSeparationCorrelationsPlot,
)
from tests.support import PlotTestCase
from tests.test_zero_separation_correlations import simulation as build_transmission

type CorrelationPlot = (
    ScatteringCorrelationsPlot
    | ScatteringFluctuationsPlot
    | ZeroSeparationCorrelationsPlot
)


class CorrelationAxisTests(PlotTestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        self.transmission = build_transmission(compute_theory=False, factors=(1.0,))
        self.transmission_data = self.transmission.results[1.0].correlation_data

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(
            patch.object(Figure, "savefig", autospec=True, side_effect=self.save)
        )

    def save(self, figure: Figure, path: str | Path, **_options: object) -> None:
        # Run the real finish_plot and renderer; replace only the image encoding.
        figure.canvas.draw()
        _ = Path(path).write_bytes(b"rendered correlation axes")

    def set_data(
        self,
        lower: float,
        upper: float,
        error: float,
        reference: float,
        *,
        theory_ready: bool = True,
    ) -> None:
        for data in (self.transmission_data,):
            values = np.linspace(lower, upper, data.connected_correlation.shape[-1])
            scale = data.num_open_channels
            data.connected_correlation[:] = (values + 1j * values) / scale
            data.real_standard_error.fill(error / scale)
            data.imag_standard_error.fill(error / scale)
            data.theory_correlation.fill((reference + 1j * reference) / scale)
            object.__setattr__(data, "theory_computed", theory_ready)

    def plots(self) -> tuple[CorrelationPlot, ...]:
        return tuple(
            ZeroSeparationCorrelationsPlot(
                data=self.transmission_data, context=self.transmission.manifest, part=part
            )
            for part in ("real", "imag")
        )

    def assert_ticks(self, plot: CorrelationPlot) -> None:
        ticks = plot.ax.get_yticks()
        self.assertGreaterEqual(len(ticks), 3)
        steps = np.diff(ticks)
        np.testing.assert_allclose(steps, steps[0])
        labels = [label.get_text() for label in plot.ax.get_yticklabels()]
        self.assertEqual(len(labels), len(set(labels)))
        np.testing.assert_allclose(
            [float(label.strip("$")) for label in labels],
            ticks,
            atol=steps[0] * 1e-9,
        )
        self.assertEqual(len(plot.ax.yaxis.get_minorticklocs()), 0)

    def assert_automatic_range(self, plot: CorrelationPlot) -> None:
        self.assert_ticks(plot)
        lower, upper = plot.ax.get_ylim()
        ticks = plot.ax.get_yticks()
        padding = 0.05 * (ticks[-1] - ticks[0])
        np.testing.assert_allclose(
            (lower, upper), (ticks[0] - padding, ticks[-1] + padding)
        )
        values = np.concatenate(
            [np.asarray(line.get_ydata(), dtype=float).ravel() for line in plot.ax.lines]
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
        with tempfile.TemporaryDirectory() as root:
            for index, (lower, upper, error, reference, ready) in enumerate(cases):
                self.set_data(lower, upper, error, reference, theory_ready=ready)
                for plot in self.plots():
                    with self.subTest(case=index, plot=plot.file_name):
                        plot.plot(Path(root) / str(index))
                        self.assert_automatic_range(plot)
                        if index in (2, 3):
                            np.testing.assert_allclose(
                                plot.ax.get_ylim(), [-0.011, 0.011]
                            )
                        if not ready:
                            self.assertLess(plot.ax.get_ylim()[1], 0.1)

    def test_zero_separation_peak_has_ticks_across_the_full_range(self):
        self.set_data(0.02, 1.85, 0.001, 1.0)
        plot = ZeroSeparationCorrelationsPlot(
            data=self.transmission_data, context=self.transmission.manifest
        )
        self.assertEqual(plot.axes.yticks, ())
        self.assertEqual(plot.axes.ytick_labels, ())
        with tempfile.TemporaryDirectory() as root:
            plot.plot(root)
        np.testing.assert_array_equal(plot.ax.get_yticks(), [0, 0.5, 1, 1.5, 2])
        np.testing.assert_allclose(plot.ax.get_ylim(), [-0.1, 2.1])
        self.assert_automatic_range(plot)

    def test_automatic_ranges_refresh_and_ignore_hidden_or_invalid_errors(self):
        with tempfile.TemporaryDirectory() as root:
            for plot in self.plots():
                with self.subTest(plot=plot.file_name):
                    self.set_data(0.01, 0.1, 10.0, 0.05)
                    plot.plot(Path(root) / "wide")
                    wide = plot.ax.get_ylim()
                    self.assert_automatic_range(plot)

                    plot.show_uncertainty = False
                    plot.plot(Path(root) / "hidden")
                    hidden = plot.ax.get_ylim()
                    self.assertLess(hidden[1] - hidden[0], (wide[1] - wide[0]) / 10)
                    self.assert_automatic_range(plot)

                    for invalid in (np.nan, np.inf, -1.0):
                        self.set_data(0.01, 0.1, invalid, 0.05)
                        plot.show_uncertainty = True
                        plot.plot(Path(root) / f"invalid_{invalid}")
                        np.testing.assert_array_equal(plot.ax.get_ylim(), hidden)
                        self.assert_automatic_range(plot)

                    self.set_data(-0.001, 0.002, -1.0, 0.0001)
                    plot.plot(Path(root) / "changed")
                    self.assertLess(plot.ax.get_ylim()[1], 0.02)
                    self.assert_automatic_range(plot)

    def test_explicit_limits_get_matching_ticks_without_padding(self):
        self.set_data(-0.001, 0.002, 0.0001, 0.0001)
        with tempfile.TemporaryDirectory() as root:
            for plot in self.plots():
                with self.subTest(plot=plot.file_name):
                    plot.ylim = (-0.003, 0.002)
                    for attempt in range(2):
                        plot.plot(Path(root) / str(attempt))
                        np.testing.assert_array_equal(plot.ax.get_ylim(), [-0.003, 0.002])
                        self.assert_ticks(plot)
