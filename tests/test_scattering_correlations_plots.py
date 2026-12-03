"""Channel-scaled values and uncertainty bars on Weisskopf-coordinate plots."""

import tempfile
import warnings
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt

from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.scattering_correlations.scattering_correlations import (
    ScatteringCorrelationsPlot,
)
from rmtpy.simulations.scattering_correlations.scattering_fluctuations import (
    ScatteringFluctuationsPlot,
)
from tests.scattering_support import build_scattering_simulation
from tests.support import PlotTestCase


class ScatteringPlotTests(PlotTestCase):
    def setUp(self):
        super().setUp()
        self.simulation = build_scattering_simulation()
        self.data = next(iter(self.simulation))
        data = self.data
        data.theory_correlation[0] = 0.04 / (1 + 1j * data.theory_epsilon_over_gamma_w)
        data.theory_correlation[1] = 0.025 / (1 + 1j * data.theory_epsilon_over_gamma_w)
        data.connected_correlation[:] = 0.03 / (1 + 1j * data.epsilon_over_gamma_w)
        data.real_standard_error.fill(0.001)
        data.imag_standard_error.fill(0.002)
        data.cross_section_correlation[:] = 0.002 / (1 + data.epsilon_over_gamma_w**2)
        data.cross_section_standard_error.fill(0.0001)
        data.theory_cross_section_correlation[:] = np.array([0.003, 0.001])[
            :, None, None
        ] / (1 + data.theory_epsilon_over_gamma_w**2)
        data.non_gaussian_residual.fill(0.001)
        data.non_gaussian_standard_error.fill(0.0001)
        object.__setattr__(data, "theory_computed", True)

    def render(self, cls=ScatteringCorrelationsPlot, **kwargs):
        plot = cls(data=self.data, context=self.simulation.manifest, **kwargs)
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        plt.close(plot.fig)
        return plot

    def assert_ordinary_axes(self, plot, upper):
        self.assertEqual(plot.ylim[0], -0.1)
        self.assertAlmostEqual(plot.ylim[1], upper)
        self.assertEqual(plot.axes.yticks[0], 0.0)
        self.assertTrue(all(0 <= tick <= plot.ylim[1] for tick in plot.axes.yticks))
        steps = np.diff(plot.axes.yticks)
        np.testing.assert_allclose(steps, steps[0])

    def test_channel_factors_negative_imaginary_sign_and_error_bars(self):
        data, scale = self.data, self.data.num_open_channels
        for part in ("real", "imag"):
            plot = self.render(part=part)
            measurement = plot.ax.containers[0]
            transform = (lambda z: z.real) if part == "real" else (lambda z: -z.imag)
            values = scale * transform(data.connected_correlation[0])
            errors = scale * (
                data.real_standard_error[0]
                if part == "real"
                else data.imag_standard_error[0]
            )
            np.testing.assert_allclose(measurement.lines[0].get_ydata(), values)
            np.testing.assert_array_equal(
                measurement.lines[0].get_xdata(), data.epsilon_over_gamma_w
            )
            segments = np.asarray(measurement.lines[2][0].get_segments())
            np.testing.assert_allclose(
                segments[:, :, 1], np.column_stack((values - errors, values + errors))
            )
            curves = {line.get_label(): line for line in plot.ax.lines}
            for theory, label in enumerate(("GOE", "GUE")):
                np.testing.assert_allclose(
                    curves[label].get_ydata(),
                    scale * transform(data.theory_correlation[theory, 0]),
                )
                self.assertGreater(
                    measurement.lines[0].get_zorder(), curves[label].get_zorder()
                )
            self.assertEqual(plot.legend.labels, (plot.monte_carlo_label(), "GOE", "GUE"))
            symbol = (
                r"\Lambda\,\operatorname{Re}"
                if part == "real"
                else r"-\Lambda\,\operatorname{Im}"
            )
            self.assertEqual(plot.axes.ylabel, rf"${symbol}\,C_{{00;00}}(\varepsilon)$")
            self.assertNotIn("Ericson", " ".join(plot.legend.labels))
            self.assertEqual(plot.xlim, (0.0, 5.5))
            self.assert_ordinary_axes(plot, 0.176 if part == "real" else 0.088)
            np.testing.assert_array_equal(plot.axes.xticks, [0, 1, 2, 3, 4, 5])
            self.assertFalse(plot._needs_ylim_padding)
            self.assertEqual(plot.axes.xticks_minor, ())
            self.assertEqual(plot.axes.yticks_minor, ())

    def test_zero_near_zero_and_complex_intercepts_are_never_divided_out(self):
        data = self.data
        for component, value in enumerate((0j, 1e-15 + 2e-15j, 0.02 + 0.01j)):
            data.connected_correlation[component] = value
            data.theory_correlation[:, component] = value
            for part in ("real", "imag"):
                plot = self.render(
                    component_index=component, part=part, show_uncertainty=False
                )
                expected = data.num_open_channels * (
                    value.real if part == "real" else -value.imag
                )
                np.testing.assert_allclose(
                    plot.ax.containers[0].lines[0].get_ydata(), expected, atol=0
                )
                for line in plot.ax.lines:
                    if line.get_label() in ("GOE", "GUE"):
                        np.testing.assert_allclose(line.get_ydata(), expected, atol=0)
                if component < 2:
                    self.assertEqual(plot.ylim, (-1.2, 1.2))
                else:
                    self.assert_ordinary_axes(plot, 0.088 if part == "real" else 0.1)

    def test_pending_theory_plots_only_measurements_and_ignores_unavailable_curves(self):
        object.__setattr__(self.data, "theory_computed", False)
        self.data.theory_correlation.fill(1e6)
        self.data.theory_cross_section_correlation.fill(1e6)
        for part in ("real", "imag"):
            plot = self.render(part=part)
            self.assertEqual(plot.legend.labels, (plot.monte_carlo_label(),))
            self.assert_ordinary_axes(plot, 0.1364 if part == "real" else 0.0748)
        cross = self.render(ScatteringFluctuationsPlot, observable="cross_section")
        self.assertEqual(cross.legend.labels, (cross.monte_carlo_label(),))
        self.assert_ordinary_axes(cross, 0.03696)
        residual = self.render(ScatteringFluctuationsPlot, observable="non_gaussian")
        self.assertEqual(
            residual.legend.labels, (residual.monte_carlo_label(), "Gaussian reference")
        )

    def test_cross_section_and_residual_values_errors_and_gaussian_reference(self):
        data, scale = self.data, self.data.num_open_channels**2
        for observable, field in (
            ("cross_section", "cross_section_correlation"),
            ("non_gaussian", "non_gaussian_residual"),
        ):
            plot = self.render(ScatteringFluctuationsPlot, observable=observable)
            values = scale * getattr(data, field)[0]
            errors = (
                scale
                * getattr(
                    data,
                    "cross_section_standard_error"
                    if observable == "cross_section"
                    else "non_gaussian_standard_error",
                )[0]
            )
            measurement = plot.ax.containers[0]
            np.testing.assert_allclose(measurement.lines[0].get_ydata(), values)
            segments = np.asarray(measurement.lines[2][0].get_segments())
            np.testing.assert_allclose(
                segments[:, :, 1], np.column_stack((values - errors, values + errors))
            )
            if observable == "non_gaussian":
                self.assertEqual(plot.ylim, (-1.2, 1.2))
            else:
                self.assert_ordinary_axes(plot, 0.0528)
            self.assertNotIn("Ericson", " ".join(plot.legend.labels))
            self.assertNotIn(";E", plot.axes.ylabel)
            self.assertNotIn("raw", plot.axes.ylabel)
            if observable == "cross_section":
                self.assertEqual(plot.axes.ylabel, r"$\Lambda^2\,C_\sigma(\varepsilon)$")
                for i, label in enumerate(
                    ("GOE Gaussian approx.", "GUE Gaussian approx.")
                ):
                    line = next(
                        line for line in plot.ax.lines if line.get_label() == label
                    )
                    np.testing.assert_allclose(
                        line.get_ydata(),
                        scale * data.theory_cross_section_correlation[i, 0],
                    )
            else:
                self.assertEqual(plot.axes.ylabel, r"$\Lambda^2\,\delta_4(\varepsilon)$")
                baseline = next(
                    line
                    for line in plot.ax.lines
                    if line.get_label() == "Gaussian reference"
                )
                np.testing.assert_array_equal(baseline.get_ydata(), 0)
                self.assertEqual(baseline.get_color(), "#0072B2")
                self.assertEqual(baseline.get_linestyle(), "--")

    def test_upper_expansion_uses_visible_errors_only(self):
        self.data.real_standard_error.fill(10.0)
        wide = self.render()
        self.assert_ordinary_axes(wide, 44.132)
        hidden = self.render(show_uncertainty=False)
        self.assert_ordinary_axes(hidden, 0.176)
        for invalid in (np.nan, np.inf, -10.0):
            self.data.real_standard_error.fill(invalid)
            plot = self.render()
            self.assert_ordinary_axes(plot, 0.176)

    def test_upper_limits_fit_each_theory_or_measurement_peak_without_rounding(self):
        data, scale = self.data, self.data.num_open_channels
        for source, upper in (("GOE", 0.77), ("GUE", 1.54), ("MC", 0.99)):
            data.theory_correlation.fill(0.01 / scale)
            data.connected_correlation.fill(0.01 / scale)
            if source == "MC":
                data.connected_correlation[0, -1] = 0.9 / scale
            else:
                row = 0 if source == "GOE" else 1
                data.theory_correlation[row, 0, -1] = (0.7 if row == 0 else 1.4) / scale
            plot = self.render(show_uncertainty=False)
            self.assert_ordinary_axes(plot, upper)

    def test_cross_section_upper_limit_uses_only_visible_valid_errors(self):
        data = self.data
        data.cross_section_standard_error.fill(0.5 / data.num_open_channels**2)
        plot = self.render(ScatteringFluctuationsPlot, observable="cross_section")
        self.assert_ordinary_axes(plot, 0.5852)
        hidden = self.render(
            ScatteringFluctuationsPlot, observable="cross_section", show_uncertainty=False
        )
        self.assert_ordinary_axes(hidden, 0.0528)
        for invalid in (np.nan, np.inf, -10.0):
            data.cross_section_standard_error.fill(invalid)
            plot = self.render(ScatteringFluctuationsPlot, observable="cross_section")
            self.assert_ordinary_axes(plot, 0.0528)

    def test_negative_tails_do_not_inflate_the_upper_limit(self):
        data, scale = self.data, self.data.num_open_channels
        data.theory_correlation[:, 0, -1] = -100.0 / scale
        data.connected_correlation[0, -1] = -200.0 / scale
        data.real_standard_error[0, -1] = 50.0 / scale
        self.assert_ordinary_axes(self.render(), 0.176)
        data.theory_cross_section_correlation[:, 0, -1] = -100.0 / scale**2
        data.cross_section_correlation[0, -1] = -200.0 / scale**2
        data.cross_section_standard_error[0, -1] = 50.0 / scale**2
        cross = self.render(ScatteringFluctuationsPlot, observable="cross_section")
        self.assert_ordinary_axes(cross, 0.0528)

    def test_peak_just_above_two_does_not_round_up_to_four(self):
        data, scale = self.data, self.data.num_open_channels
        data.connected_correlation[0] = np.array([1.862556447388586, 0.2, -50.0]) / scale
        data.real_standard_error[0] = np.array([0.1683573809130417, 0.01, 0.01]) / scale
        data.theory_correlation[:, 0] = np.array([1.77767, 0.99994])[:, None] / scale
        plot = self.render()
        self.assert_ordinary_axes(plot, 2.2340052111317905)
        np.testing.assert_allclose(plot.axes.yticks, [0, 0.5, 1.0, 1.5, 2.0])

    def test_no_positive_finite_value_uses_the_small_fallback(self):
        object.__setattr__(self.data, "theory_computed", False)
        for value in (-100.0, 0.0, np.nan, np.inf, -np.inf):
            self.data.connected_correlation.real.fill(value)
            self.data.cross_section_correlation.fill(value)
            self.assert_ordinary_axes(self.render(show_uncertainty=False), 0.1)
            cross = self.render(
                ScatteringFluctuationsPlot,
                observable="cross_section",
                show_uncertainty=False,
            )
            self.assert_ordinary_axes(cross, 0.1)

    def test_near_zero_uses_both_finite_displayed_curves_over_the_entire_grid(self):
        data, scale = self.data, self.data.num_open_channels
        for part in ("real", "imag"):
            phase = 1 if part == "real" else -1j
            for displayed in (0.0, np.nextafter(0.001, 0.0), 0.001):
                data.theory_correlation.fill(phase * displayed / scale)
                plot = self.render(part=part)
                self.assertEqual(plot.ylim, (-1.2, 1.2))
                self.assertEqual(plot.axes.yticks, (-1.0, -0.5, 0.0, 0.5, 1.0))
            for theory in (0, 1):
                for extreme in (np.nextafter(0.001, np.inf), -0.002, np.nan, np.inf):
                    data.theory_correlation.fill(0.0)
                    component = (
                        data.theory_correlation.real
                        if part == "real"
                        else data.theory_correlation.imag
                    )
                    component[theory, 0, -1] = (
                        (1 if part == "real" else -1) * extreme / scale
                    )
                    plot = self.render(part=part)
                    self.assert_ordinary_axes(plot, 0.1364 if part == "real" else 0.0748)
            # A nonzero other complex part does not affect this figure's classification.
            data.theory_correlation.fill(0.01j if part == "real" else 0.01)
            self.assertEqual(self.render(part=part).ylim, (-1.2, 1.2))
        data.theory_correlation.fill(0.0)
        object.__setattr__(data, "theory_computed", False)
        self.assert_ordinary_axes(self.render(), 0.1364)

    def test_cross_section_threshold_uses_lambda_squared_and_residuals_are_fixed(self):
        data, scale = self.data, self.data.num_open_channels**2
        for displayed in (0.001, 0.0011):
            data.theory_cross_section_correlation.fill(displayed / scale)
            plot = self.render(ScatteringFluctuationsPlot, observable="cross_section")
            if displayed == 0.001:
                self.assertEqual(plot.ylim, (-1.2, 1.2))
            else:
                self.assert_ordinary_axes(plot, 0.03696)
        data.theory_cross_section_correlation.fill(0.0)
        data.theory_cross_section_correlation[1, 0, -1] = 0.002 / scale
        plot = self.render(ScatteringFluctuationsPlot, observable="cross_section")
        self.assert_ordinary_axes(plot, 0.03696)
        data.cross_section_correlation.fill(-100.0)
        data.cross_section_standard_error.fill(200.0)
        data.theory_cross_section_correlation.fill(0.0)
        self.assertEqual(
            self.render(ScatteringFluctuationsPlot, observable="cross_section").ylim,
            (-1.2, 1.2),
        )
        data.non_gaussian_residual.fill(-100.0)
        data.non_gaussian_standard_error.fill(200.0)
        for completed in (False, True):
            object.__setattr__(data, "theory_computed", completed)
            residual = self.render(ScatteringFluctuationsPlot, observable="non_gaussian")
            self.assertEqual(residual.ylim, (-1.2, 1.2))
            self.assertEqual(residual.axes.yticks, (-1.0, -0.5, 0.0, 0.5, 1.0))

    def test_axis_expansion_and_clipping_are_silent(self):
        data = self.data
        data.connected_correlation.fill(-10 + 10j)
        data.real_standard_error.fill(20.0)
        data.imag_standard_error.fill(20.0)
        data.cross_section_correlation.fill(-10.0)
        data.non_gaussian_residual.fill(-10.0)
        output = StringIO()
        with (
            warnings.catch_warnings(record=True) as caught,
            redirect_stdout(output),
            redirect_stderr(output),
            patch("logging.Logger._log") as logged,
        ):
            warnings.simplefilter("always")
            plots = [self.render(part=part) for part in ("real", "imag")]
            plots.extend(
                self.render(ScatteringFluctuationsPlot, observable=observable)
                for observable in ("cross_section", "non_gaussian")
            )
        self.assertEqual(caught, [])
        self.assertEqual(output.getvalue(), "")
        logged.assert_not_called()
        for plot in plots:
            values = plot.ax.containers[0].lines[0].get_ydata()
            self.assertTrue(np.any(values < plot.ylim[0]))
            self.assertTrue(plot.ax.containers[0].lines[0].get_clip_on())

    def test_explicit_axis_overrides_take_precedence(self):
        for cls, options in (
            (ScatteringCorrelationsPlot, {}),
            (ScatteringFluctuationsPlot, {"observable": "non_gaussian"}),
        ):
            plot = self.render(cls, xlim=(0.0, 3.0), ylim=(-2.0, 3.0), **options)
            self.assertEqual(plot.xlim, (0.0, 3.0))
            self.assertEqual(plot.ylim, (-2.0, 3.0))

    def test_horizontal_labels_and_zero_energy_titles(self):
        for energy, label in ((0.0, "0"), (-0.0, "0"), (0.126, "0.13"), (1e-5, "0.00")):
            object.__setattr__(self.data, "center_energy", energy)
            plots = [self.render(part=part) for part in ("real", "imag")]
            plots.extend(
                self.render(ScatteringFluctuationsPlot, observable=observable)
                for observable in ("cross_section", "non_gaussian")
            )
            for plot in plots:
                self.assertEqual(plot.axes.xlabel, r"$\varepsilon/\Gamma_{\mathrm{W}}$")
                self.assertIn(f"$E = {label}$", plot.axes.title)

    def test_plotting_does_not_mutate_raw_saved_statistics(self):
        before = deepcopy(self.data)
        for part in ("real", "imag"):
            self.render(part=part)
        for observable in ("cross_section", "non_gaussian"):
            self.render(ScatteringFluctuationsPlot, observable=observable)
        for name in self.data._statistics:
            np.testing.assert_equal(getattr(self.data, name), getattr(before, name))

    def test_saved_figures_keep_calculated_limits_and_no_extra_padding(self):
        with tempfile.TemporaryDirectory() as root:
            for part in ("real", "imag"):
                plot = ScatteringCorrelationsPlot(
                    data=self.data, context=self.simulation.manifest, part=part, dpi=40
                )
                plot.plot(root)
                np.testing.assert_allclose(
                    plot.ax.get_ylim(), (-0.1, 0.176 if part == "real" else 0.088)
                )
                self.assertTrue((Path(root) / (plot.file_name + ".png")).is_file())
