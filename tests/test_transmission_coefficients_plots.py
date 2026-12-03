import tempfile
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.container import ErrorbarContainer

from rmtpy.simulations import TransmissionCoefficientsSimulation
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsPlot,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory import (
    RealCurves,
)
from tests.support import PlotTestCase, assert_errorbar, assert_line, build_compound


def build_transmission_plot(
    *, show_uncertainty: bool = True
) -> TransmissionCoefficientsPlot:
    simulation = TransmissionCoefficientsSimulation(
        correlation_indices=((0, 0, 0, 0),),
        coupling_multipliers=(1.0,),
        compound=build_compound(),
        channel_indices=(1,),
        realizs=5,
    )
    data = simulation.results[1.0].transmission_data[0]
    data.transmission_coefficients[:] = np.linspace(0.2, 0.8, data.energies.size)
    data.transmission_coefficients_standard_error[:] = np.linspace(
        0.01, 0.1, data.energies.size
    )
    object.__setattr__(data, "theory_computed", True)
    data.theory_transmission_coefficients[:] = np.linspace(0.25, 0.75, 401)
    return TransmissionCoefficientsPlot(
        data=data, context=simulation.manifest, show_uncertainty=show_uncertainty, dpi=40
    )


class TransmissionPlotTests(PlotTestCase):
    def test_fixed_default_range_preserves_estimates_and_explicit_limits(self):
        from matplotlib.figure import Figure

        for limits in (None, (0.0, 0.9), (-0.2, 1.7)):
            plot = build_transmission_plot()
            if limits is not None:
                plot.ylim = limits
            plot.data.transmission_coefficients[0] = -0.1
            plot.data.transmission_coefficients[-1] = 1.6
            # Exercise the actual limit-setting and atomic-output path without TeX.
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(
                    Figure,
                    "savefig",
                    new=lambda _fig, path, **_kw: Path(path).write_bytes(b"plot"),
                ),
            ):
                plot.plot(Path(root) / "first")
                first_limits = plot.ax.get_ylim()
                plot.plot(Path(root) / "second")
                np.testing.assert_array_equal(plot.ax.get_ylim(), first_limits)
            np.testing.assert_array_equal(
                np.asarray(
                    assert_line(
                        assert_errorbar(plot.ax.containers[0]).lines[0]
                    ).get_ydata()
                ),
                plot.data.transmission_coefficients,
            )
            np.testing.assert_array_equal(
                plot.ax.get_ylim(), (0.0, 1.25) if limits is None else limits
            )

    def test_markers_errorbars_dense_theory_and_rendered_legend(self) -> None:
        for show_uncertainty in (True, False):
            with (
                self.subTest(uncertainty=show_uncertainty),
                tempfile.TemporaryDirectory() as root,
            ):
                plot = build_transmission_plot(show_uncertainty=show_uncertainty)
                data = plot.data
                plot.plot(root)
                np.testing.assert_array_equal(plot.ax.get_ylim(), (0.0, 1.25))
                np.testing.assert_array_equal(plot.ax.get_yticks(), np.arange(7) / 5)
                self.assertEqual(
                    tuple(label.get_text() for label in plot.ax.get_yticklabels()),
                    ("$0.0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1.0$", "$1.2$"),
                )
                measurement = cast(ErrorbarContainer, plot.ax.containers[0])
                marker = assert_line(measurement.lines[0])
                assert marker is not None
                self.assertEqual(marker.get_marker(), "o")
                self.assertEqual(marker.get_linestyle(), "None")
                self.assertEqual(marker.get_color(), "black")
                self.assertEqual(marker.get_markersize(), 3)
                np.testing.assert_array_equal(
                    np.asarray(marker.get_xdata()), data.energies
                )
                np.testing.assert_array_equal(
                    np.asarray(marker.get_ydata()), data.transmission_coefficients
                )
                self.assertEqual(measurement.has_yerr, show_uncertainty)
                self.assertEqual(len(measurement.lines[1]), 2 if show_uncertainty else 0)
                if show_uncertainty:
                    errors = data.transmission_coefficients_standard_error
                    expected_segments = np.stack(
                        (
                            np.column_stack(
                                (
                                    data.energies,
                                    data.transmission_coefficients - errors,
                                )
                            ),
                            np.column_stack(
                                (
                                    data.energies,
                                    data.transmission_coefficients + errors,
                                )
                            ),
                        ),
                        axis=1,
                    )
                    np.testing.assert_allclose(
                        np.asarray(measurement.lines[2][0].get_segments()),
                        expected_segments,
                    )
                self.assertFalse(
                    any(isinstance(item, PolyCollection) for item in plot.ax.collections)
                )
                theory = plot.ax.lines[-1]
                np.testing.assert_array_equal(
                    np.asarray(theory.get_xdata()), data.theory_energies
                )
                np.testing.assert_array_equal(
                    np.asarray(theory.get_ydata()), data.theory_transmission_coefficients
                )
                self.assertEqual(theory.get_linestyle(), "-")
                self.assertEqual(theory.get_marker(), "None")
                self.assertEqual(theory.get_color(), plot.line_color)
                self.assertLess(theory.get_zorder(), marker.get_zorder())
                legend = plot.ax.get_legend()
                assert legend is not None
                expected_label = plot.monte_carlo_label()
                self.assertEqual(
                    tuple(item.get_text() for item in legend.get_texts()),
                    (expected_label, "Self-consistent approx."),
                )
                self.assertIn("$a = 1$", plot.axes.title)
                self.assertIn(plot.simulation_statement(), plot.axes.title)
                np.testing.assert_array_equal(
                    plot.ax.get_xlim(),
                    plot.compound.ensemble.spectral_density.plot_range,
                )
                self.assertTrue((Path(root) / f"{plot.file_name}.png").is_file())
                plt.close(plot.fig)

    def test_partial_missing_invalid_and_zero_errors_preserve_measurements(self) -> None:
        plot = build_transmission_plot()
        data = plot.data
        data.transmission_coefficients_standard_error[:5] = (
            0.1,
            np.nan,
            np.inf,
            -0.1,
            0.0,
        )
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        measurement = cast(ErrorbarContainer, plot.ax.containers[0])
        marker = assert_line(measurement.lines[0])
        assert marker is not None
        np.testing.assert_array_equal(
            np.asarray(marker.get_ydata()), data.transmission_coefficients
        )
        segments = measurement.lines[2][0].get_segments()
        self.assertEqual(tuple(len(segment) for segment in segments[:5]), (2, 0, 0, 0, 2))
        zero_error = cast(RealCurves, segments[4])
        np.testing.assert_array_equal(zero_error[0], zero_error[1])

    def test_unavailable_errors_keep_points_and_plain_label(self) -> None:
        plot = build_transmission_plot()
        plot.data.transmission_coefficients_standard_error.fill(np.nan)
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        measurement = cast(ErrorbarContainer, plot.ax.containers[0])
        self.assertFalse(measurement.has_yerr)
        self.assertEqual(
            plot.legend.labels,
            (plot.monte_carlo_label(), "Self-consistent approx."),
        )
        self.assertEqual(len(plot.ax.lines), 2)
        self.assertFalse(plot.ax.collections)


class WeisskopfPlotTests(PlotTestCase):
    def build_plot(self, *, show_uncertainty=True):
        from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
            WeisskopfEstimatePlot,
        )

        simulation = TransmissionCoefficientsSimulation(
            correlation_indices=((0, 0, 0, 0),),
            coupling_multipliers=(1.0,),
            compound=build_compound(max_degree=2),
            channel_indices=(1,),
            realizs=5,
        )
        result = simulation.results[1.0]
        variant = result
        data = variant.weisskopf_data
        data.weisskopf_estimate[:] = np.geomspace(1e-4, 10, data.energies.size)
        data.weisskopf_estimate_standard_error[:] = 0.1 * data.weisskopf_estimate
        object.__setattr__(data, "theory_computed", True)
        data.theory_weisskopf_estimate[:] = np.geomspace(1e-4, 10, 401)
        return WeisskopfEstimatePlot(
            data=data,
            context=simulation.manifest,
            show_uncertainty=show_uncertainty,
            dpi=40,
        ), variant

    def test_stacked_axes_markers_errors_theory_and_legend(self):
        for uncertainty in (True, False):
            with (
                self.subTest(uncertainty=uncertainty),
                tempfile.TemporaryDirectory() as root,
            ):
                plot, variant = self.build_plot(show_uncertainty=uncertainty)
                plot.plot(root)
                data = plot.data
                self.assertEqual(len(plot.fig.axes), 2)
                self.assertEqual(plot.linear_ax.get_yscale(), "linear")
                self.assertEqual(plot.ax.get_yscale(), "log")
                self.assertTrue(
                    plot.ax.get_shared_x_axes().joined(plot.ax, plot.linear_ax)
                )
                np.testing.assert_array_equal(
                    plot.ax.get_xlim(), (data.energies[0], data.energies[-1])
                )
                np.testing.assert_array_equal(
                    plot.linear_ax.get_xlim(), plot.ax.get_xlim()
                )
                self.assertGreater(
                    plot.linear_ax.get_position().y0, plot.ax.get_position().y1
                )
                np.testing.assert_allclose(
                    plot.fig.get_size_inches(),
                    np.asarray(plt.rcParams["figure.figsize"]) * (1, 1.5),
                )
                self.assertIn("Weisskopf Estimate:", plot.linear_ax.get_title())
                self.assertEqual(plot.ax.get_title(), "")
                self.assertEqual(
                    plot.linear_ax.get_ylabel(), r"$\Gamma_{\mathrm{W}} / \overline{s}$"
                )
                self.assertEqual(plot.ax.get_ylabel(), plot.axes.ylabel)
                self.assertEqual(plot.linear_ax.get_xlabel(), "")
                self.assertFalse(plot.linear_ax.get_xticklabels())
                self.assertEqual(plot.ax.get_xlabel(), "$E / E_0$")
                self.assertTrue(plot.ax.get_xticklabels())
                np.testing.assert_allclose(plot.ax.get_ylim(), [1e-5, 1e5])
                np.testing.assert_allclose(
                    plot.ax.get_yticks(), 10.0 ** np.arange(-4, 5, 2)
                )
                self.assertEqual(
                    tuple(t.get_text() for t in plot.ax.get_yticklabels()),
                    ("$10^{-4}$", "$10^{-2}$", "$10^{0}$", "$10^{+2}$", "$10^{+4}$"),
                )
                for axis in (plot.ax, plot.linear_ax):
                    measurement = cast(ErrorbarContainer, axis.containers[0])
                    marker = assert_line(measurement.lines[0])
                    self.assertEqual(marker.get_marker(), "o")
                    self.assertEqual(marker.get_markersize(), 3)
                    self.assertEqual(marker.get_color(), "black")
                    self.assertEqual(marker.get_linestyle(), "None")
                    self.assertEqual(measurement.has_yerr, uncertainty)
                    np.testing.assert_array_equal(
                        np.asarray(marker.get_xdata()), data.energies
                    )
                    np.testing.assert_array_equal(
                        np.asarray(marker.get_ydata()), data.weisskopf_estimate
                    )
                    if uncertainty:
                        endpoints = np.asarray(measurement.lines[2][0].get_segments())[
                            :, :, 1
                        ]
                        np.testing.assert_allclose(
                            endpoints,
                            np.column_stack(
                                (
                                    data.weisskopf_estimate
                                    - data.weisskopf_estimate_standard_error,
                                    data.weisskopf_estimate
                                    + data.weisskopf_estimate_standard_error,
                                )
                            ),
                        )
                    theory = axis.lines[-1]
                    self.assertLess(theory.get_zorder(), marker.get_zorder())
                    np.testing.assert_array_equal(
                        np.asarray(theory.get_xdata()), data.theory_energies
                    )
                    np.testing.assert_array_equal(
                        np.asarray(theory.get_ydata()), data.theory_weisskopf_estimate
                    )
                    self.assertFalse(
                        any(isinstance(item, PolyCollection) for item in axis.collections)
                    )
                self.assertLessEqual(
                    plot.linear_ax.get_ylim()[0], data.weisskopf_estimate.min()
                )
                self.assertEqual(plot.linear_ax.get_ylim()[0], 0.0)
                self.assertGreaterEqual(
                    plot.linear_ax.get_ylim()[1],
                    np.max(
                        data.weisskopf_estimate
                        + (data.weisskopf_estimate_standard_error if uncertainty else 0)
                    ),
                )
                self.assertIsNone(plot.ax.get_legend())
                legend = plot.linear_ax.get_legend()
                assert legend is not None
                self.assertEqual(
                    tuple(item.get_text() for item in legend.get_texts()),
                    (plot.monte_carlo_label(), "Self-consistent approx."),
                )
                self.assertTrue((Path(root) / f"{plot.file_name}.png").is_file())

    def test_nonpositive_values_missing_errors_and_crossing_zero(self):
        plot, _ = self.build_plot()
        data = plot.data
        data.weisskopf_estimate[:3] = (0, np.nan, -1)
        data.theory_weisskopf_estimate[:3] = (0, np.nan, -1)
        data.weisskopf_estimate_standard_error[3:8] = (
            2 * data.weisskopf_estimate[3],
            np.nan,
            np.inf,
            -0.1,
            0,
        )
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        measurement = cast(ErrorbarContainer, plot.ax.containers[0])
        np.testing.assert_array_equal(
            np.asarray(assert_line(measurement.lines[0]).get_xdata()), data.energies[3:]
        )
        segments = measurement.lines[2][0].get_segments()
        self.assertLess(segments[0][0, 1], 0)
        self.assertEqual(tuple(len(s) for s in segments[:5]), (2, 0, 0, 0, 2))
        self.assertTrue(np.all(np.isnan(np.asarray(plot.ax.lines[-1].get_ydata())[:3])))
        linear_measurement = cast(ErrorbarContainer, plot.linear_ax.containers[0])
        finite = np.isfinite(data.weisskopf_estimate)
        np.testing.assert_array_equal(
            np.asarray(linear_measurement.lines[0].get_xdata()), data.energies[finite]
        )
        np.testing.assert_array_equal(
            np.asarray(linear_measurement.lines[0].get_ydata()),
            data.weisskopf_estimate[finite],
        )
        np.testing.assert_array_equal(
            np.asarray(plot.linear_ax.lines[-1].get_ydata()),
            data.theory_weisskopf_estimate,
        )
        for all_zero in (False, True):
            plot, _ = self.build_plot()
            plot.data.weisskopf_estimate_standard_error.fill(np.nan)
            if all_zero:
                plot.data.weisskopf_estimate.fill(0)
                plot.data.theory_weisskopf_estimate.fill(0)
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            for axis in (plot.ax, plot.linear_ax):
                self.assertFalse(cast(ErrorbarContainer, axis.containers[0]).has_yerr)
            self.assertEqual(plot.legend.labels[0], plot.monte_carlo_label())
            if all_zero:
                self.assertEqual(
                    np.asarray(
                        cast(ErrorbarContainer, plot.ax.containers[0])
                        .lines[0]
                        .get_ydata()
                    ).size,
                    0,
                )
                np.testing.assert_array_equal(
                    np.asarray(
                        cast(ErrorbarContainer, plot.linear_ax.containers[0])
                        .lines[0]
                        .get_ydata()
                    ),
                    plot.data.weisskopf_estimate,
                )

    def test_pending_theory_with_zero_or_nonfinite_measurements(self):
        for value in (0.0, np.nan, np.inf):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as root:
                plot, _ = self.build_plot()
                object.__setattr__(plot.data, "theory_computed", False)
                plot.data.weisskopf_estimate.fill(value)
                plot.data.weisskopf_estimate_standard_error.fill(np.nan)
                plot.plot(root)
                for axis in (plot.ax, plot.linear_ax):
                    measurement = cast(ErrorbarContainer, axis.containers[0])
                    self.assertEqual(len(axis.lines), 1)
                    self.assertFalse(measurement.has_yerr)
                    self.assertTrue(np.all(np.isfinite(axis.get_ylim())))
                    expected_size = (
                        plot.data.energies.size
                        if axis is plot.linear_ax and value == 0
                        else 0
                    )
                    self.assertEqual(
                        np.asarray(assert_line(measurement.lines[0]).get_ydata()).size,
                        expected_size,
                    )
                self.assertIsNone(plot.ax.get_legend())
                legend = plot.linear_ax.get_legend()
                assert legend is not None
                self.assertEqual(
                    tuple(item.get_text() for item in legend.get_texts()),
                    (plot.monte_carlo_label(),),
                )
                if value == 0:
                    lower, upper = plot.linear_ax.get_ylim()
                    self.assertLessEqual(lower, 0)
                    self.assertGreater(upper, 0)

    def test_linear_autoscaling_includes_theory_and_error_endpoints(self):
        plot, _ = self.build_plot()
        plot.data.weisskopf_estimate.fill(1)
        plot.data.weisskopf_estimate_standard_error.fill(2)
        plot.data.theory_weisskopf_estimate.fill(50)
        with tempfile.TemporaryDirectory() as root:
            plot.plot(root)
        lower, upper = plot.linear_ax.get_ylim()
        self.assertEqual(lower, 0.0)
        self.assertGreaterEqual(upper, 50)
        measurement = assert_errorbar(plot.linear_ax.containers[0])
        endpoints = np.asarray(measurement.lines[2][0].get_segments())[:, :, 1]
        np.testing.assert_array_equal(endpoints[:, 0], -np.ones(plot.data.energies.size))
        np.testing.assert_allclose(plot.ax.get_ylim(), [1e-5, 1e5])

    def test_negative_central_values_keep_the_linear_panel_signed(self):
        for negative_curve in ("measurement", "theory"):
            with (
                self.subTest(negative_curve=negative_curve),
                tempfile.TemporaryDirectory() as root,
            ):
                plot, _ = self.build_plot()
                plot.data.weisskopf_estimate.fill(10)
                plot.data.theory_weisskopf_estimate.fill(50)
                if negative_curve == "measurement":
                    plot.data.weisskopf_estimate[0] = -5
                else:
                    plot.data.theory_weisskopf_estimate[0] = -5
                values = plot.data.weisskopf_estimate.copy()
                reference = plot.data.theory_weisskopf_estimate.copy()
                plot.plot(root)
                self.assertLessEqual(plot.linear_ax.get_ylim()[0], -5)
                np.testing.assert_array_equal(plot.data.weisskopf_estimate, values)
                np.testing.assert_array_equal(
                    plot.data.theory_weisskopf_estimate, reference
                )
                np.testing.assert_allclose(plot.ax.get_ylim(), [1e-5, 1e5])
