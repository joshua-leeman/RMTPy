"""Logarithmic display and strict validation of the current output format."""

import tempfile
import warnings
from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.scale import LogTransform

from rmtpy.simulations import (
    Simulation,
    SpectralStatisticsSimulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.time_delay_statistics.spectral_form_factors_overlay import (
    SpectralFormFactorsOverlay,
)
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from tests.support import (
    PlotTestCase,
    archive_fields,
    build_compound,
    no_sampling,
)

THEORY = "rmtpy.simulations.time_delay_statistics.time_delay_statistics_simulation.predict_transmission"


class DelayLogAxesTests(PlotTestCase):
    def test_every_variant_has_stacked_density_axes_with_optional_sff(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(max_degree=1),
            energies=[0],
            realizs=2,
            coupling_multipliers=(1,),
        )
        simulation.execute()
        spectral = SpectralStatisticsSimulation(
            ensemble=deepcopy(simulation.compound.ensemble), realizs=2
        )
        spectral.execute()
        overlay = SpectralFormFactorsOverlay(simulation=spectral)
        default_size = np.asarray(plt.rcParams["figure.figsize"], dtype=float)
        for data in simulation:
            for selected in (None, overlay):
                with self.subTest(
                    quantity=data.quantity,
                    unfolding=data.unfolding,
                    overlay=selected is not None,
                ):
                    cls = (
                        TimeDelayHistogramPlot
                        if data.unfolding == "raw"
                        else UnfoldedTimeDelayHistogramPlot
                    )
                    plot = cls(
                        data=data,
                        context=simulation.manifest,
                        spectral_form_factors=selected,
                    )
                    with patch.object(Plot, "finish_plot"):
                        plot.plot("unused")
                    fill = "#9B8AC4" if data.quantity == "collision" else "#E8B03F"
                    mean_color = "#007A5E" if data.quantity == "collision" else "#CC79A7"
                    self.assertEqual(plot.histogram_color, fill)
                    self.assertEqual(plot.mean_delay_color, mean_color)
                    for axis in (plot.ax, plot.log_ax):
                        self.assertTrue(
                            all(
                                np.allclose(
                                    bar.get_facecolor(),
                                    to_rgba(fill, plot.histogram_alpha),
                                )
                                for bar in axis.patches
                            )
                        )
                    np.testing.assert_allclose(
                        to_rgba(cast(Patch, plot.legend.handles[0]).get_facecolor()),
                        to_rgba(fill, plot.histogram_alpha),
                    )
                    self.assertEqual(plot.ax.get_xscale(), "log")
                    self.assertEqual(plot.ax.get_yscale(), "linear")
                    self.assertEqual(plot.log_ax.get_yscale(), "log")
                    np.testing.assert_allclose(
                        plot.fig.get_size_inches(), default_size * [1, 1.5]
                    )
                    self.assertAlmostEqual(
                        plot.ax.get_position().height, plot.log_ax.get_position().height
                    )
                    subplot = plot.ax.get_subplotspec()
                    assert subplot is not None
                    spacing = cast(GridSpec, subplot.get_gridspec()).hspace
                    assert spacing is not None
                    self.assertAlmostEqual(spacing, 0.12)
                    self.assertTrue(
                        plot.ax.get_shared_x_axes().joined(plot.ax, plot.log_ax)
                    )
                    self.assertEqual(plot.ax.get_ylim()[0], 0)
                    self.assertEqual(
                        plot.log_ax.get_xlabel(),
                        r"$t / t_0$" if data.unfolding == "raw" else r"$\tau / \tau_0$",
                    )
                    self.assertEqual(plot.log_ax.get_title(), "")
                    self.assertFalse(plot.ax.get_xticklabels())
                    self.assertEqual(len(plot.ax.xaxis.get_minorticklocs()), 0)
                    self.assertEqual(len(plot.log_ax.xaxis.get_minorticklocs()), 0)
                    self.assertEqual(len(plot.log_ax.yaxis.get_minorticklocs()), 0)
                    upper_bars = [
                        cast(Rectangle, bar)
                        for bar in plot.ax.patches
                        if cast(Rectangle, bar).get_height() > 0
                    ]
                    lower_bars = [cast(Rectangle, bar) for bar in plot.log_ax.patches]
                    np.testing.assert_allclose(
                        [
                            (bar.get_x(), bar.get_width(), bar.get_height())
                            for bar in upper_bars
                        ],
                        [
                            (bar.get_x(), bar.get_width(), bar.get_height())
                            for bar in lower_bars
                        ],
                    )
                    self.assertEqual(
                        cast(LogTransform, plot.log_ax.yaxis.get_transform()).base, 10
                    )
                    lower, upper = plot.log_ax.get_ylim()
                    self.assertTrue(0 < lower < upper < np.inf)
                    np.testing.assert_allclose(plot.xlim, data.bins[[0, -1]])
                    labels = [
                        10.0 ** int(label.removeprefix("$10^{").removesuffix("}$"))
                        for label in plot._log_axes.ytick_labels
                    ]
                    np.testing.assert_allclose(
                        labels, np.array(plot._log_axes.yticks) * plot.time_scale
                    )
                    if selected is not None:
                        self.assertEqual(plot.form_factors_ax.get_yscale(), "log")
                        self.assertGreater(plot.form_factors_ax.get_ylim()[0], 0)
                        np.testing.assert_allclose(
                            plot.form_factors_ax.get_ylim(),
                            plot.log_form_factors_ax.get_ylim(),
                        )
                        self.assertEqual(
                            len(plot.log_form_factors_ax.yaxis.get_minorticklocs()), 0
                        )
                        self.assertEqual(
                            len(plot.log_form_factors_ax.xaxis.get_minorticklocs()), 0
                        )
                        upper_markers, lower_markers = (
                            plot.form_factors_ax,
                            plot.log_form_factors_ax,
                        )
                    else:
                        upper_markers, lower_markers = plot.ax, plot.log_ax
                    self.assertEqual(upper_markers.lines[-2].get_linestyle(), "--")
                    self.assertEqual(upper_markers.lines[-2].get_color(), "Black")
                    self.assertEqual(upper_markers.lines[-1].get_linestyle(), "-")
                    self.assertEqual(upper_markers.lines[-1].get_color(), mean_color)
                    for line in upper_markers.lines[-2:]:
                        index = plot.legend.labels.index(cast(str, line.get_label()))
                        handle = cast(Line2D, plot.legend.handles[index])
                        self.assertEqual(handle.get_color(), line.get_color())
                        self.assertEqual(handle.get_linestyle(), line.get_linestyle())
                    for upper_line, lower_line in zip(
                        upper_markers.lines, lower_markers.lines, strict=True
                    ):
                        np.testing.assert_array_equal(
                            upper_line.get_xdata(), lower_line.get_xdata()
                        )
                        np.testing.assert_array_equal(
                            np.asarray(upper_line.get_ydata()),
                            np.asarray(lower_line.get_ydata()),
                        )
                        self.assertEqual(upper_line.get_label(), lower_line.get_label())
                        self.assertEqual(upper_line.get_color(), lower_line.get_color())
                        self.assertEqual(
                            upper_line.get_linestyle(), lower_line.get_linestyle()
                        )
                    plt.close(plot.fig)

    def test_zero_bins_and_reference_values_are_masked_without_changing_statistics(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1, coupling_multipliers=(1,)
        )
        simulation.execute()
        original = simulation.results[1].raw_buffers.time_delays[0]
        counts = np.zeros_like(original.counts)
        counts[10] = 1
        data = attrs.evolve(
            original,
            counts=counts,
            sample_count=1,
            underflow=0,
            overflow=0,
            rejected_count=0,
            time_delay_sum=float(original.bins[10]),
            time_delay_m2=0.0,
        )
        data.compute_statistics()
        before = data.histogram.copy()
        plot = TimeDelayHistogramPlot(data=data, context=simulation.manifest)
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        self.assertEqual(len(plot.ax.patches), data.num_bins)
        self.assertEqual(len(plot.log_ax.patches), 1)
        np.testing.assert_array_equal(data.histogram, before)
        upper_curve = next(
            line
            for line in plot.ax.lines
            if cast(str, line.get_label()).startswith(r"Eq.\ (16)")
        )
        lower_curve = next(
            line
            for line in plot.log_ax.lines
            if cast(str, line.get_label()).startswith(r"Eq.\ (16)")
        )
        times = np.asarray(lower_curve.get_xdata(), dtype=float)
        lower, upper = plot._reference_support()
        np.testing.assert_array_equal(
            np.ma.getmaskarray(cast(np.ndarray, lower_curve.get_ydata())),
            (times < lower) | (times > upper),
        )
        np.testing.assert_array_equal(upper_curve.get_xdata(), lower_curve.get_xdata())
        np.testing.assert_array_equal(
            np.asarray(upper_curve.get_ydata()), np.asarray(lower_curve.get_ydata())
        )
        self.assertEqual(data.sample_count, 1)
        plt.close(plot.fig)

    def test_empty_histogram_uses_positive_dimensionless_fallback_without_warnings(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1, coupling_multipliers=(1,)
        )
        for data in simulation:
            cls = (
                TimeDelayHistogramPlot
                if data.unfolding == "raw"
                else UnfoldedTimeDelayHistogramPlot
            )
            plot = cls(data=data, context=simulation.manifest)
            with (
                warnings.catch_warnings(record=True) as caught,
                patch.object(Plot, "finish_plot"),
            ):
                warnings.simplefilter("always")
                plot.plot("unused")
            np.testing.assert_allclose(
                np.array(plot.ax.get_ylim()) * plot.time_scale, (0, 1)
            )
            self.assertTrue(
                all(cast(Rectangle, bar).get_height() == 0 for bar in plot.ax.patches)
            )
            self.assertFalse(plot.log_ax.patches)
            self.assertGreater(plot.log_ax.get_ylim()[0], 0)
            self.assertFalse(any("positive" in str(item.message) for item in caught))
            plt.close(plot.fig)

    def test_explicit_limits_are_positive_and_retain_physical_units(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1
        )
        data = simulation.results[1].raw_buffers.time_delays[0]
        for limits in ((-1, 1), (1, 1), (2, 1), (np.nan, 1), (1, np.inf)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                TimeDelayHistogramPlot(
                    data=data, context=simulation.manifest, ylim=limits
                )
        for limits in ((0, 1), (-1, 1), (1, 1), (2, 1), (np.nan, 1), (1, np.inf)):
            with self.subTest(log_limits=limits), self.assertRaises(ValueError):
                TimeDelayHistogramPlot(
                    data=data, context=simulation.manifest, log_ylim=limits
                )
        plot = TimeDelayHistogramPlot(
            data=data, context=simulation.manifest, ylim=(0.05, 0.051), log_ylim=(1e-5, 1)
        )

        def save_stub(figure, path, **options):
            Path(path).write_bytes(b"plot")

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_stub),
        ):
            plot.plot(root)
        np.testing.assert_allclose(plot.ax.get_ylim(), (0.05, 0.051))
        np.testing.assert_allclose(plot.log_ax.get_ylim(), (1e-5, 1))
        self.assertTrue(plot.axes.ytick_labels)
        self.assertIsNotNone(plot.ax.get_legend())
        self.assertIsNone(plot.log_ax.get_legend())
        self.assertEqual(len(plot.log_ax.xaxis.get_minorticklocs()), 0)
        self.assertEqual(len(plot.log_ax.yaxis.get_minorticklocs()), 0)
        plt.close(plot.fig)


class DelayReferenceEdgesTests(PlotTestCase):
    def test_edges_reach_fixed_log_floor_without_extrapolation(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(),
            energies=[0],
            realizs=1,
            coupling_multipliers=(1,),
        )
        result = simulation.results[1]
        for transmission in (1.0, 0.33, 0.04, 0.001):
            for buffers in (
                result.raw_buffers,
                result.wgt_unfolded_buffers,
                result.raw_collision_buffers,
                result.wgt_unfolded_collision_buffers,
            ):
                original = buffers.time_delays[0]
                data = attrs.evolve(
                    original,
                    support=(-40.0, 40.0),
                    transmission_coefficients=np.full(
                        simulation.compound.num_open_channels, transmission
                    ),
                    heisenberg_time=7.0,
                )
                with self.subTest(
                    transmission=transmission,
                    quantity=data.quantity,
                    unfolding=data.unfolding,
                ):
                    cls = (
                        TimeDelayHistogramPlot
                        if data.unfolding == "raw"
                        else UnfoldedTimeDelayHistogramPlot
                    )
                    scale = data.scale * (
                        simulation.compound.ensemble.num_majoranas
                        if data.unfolding == "raw"
                        else 1
                    )
                    limits = (1e-3 / scale, 1e3 / scale)
                    plot = cls(
                        data=data,
                        context=simulation.manifest,
                        log_ylim=limits,
                        num_points=64,
                    )
                    with patch.object(Plot, "finish_plot"):
                        plot.plot("unused")
                    np.testing.assert_array_equal(plot.log_ax.get_ylim(), limits)
                    lower, upper = plot._reference_support()
                    curve = plot.log_ax.lines[0]
                    times = np.asarray(curve.get_xdata(), dtype=float)
                    values = np.asarray(curve.get_ydata(), dtype=float)
                    mask = np.ma.getmaskarray(cast(np.ndarray, curve.get_ydata()))
                    self.assertGreater(len(times), plot.num_points)
                    np.testing.assert_array_equal(mask, (times < lower) | (times > upper))
                    self.assertTrue(np.all(values[mask] == 0))
                    for edge in (lower, upper):
                        index = int(np.flatnonzero(times == edge)[0])
                        self.assertEqual(values[index], 0)
                        self.assertFalse(mask[index])
                        # The physical zero at the support edge is clipped below
                        # the viewport, rather than ending at the last coarse sample.
                        display_y = curve.get_transform().transform([[edge, 0.0]])[0, 1]
                        self.assertLess(display_y, plot.log_ax.bbox.ymin)
                    if transmission == 1:
                        heisenberg_time = 7.0 if data.unfolding == "raw" else 2 * np.pi
                        np.testing.assert_allclose(
                            [lower, upper],
                            np.array([3 - np.sqrt(8), 3 + np.sqrt(8)])
                            * heisenberg_time
                            / simulation.compound.num_open_channels,
                        )
                    plt.close(plot.fig)

    def test_automatic_log_window_is_frozen_before_refining_edges(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=2, coupling_multipliers=(1,)
        )
        simulation.execute()
        data = simulation.results[1].raw_buffers.time_delays[0]
        plot = TimeDelayHistogramPlot(data=data, context=simulation.manifest)
        bounds = []
        refine = plot._refine_reference

        def capture(times):
            bounds.append(plot.log_ax.get_ylim())
            return refine(times)

        with (
            patch.object(plot, "_refine_reference", side_effect=capture),
            patch.object(Plot, "finish_plot"),
        ):
            plot.plot("unused")
        np.testing.assert_array_equal(plot.log_ax.get_ylim(), bounds[0])
        plt.close(plot.fig)

    def test_support_outside_the_displayed_time_range_is_clipped(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1, coupling_multipliers=(1,)
        )
        original = simulation.results[1].raw_buffers.time_delays[0]
        data = attrs.evolve(
            original, transmission_coefficients=np.ones(2), heisenberg_time=7.0
        )
        probe = TimeDelayHistogramPlot(data=data, context=simulation.manifest)
        lower, upper = probe._reference_support()
        base = data.log_base
        assert base is not None
        clipped_support = tuple(np.log([lower * 1.1, upper * 0.9]) / np.log(base))
        data = attrs.evolve(data, support=clipped_support)
        plot = TimeDelayHistogramPlot(data=data, context=simulation.manifest)
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        times = np.asarray(plot.log_ax.lines[0].get_xdata(), dtype=float)
        self.assertTrue(np.all((times >= data.bins[0]) & (times <= data.bins[-1])))
        self.assertTrue(np.all((times > lower) & (times < upper)))
        plt.close(plot.fig)


class CurrentDelayArchiveTests(PlotTestCase):
    def test_manifest_requires_exact_current_configuration_keys(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1, coupling_multipliers=(1,)
        )
        for key in (
            "raw_linear_delay_range",
            "unfolded_linear_delay_range",
            "unexpected",
        ):
            with self.subTest(key=key):
                configuration = deepcopy(simulation.manifest.configuration)
                cast(dict[str, object], configuration["parameters"])[key] = None
                manifest = attrs.evolve(simulation.manifest, configuration=configuration)
                self.assertIn(key, manifest.configuration["parameters"])
                self.assertIn(key, manifest.aggregation_configuration["parameters"])
                with self.assertRaisesRegex(ValueError, "unexpected fields"):
                    manifest.create_simulation()

    def test_archive_requires_exact_current_fields(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1, coupling_multipliers=(1,)
        )
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            saved = simulation.save(root)
            path = saved / simulation.results[1].raw_buffers.time_delays[0].to_path
            original = archive_fields(path)
            for field in ("automatic_linear_range", "unexpected_field"):
                with self.subTest(field=field):
                    np.savez_compressed(
                        path, allow_pickle=False, **(original | {field: np.array(False)})
                    )
                    with self.assertRaisesRegex(ValueError, "required structure"):
                        Data.load(path)
                    with (
                        no_sampling(),
                        patch(THEORY, side_effect=AssertionError("Theory solve")),
                        self.assertRaisesRegex(ValueError, "required structure"),
                    ):
                        Simulation.load(saved)

    def test_additional_datasets_are_rejected_instead_of_skipped(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=[0], realizs=1, coupling_multipliers=(1,)
        )
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            saved = simulation.save(root)
            data = simulation.results[1].raw_buffers.time_delays[0]
            name = data.file_name + "_linear"
            destination = saved / data.output_subdirectory / name
            destination.mkdir()
            path = destination / (name + "_data.npz")
            payload = archive_fields(saved / data.to_path) | {"file_name": np.array(name)}
            for extra in (
                {},
                {"automatic_linear_range": np.array(False), "log_base": np.array(np.nan)},
            ):
                np.savez_compressed(path, allow_pickle=False, **(payload | extra))
                with (
                    no_sampling(),
                    patch(THEORY, side_effect=AssertionError("Theory solve")),
                    self.assertRaises(ValueError),
                ):
                    Simulation.load(saved)
