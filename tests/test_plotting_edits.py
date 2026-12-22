"""Presentation conversions must agree with the underlying saved statistics."""

import tempfile
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator

from rmtpy._plotting import _pad_ylim, _set_tick_aligned_ylim
from rmtpy.ensembles import GOE, GSE, GUE, SYK, Poisson
from rmtpy.grids import compute_bin_centers
from rmtpy.simulations import (
    CDOEstimateSimulation,
    ResonanceStatisticsSimulation,
    SpectralStatisticsSimulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.cdo_estimate import CDOEstimateData
from rmtpy.simulations.cdo_estimate.cdo_estimate_plot_axes import (
    CDOAxes,
    configure_linear_y_axis,
)
from rmtpy.simulations.cdo_estimate.survival_probability import SurvivalProbabilityPlot
from rmtpy.simulations.elastic_enhancement_factor import ElasticEnhancementFactorPlot
from rmtpy.simulations.plot_axes import ConfigurableAxes
from rmtpy.simulations.resonance_statistics.width_histogram import (
    WidthHistogramPlot,
)
from rmtpy.simulations.scattering_correlations.scattering_correlations import (
    ScatteringCorrelationsPlot,
)
from rmtpy.simulations.spectral_statistics.spectral_coefficients_histogram import (
    SpectralCoefficientsHistogramPlot,
)
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsPlot,
)
from tests.cdo_support import reference_for
from tests.scattering_support import build_scattering_simulation
from tests.support import PlotTestCase, build_simulation
from tests.test_elastic_enhancement_factor import build as build_enhancement_simulation


def save_stub(_figure: Figure, destination: str | Path, **_options: object) -> None:
    _ = Path(destination).write_bytes(b"plot inspection")


class PlottingEditTests(PlotTestCase):
    def test_nonnegative_autoscaling_starts_at_zero_far_from_the_origin(self):
        for error in (0.25, 20.0):
            for inverted in (False, True):
                figure, axis = plt.subplots()
                measurement = axis.errorbar([0, 1], [10, 12], yerr=error)
                if inverted:
                    axis.invert_yaxis()
                _set_tick_aligned_ylim(axis, nonnegative=True)
                limits = axis.get_ylim()
                self.assertEqual(min(limits), 0.0)
                self.assertGreaterEqual(max(limits), 12 + error)
                self.assertEqual(axis.yaxis_inverted(), inverted)
                _set_tick_aligned_ylim(axis, nonnegative=True)
                np.testing.assert_array_equal(axis.get_ylim(), limits)
                endpoints = np.asarray(measurement.lines[2][0].get_segments())[:, :, 1]
                np.testing.assert_array_equal(
                    endpoints, [[10 - error, 10 + error], [12 - error, 12 + error]]
                )
                plt.close(figure)

    def test_zero_floor_keeps_the_existing_upper_buffer(self):
        for limits in ((0, 1.5), (-0.1, 1.7)):
            for inverted in (False, True):
                figure, axes = plt.subplots(1, 2)
                for axis in axes:
                    axis.set_ylim(limits[::-1] if inverted else limits)
                    axis.yaxis.set_major_locator(FixedLocator((0, 0.5, 1, 1.5)))
                _pad_ylim(axes[0])
                _pad_ylim(axes[1], nonnegative=True)
                signed = sorted(axes[0].get_ylim())
                nonnegative = sorted(axes[1].get_ylim())
                self.assertEqual(nonnegative[0], 0)
                self.assertEqual(nonnegative[1], signed[1])
                if limits == (0, 1.5):
                    np.testing.assert_allclose(nonnegative, (0, 1.575))
                initial = axes[1].get_ylim()
                _pad_ylim(axes[1], nonnegative=True)
                figure.canvas.draw()
                np.testing.assert_array_equal(axes[1].get_ylim(), initial)
                self.assertEqual(axes[1].yaxis_inverted(), inverted)

    def test_nonzero_first_ticks_and_logarithmic_ranges_keep_symmetric_gaps(self):
        for logarithmic, ticks in (
            (False, (1, 2, 3)),
            (False, (-1, 0, 1)),
            (False, (1e-12, 0.5, 1)),
            (True, (0.01, 0.1, 1)),
        ):
            figure, axes = plt.subplots(1, 2)
            for axis in axes:
                if logarithmic:
                    axis.set_yscale("log")
                axis.set_ylim(ticks[0], ticks[-1])
                axis.yaxis.set_major_locator(FixedLocator(ticks))
            _pad_ylim(axes[0])
            _pad_ylim(axes[1], nonnegative=True)
            np.testing.assert_array_equal(axes[1].get_ylim(), axes[0].get_ylim())

    def test_nonnegative_shared_axes_clip_only_the_view_of_negative_error_tails(self):
        figure, axes = plt.subplots(1, 2, sharey=True)
        error = axes[0].errorbar([0, 1], [0, 1], yerr=[0.25, 0.25])
        band = axes[1].fill_between([0, 1], [-0.5, 0], [0.5, 1])
        vertices = np.asarray(band.get_paths()[0].vertices, dtype=float).copy()
        for axis in axes:
            _set_tick_aligned_ylim(axis, nonnegative=True)
        initial = axes[0].get_ylim()
        for axis in axes:
            _set_tick_aligned_ylim(axis, nonnegative=True)
            self.assertEqual(axis.get_ylim()[0], 0)
            self.assertEqual(axis.get_yticks()[0], 0)
            self.assertGreater(axis.get_ylim()[1], axis.get_yticks()[-1])
            np.testing.assert_allclose(axis.get_ylim(), initial)
        np.testing.assert_array_equal(band.get_paths()[0].vertices, vertices)
        self.assertEqual(error.lines[2][0].get_segments()[0][0, 1], -0.25)
        figure.canvas.draw()

    def test_ordinary_cdo_uncertainty_does_not_introduce_negative_major_ticks(self):
        figure, axis = plt.subplots()
        axes = CDOAxes()
        axis.plot([0, 1], [0.1, 0.5])
        band = axis.fill_between([0, 1], [-0.4, -0.1], [0.6, 1.1])
        vertices = np.asarray(band.get_paths()[0].vertices, dtype=float).copy()
        configure_linear_y_axis(
            axis,
            axes,
            dimension=8,
            quantity="hilbert_schmidt_divergence",
            scaled_excess=False,
        )
        axes.configure(cast(ConfigurableAxes, cast(object, axis)))
        _pad_ylim(axis, nonnegative=True)
        self.assertEqual(axis.get_yticks()[0], 0)
        self.assertEqual(axis.get_ylim()[0], 0)
        self.assertGreater(axis.get_ylim()[1], axis.get_yticks()[-1])
        np.testing.assert_array_equal(band.get_paths()[0].vertices, vertices)

    def test_positive_signed_correlation_keeps_its_lower_buffer(self):
        simulation = build_scattering_simulation()
        data = simulation.results[1.0].data
        data.connected_correlation[0] = [0.2, 0.3, 0.4]
        plot = ScatteringCorrelationsPlot(
            data=data, context=simulation.manifest, show_uncertainty=False
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_stub),
        ):
            plot.plot(root)
        self.assertEqual(plot.ax.get_yticks()[0], 0)
        self.assertLess(plot.ax.get_ylim()[0], 0)

    def test_coefficient_pdf_with_negative_abscissae_starts_at_zero(self):
        simulation = build_simulation("spectral", max_degree=1)
        assert isinstance(simulation, SpectralStatisticsSimulation)
        data = simulation.coefficient_buffers[0]
        data.add_histogram_contribution(np.array([-0.4, -0.1, 0.2]))
        data.compute_statistics()
        plot = SpectralCoefficientsHistogramPlot(data=data, context=simulation.manifest)
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_stub),
        ):
            plot.plot(root)
        self.assertLess(plot.ax.get_xlim()[0], 0)
        self.assertEqual(plot.ax.get_ylim()[0], 0)
        self.assertGreater(plot.ax.get_ylim()[1], plot.ax.get_yticks()[-1])

    def test_scalar_errorbars_respect_ordinate_policy_without_modifying_errors(
        self,
    ):
        transmission = build_simulation("transmission", max_degree=0)
        from rmtpy.simulations import TransmissionCoefficientsSimulation

        assert isinstance(transmission, TransmissionCoefficientsSimulation)
        transmission_data = transmission.results[1.0].transmission_data[0]
        transmission_data.transmission_coefficients[:] = 0.1
        transmission_data.transmission_coefficients_standard_error[:] = 0.4
        enhancement = build_enhancement_simulation(degree=0)
        enhancement.data.enhancement_factor[:] = 0.1
        enhancement.data.enhancement_standard_error[:] = 0.4
        plots = (
            TransmissionCoefficientsPlot(
                data=transmission_data, context=transmission.manifest
            ),
            ElasticEnhancementFactorPlot(
                data=enhancement.data, context=enhancement.manifest
            ),
        )
        for plot in plots:
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(Figure, "savefig", new=save_stub),
            ):
                plot.plot(root)
            if plot._nonnegative_ordinate:
                self.assertEqual(plot.ax.get_ylim()[0], 0)
                self.assertEqual(plot.ax.get_yticks()[0], 0)
            else:
                self.assertLess(plot.ax.get_ylim()[0], -0.3)
                self.assertLess(plot.ax.get_yticks()[0], 0)
            self.assertGreater(plot.ax.get_ylim()[1], plot.ax.get_yticks()[-1])
            endpoints = np.asarray(
                cast(LineCollection, plot.ax.collections[0]).get_segments()
            )
            self.assertAlmostEqual(float(endpoints[:, :, 1].min()), -0.3)
        np.testing.assert_array_equal(
            transmission_data.transmission_coefficients_standard_error, 0.4
        )
        np.testing.assert_array_equal(enhancement.data.enhancement_standard_error, 0.4)

    def test_pole_width_heights_are_pdf_values_without_changing_saved_data(self):
        simulation = build_simulation("resonance", max_degree=0)
        assert isinstance(simulation, ResonanceStatisticsSimulation)
        for buffers in (simulation.raw_buffers,):
            data = buffers.resonance_widths
            data.add_histogram_contribution(np.geomspace(1e-3, 1e2, 31))
            data.compute_statistics()
            density, bins = data.histogram.copy(), data.bins.copy()
            cls = WidthHistogramPlot
            plot = cls(data=data, context=simulation.manifest)
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            np.testing.assert_allclose(
                [cast(Rectangle, bar).get_height() for bar in plot.ax.patches],
                density,
            )
            np.testing.assert_array_equal(data.histogram, density)
            np.testing.assert_array_equal(data.bins, bins)
            self.assertEqual(r"$p(\gamma_\mu)$", plot.axes.ylabel)
            self.assertNotIn(r"\log_{10}", plot.axes.xlabel)

    def test_delay_density_ticks_use_the_horizontal_time_scale(self):
        simulation = build_simulation("delays", max_degree=0)
        assert isinstance(simulation, TimeDelayStatisticsSimulation)
        result = simulation.results[1.0]
        for buffers in (result.raw_buffers, result.wgt_unfolded_buffers):
            data = buffers.time_delays[0]
            data.add_histogram_contribution(compute_bin_centers(data.bins)[::7])
            data.compute_statistics()
            density = data.histogram.copy()
            raw = data.unfolding == "raw"
            cls = TimeDelayHistogramPlot if raw else UnfoldedTimeDelayHistogramPlot
            plot = cls(data=data, context=simulation.manifest)
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            # Read the displayed numbers independently of the tick generator.
            labels = np.array(
                [float(label.strip("$")) for label in plot.axes.ytick_labels]
            )
            scale = data.scale * (
                simulation.compound.ensemble.num_majoranas if raw else 1
            )
            np.testing.assert_allclose(labels, np.array(plot.axes.yticks) * scale)
            np.testing.assert_allclose(
                [cast(Rectangle, bar).get_height() for bar in plot.ax.patches],
                density,
            )
            np.testing.assert_array_equal(data.histogram, density)
            self.assertFalse(plot.ax.texts)
            self.assertEqual(plot.legend.labels[0], "MC")
            self.assertIn("$E =", plot.axes.title)
            self.assertTrue(plot.pdf_legend.startswith(r"Eq.\ (16)"))
            # Caller bounds retain their original physical density units.
            custom = cls(data=data, context=simulation.manifest, ylim=(0.01, 0.3))
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(Figure, "savefig", new=save_stub),
            ):
                custom.plot(root)
            np.testing.assert_array_equal(custom.ax.get_ylim(), (0.01, 0.3))

    def test_survival_asymptotes_follow_only_validated_symmetry_classes(self):
        for ensemble in (
            GOE(seed=123, num_majoranas=6),
            GUE(seed=123, num_majoranas=6),
            GSE(seed=123, num_majoranas=6),
            Poisson(seed=123, num_majoranas=6),
            SYK(seed=123, num_majoranas=14, q=4, is_even_parity=False),
            SYK(seed=123, num_majoranas=16, q=4),
            SYK(seed=123, num_majoranas=8, q=2),
        ):
            context = CDOEstimateSimulation(
                ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
            ).manifest
            for unfolding in ("raw", "weight", "variate"):
                data = CDOEstimateData(
                    dimension=ensemble.dimension,
                    num_times=3,
                    unfolding=unfolding,
                    polynomial_degree=1 if unfolding == "variate" else None,
                    file_name=f"cdo_estimate_{unfolding}",
                )
                data.populations[:] = 1 / ensemble.dimension
                data.survival_probability_standard_error[:] = 0.01
                for uncertainty in (False, True):
                    plot = SurvivalProbabilityPlot(
                        data=data, context=context, show_uncertainty=uncertainty
                    )
                    with patch.object(Plot, "finish_plot"):
                        plot.plot("unused")
                    beta, dimension = ensemble.dyson_index, ensemble.dimension
                    self.assertEqual(len(plot.ax.lines), 2 if beta in (1, 2) else 1)
                    if beta in (1, 2):
                        expected = (
                            3 / (dimension + 2) if beta == 1 else 2 / (dimension + 1)
                        )
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[-1].get_ydata(), dtype=float),
                            expected,
                        )
                        self.assertEqual(plot.ax.lines[-1].get_linestyle(), "--")
                    self.assertEqual(
                        plot.file_name, f"mean_survival_probability_{unfolding}_plot"
                    )
                    self.assertNotIn(r"\pm", "".join(plot._rendered_legend.labels))
                    plt.close(plot.fig)

    def test_default_density_padding_is_stable_and_explicit_limits_are_exact(self):
        from rmtpy.simulations.spectral_statistics.spectral_histogram import (
            SpectralHistogramPlot,
        )

        simulation = build_simulation("spectral", max_degree=0)
        assert isinstance(simulation, SpectralStatisticsSimulation)
        for limits in (None, (0.25, 1.75), (-0.2, 1.75)):
            plot = SpectralHistogramPlot(
                data=simulation.raw_buffers.levels, context=simulation.manifest
            )
            if limits is not None:
                plot.ylim = limits
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(Figure, "savefig", new=save_stub),
            ):
                plot.plot(Path(root) / "first")
                first = plot.ax.get_ylim()
                plot.plot(Path(root) / "second")
            np.testing.assert_array_equal(plot.ax.get_ylim(), first)
            scale = np.pi * simulation.ensemble.spectral_radius
            np.testing.assert_allclose(
                np.array(first) * scale, limits if limits is not None else (0.0, 3.25)
            )
            self.assertEqual(plot.monte_carlo_label("custom samples"), "custom samples")

    def test_standalone_padding_is_idempotent_after_render_and_inversion(self):
        for logarithmic in (False, True):
            for inverted in (False, True):
                figure, axis = plt.subplots()
                if logarithmic:
                    axis.set_yscale("log")
                axis.plot([0, 1], [0.2, 0.8])
                if inverted:
                    axis.invert_yaxis()
                _set_tick_aligned_ylim(axis)
                limits = axis.get_ylim()
                for _ in range(3):
                    _set_tick_aligned_ylim(axis)
                    _pad_ylim(axis)
                figure.tight_layout()
                figure.canvas.draw()
                np.testing.assert_allclose(axis.get_ylim(), limits)
                self.assertEqual(axis.yaxis_inverted(), inverted)
