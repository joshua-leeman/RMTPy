import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection, QuadMesh

from rmtpy import api
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GSE
from rmtpy.families.pole_statistics import local_widths
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.raw_transmission_theory import RawTransmissionTheory
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
    ComplexEnergyHistogramPlot,
)
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    TransmissionPrediction,
)
from tests.resonance_support import compare_payload, estimate, plot_data, saved
from tests.support import (
    PlotTestCase,
    archive_fields,
    assert_data_equal,
    build_compound,
    histogram_counts,
    no_sampling,
)
from tests.test_resonance_statistics import histogram2d_counts


class RawComplexEnergyHistogramTests(unittest.TestCase):
    def test_local_spacing_uses_physical_energy_and_full_dimension(self) -> None:
        ensemble = GSE(
            seed=123,
            num_majoranas=6,
            interaction_strength=0.7,
            max_spectral_polynomial_degree=0,
        )
        self.assertEqual(ensemble.eigval_degeneracy, 2)
        simulation = plot_data(
            compound=CompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=ensemble,
                couplings=np.full(3, 0.7),
                symmetry_preserving_contacts=False,
            ),
            realizs=1,
        )
        radius = ensemble.spectral_radius
        centers = radius * np.array([-0.8, 0.0, 0.8, 1.0, 1.1])
        widths = np.full(centers.size, 0.4)
        raw = simulation
        normalized, valid = local_widths(ensemble, centers, widths)
        raw.complex.add_histogram_contribution(
            x_data=centers[valid] / radius, y_data=normalized
        )
        raw.widths.add_histogram_contribution(
            normalized / 0.5, excluded_count=int((~valid).sum())
        )
        # Independent semicircle density, including zero density at/outside the edge.
        density = (
            2 / (np.pi * radius) * np.sqrt(np.maximum(1 - (centers / radius) ** 2, 0))
        )
        normalized_widths = widths * ensemble.dimension * density
        np.testing.assert_array_equal(
            raw.complex.counts,
            histogram2d_counts(
                centers / radius, normalized_widths, histogram=raw.complex
            ),
        )
        self.assertEqual(int(raw.complex.counts.sum()), 3)
        self.assertEqual(raw.complex.realizs, 1)
        np.testing.assert_array_equal(
            raw.widths.counts,
            histogram_counts(
                (normalized_widths[density > 0] / 0.5,), bins=raw.widths.bins
            ),
        )
        raw.complex.compute_statistics()
        self.assertAlmostEqual(float(raw.complex.histogram.sum()), 1.0)

    def test_normalized_conditional_mean_and_realization_standard_error(self) -> None:
        simulation = plot_data(compound=build_compound(), realizs=4)
        ensemble = simulation.compound.ensemble
        histogram = simulation.complex
        width_samples = ([0.2], [0.4, 0.8], [], [0.3, 0.5])
        representative_sums: list[float] = []
        for widths in width_samples:
            values = np.array(widths)
            # Keep a full spectrum; edge poles contribute nothing to the log bins.
            excluded_count = ensemble.dimension - values.size
            centers = np.concatenate(
                (np.zeros(values.size), np.full(excluded_count, ensemble.spectral_radius))
            )
            y, valid = local_widths(
                ensemble, centers, np.concatenate((values, np.full(excluded_count, 0.7)))
            )
            histogram.add_histogram_contribution(
                x_data=centers[valid] / ensemble.spectral_radius, y_data=y
            )
            normalized = (
                values * 2 * ensemble.dimension / (np.pi * ensemble.spectral_radius)
            )
            indices = np.searchsorted(histogram.y_bins, normalized, side="right") - 1
            representatives = np.sqrt(histogram.y_bins[:-1] * histogram.y_bins[1:])
            representative_sums.append(float(representatives[indices].sum()))
        histogram.compute_statistics()
        counts = np.array([len(widths) for widths in width_samples])
        mean = float(np.sum(representative_sums) / counts.sum())
        error = (
            np.sqrt(4 / 3 * np.sum((np.array(representative_sums) - mean * counts) ** 2))
            / counts.sum()
        )
        row = np.searchsorted(histogram.x_bins, 0.0, side="right") - 1
        self.assertAlmostEqual(
            float(histogram.conditional_average_vertical_values[row]), mean
        )
        self.assertAlmostEqual(
            float(histogram.conditional_average_vertical_values_standard_error[row]),
            error,
        )


class ComplexEnergyHistogramPersistenceTests(unittest.TestCase):
    def test_simulation_round_trip_preserves_normalization_and_all_statistics(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as root:
            run = saved(root, compound=build_compound(max_degree=2))
            data = estimate(
                run,
                "complex_histogram",
                edges=np.linspace(-1.2, 1.2, 13),
                width_edges=np.geomspace(1e-8, 1e8, 21),
            )
            key = api.attach(run, data)
            with no_sampling():
                restored = api.load(key, store=root)
            compare_payload(self, data, restored)
            self.assertEqual(
                restored.details["width_normalization"], "local_mean_spacing"
            )
            a = restored.values
            np.testing.assert_allclose(
                np.sum(
                    a["density"]
                    * np.diff(a["edges"])[:, None]
                    * np.diff(a["width_edges"])
                ),
                1.0,
            )
            np.testing.assert_allclose(
                np.sum(
                    a["log_density"]
                    * np.diff(a["edges"])[:, None]
                    * np.diff(np.log10(a["width_edges"]))
                ),
                1.0,
            )

    def test_legacy_and_incompatible_archives_are_rejected(self) -> None:
        for unfolding, _degree in (("raw", None),):
            histogram = ComplexEnergyHistogram.create_raw()
            with tempfile.TemporaryDirectory() as root:
                histogram.save(directory=root)
                archive = Path(root) / histogram.to_path
                original = archive_fields(archive)
                opposite = "unfolded" if unfolding == "raw" else "local_mean_spacing"
                for normalization in (None, "spectral_radius", "unrecognized", opposite):
                    with self.subTest(unfolding=unfolding, normalization=normalization):
                        payload = original.copy()
                        if normalization is None:
                            del payload["width_normalization"]
                        else:
                            payload["width_normalization"] = np.array(normalization)
                        np.savez_compressed(archive, allow_pickle=False, **payload)
                        with self.assertRaises(ValueError):
                            Data.load(archive)

    def test_incompatible_merge_and_restore_leave_target_unchanged(self) -> None:
        target = ComplexEnergyHistogram.create_raw()
        target.add_histogram_contribution(x_data=np.array([0.0]), y_data=np.array([0.4]))
        target.compute_statistics()
        original = deepcopy(target)
        contribution = deepcopy(target)
        object.__setattr__(contribution, "width_normalization", "spectral_radius")
        for method in (target.add_data_contribution, target.restore):
            with self.assertRaisesRegex(ValueError, "width normalization.*rerun"):
                method(contribution)
            assert_data_equal(self, original, target)


class ComplexEnergyHistogramPlotTests(PlotTestCase):
    def make_theory_plot(self, transmissions: np.ndarray) -> ComplexEnergyHistogramPlot:
        simulation = plot_data(compound=build_compound(), realizs=1)
        histogram = simulation.complex
        histogram.add_histogram_contribution(
            x_data=np.array([0.001, 0.007]), y_data=np.array([0.2, 0.21])
        )
        histogram.compute_statistics()
        theory = RawTransmissionTheory(
            theory_energies=simulation.compound.ensemble.spectral_radius
            * np.linspace(-0.8, 0.8, transmissions.shape[1]),
            num_open_channels=transmissions.shape[0],
        )
        theory.set_prediction(
            TransmissionPrediction(
                transmission_coefficients=transmissions,
                mean_scattering_amplitudes=np.zeros_like(transmissions, dtype=complex),
                diagnostics=np.zeros_like(theory.theory_diagnostics),
                backend="test",
            )
        )
        return ComplexEnergyHistogramPlot(
            data=histogram,
            context=simulation.manifest,
            raw_theory=theory,
            show_uncertainty=False,
        )

    def test_single_histogram_preserves_data_scales_and_styles(self) -> None:
        plot = self.make_theory_plot(np.array([[0.25, 0.5, 0.75], [0.5, 0.75, 0.875]]))
        plot.dpi = 40
        original = deepcopy(plot.data)
        with tempfile.TemporaryDirectory() as root:
            plot.plot(root)
            self.assertTrue((Path(root) / "complex_energy_histogram_plot.png").is_file())
        self.assertEqual(plot.fig.axes, [plot.ax])
        np.testing.assert_allclose(
            plot.fig.get_size_inches(), plt.rcParams["figure.figsize"]
        )
        self.assertEqual(plot.ax.get_xscale(), "linear")
        self.assertEqual(plot.ax.get_yscale(), "log")
        self.assertEqual(plot.ax.get_title(), plot.simulation_title(r"$S$-matrix Poles"))
        self.assertEqual(plot.ax.get_ylabel(), r"$\Gamma / \overline{s}$")
        self.assertEqual(plot.ax.get_xlabel(), "$E / E_0$")
        self.assertTrue(plot.ax.get_xticklabels())
        np.testing.assert_allclose(plot.ax.get_xlim(), (-1.2, 1.2))
        np.testing.assert_allclose(np.log10(plot.ax.get_ylim()), (-2.5, 4.5))
        np.testing.assert_allclose(plot.ax.get_yticks(), 10.0 ** np.arange(-2, 5, 2))
        self.assertEqual(
            tuple(tick.get_text() for tick in plot.ax.get_yticklabels()),
            ("$10^{-2}$", "$10^{0}$", "$10^{+2}$", "$10^{+4}$"),
        )
        self.assertEqual(len(plot.ax.xaxis.get_minorticklocs()), 0)
        self.assertEqual(len(plot.ax.yaxis.get_minorticklocs()), 0)
        self.assertEqual(plot.ax.get_facecolor(), (0.0, 0.0, 0.0, 1.0))
        mesh = next(item for item in plot.ax.collections if isinstance(item, QuadMesh))
        expected = np.where(original.histogram > 0, original.histogram, np.nan)
        mesh_values = mesh.get_array()
        assert isinstance(mesh_values, np.ma.MaskedArray)
        np.testing.assert_array_equal(mesh_values.filled(np.nan), expected)
        x_mesh, y_mesh = np.meshgrid(original.x_bins, original.y_bins, indexing="ij")
        coordinates = np.asarray(mesh.get_coordinates())
        np.testing.assert_array_equal(coordinates[:, :, 0], x_mesh)
        np.testing.assert_array_equal(coordinates[:, :, 1], y_mesh)
        self.assertEqual(mesh.get_cmap().name, "magma")
        self.assertEqual(len(plot.ax.lines), 3)
        np.testing.assert_array_equal(
            np.asarray(plot.ax.lines[0].get_ydata()),
            original.conditional_average_vertical_values,
        )
        legend = plot.ax.get_legend()
        assert legend is not None
        self.assertEqual(
            tuple(text.get_text() for text in legend.get_texts()),
            plot._rendered_legend.labels,
        )
        assert_data_equal(self, original, plot.data)

    def test_empty_histogram_keeps_fixed_range_with_or_without_theory(self) -> None:
        for populated in (False, True):
            for available in (False, True):
                with self.subTest(populated=populated, reference=available):
                    plot = self.make_theory_plot(np.full((2, 2), 0.25))
                    if not available:
                        plot.raw_theory = None
                    if not populated:
                        plot.data.reset_statistics()
                    plot.dpi = 40
                    with tempfile.TemporaryDirectory() as root:
                        plot.plot(root)
                    self.assertEqual(plot.fig.axes, [plot.ax])
                    np.testing.assert_allclose(np.log10(plot.ax.get_ylim()), (-2.5, 4.5))
                    self.assertEqual(bool(plot.ax.collections), populated)
                    self.assertFalse(plot.ax.texts)
                    self.assertEqual(len(plot.ax.xaxis.get_minorticklocs()), 0)
                    self.assertEqual(len(plot.ax.yaxis.get_minorticklocs()), 0)

    def test_moldauer_simonius_sums_unequal_channels_in_local_spacing_units(self) -> None:
        plot = self.make_theory_plot(np.array([[0.25, 0.5, 0.75], [0.5, 0.75, 0.875]]))
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        mean, weisskopf, moldauer_simonius = plot.ax.lines
        np.testing.assert_array_equal(
            np.asarray(mean.get_ydata()), plot.data.conditional_average_vertical_values
        )
        np.testing.assert_allclose(
            np.asarray(weisskopf.get_ydata()), np.array([0.75, 1.25, 1.625]) / (2 * np.pi)
        )
        np.testing.assert_allclose(
            np.asarray(moldauer_simonius.get_ydata()),
            np.log([8 / 3, 8, 32]) / (2 * np.pi),
        )
        for curve in (weisskopf, moldauer_simonius):
            np.testing.assert_allclose(np.asarray(curve.get_xdata()), [-0.8, 0.0, 0.8])
        self.assertEqual(weisskopf.get_color(), "Lime")
        self.assertEqual(moldauer_simonius.get_color(), "#FFFFFF")
        self.assertEqual(moldauer_simonius.get_linestyle(), "--")
        self.assertEqual(moldauer_simonius.get_linewidth(), weisskopf.get_linewidth())
        self.assertEqual(
            plot._rendered_legend.labels[-2:],
            (plot.theory_legend, "Moldauer–Simonius"),
        )

    def test_moldauer_simonius_agrees_with_weisskopf_at_tiny_transmission(self) -> None:
        plot = self.make_theory_plot(np.array([[1e-20, 2e-20], [3e-20, 4e-20]]))
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        np.testing.assert_allclose(
            np.asarray(plot.ax.lines[-1].get_ydata()),
            np.array([4e-20, 6e-20]) / (2 * np.pi),
            rtol=1e-14,
            atol=0,
        )
        np.testing.assert_allclose(
            np.asarray(plot.ax.lines[-1].get_ydata()),
            np.asarray(plot.ax.lines[-2].get_ydata()),
            rtol=1e-14,
            atol=0,
        )

    def test_moldauer_simonius_breaks_at_zero_unit_and_invalid_transmissions(
        self,
    ) -> None:
        near_unit = np.nextafter(1.0, 0.0)
        plot = self.make_theory_plot(
            np.array(
                [
                    [
                        0,
                        0.25,
                        1,
                        near_unit,
                        0.25,
                        np.nan,
                        np.inf,
                        -np.inf,
                        -0.1,
                        1.1,
                        0.75,
                    ],
                    [0, 0.5, 0.25, 0, 1, 0.25, 0.25, 0.25, 0.5, 0.25, 0.125],
                ]
            )
        )
        with (
            patch.object(Plot, "finish_plot"),
            np.errstate(divide="raise", invalid="raise"),
        ):
            plot.plot("unused")
        curve = plot.ax.lines[-1]
        values = np.asarray(curve.get_ydata())
        np.testing.assert_array_equal(
            np.isfinite(values),
            [False, True, False, True, False, False, False, False, False, False, True],
        )
        np.testing.assert_allclose(
            values[[1, 3, 10]],
            -np.log([0.375, 1 - near_unit, 0.21875]) / (2 * np.pi),
        )
        self.assertTrue(np.all(np.isnan(values[~np.isfinite(values)])))
        # Retaining every energy with NaNs between valid points breaks the line.
        np.testing.assert_allclose(
            np.asarray(curve.get_xdata()), np.linspace(-0.8, 0.8, 11)
        )

    def test_theory_overlays_require_a_completed_reference(self) -> None:
        for available in (False, True):
            with self.subTest(reference_present=available):
                plot = self.make_theory_plot(np.full((2, 2), 0.25))
                plot.raw_theory = (
                    RawTransmissionTheory(
                        theory_energies=np.array([-0.5, 0.5]), num_open_channels=2
                    )
                    if available
                    else None
                )
                with patch.object(Plot, "finish_plot"):
                    plot.plot("unused")
                self.assertEqual(len(plot.ax.lines), 1)
                self.assertEqual(plot.fig.axes, [plot.ax])
                self.assertFalse(plot.ax.texts)
                self.assertEqual(plot._rendered_legend.labels, plot.legend.labels)

    def test_replot_preserves_custom_theory_style_and_legend_without_duplicates(
        self,
    ) -> None:
        plot = self.make_theory_plot(np.array([[0.25, 0.5], [0.5, 0.75]]))
        plot.moldauer_simonius_color = "Magenta"
        plot.moldauer_simonius_legend = "mean width theory"
        plot.axes.xticks_minor = (-0.5, 0.5)
        plot.axes.yticks_minor = (-1.0, 1.0)
        plot.dpi = 40
        for _ in range(2):
            with (
                plt.rc_context(
                    {"xtick.minor.visible": True, "ytick.minor.visible": True}
                ),
                tempfile.TemporaryDirectory() as root,
            ):
                plot.plot(root)
            self.assertEqual(plot.fig.axes, [plot.ax])
            self.assertEqual(len(plot.ax.xaxis.get_minorticklocs()), 0)
            self.assertEqual(len(plot.ax.yaxis.get_minorticklocs()), 0)
            self.assertEqual(len(plot.ax.lines), 3)
            self.assertEqual(len(plot.legend.labels), 2)
            self.assertEqual(len(plot._rendered_legend.handles), 4)
            self.assertEqual(
                plot._rendered_legend.labels,
                (*plot.legend.labels, plot.theory_legend, "mean width theory"),
            )
            self.assertEqual(plot.ax.lines[-1].get_color(), "Magenta")
            self.assertEqual(plot.ax.lines[-1].get_label(), "mean width theory")

    def test_raw_labels_curves_and_bands_without_unfolded_histograms(self) -> None:
        simulation = plot_data(compound=build_compound(max_degree=2), realizs=3)
        for buffers in (simulation,):
            histogram = buffers.complex
            for factor in (0.9, 1.0, 1.1):
                histogram.add_histogram_contribution(
                    x_data=np.array([0.001, 0.007]),
                    y_data=factor * np.array([0.2, 0.21]),
                )
            histogram.compute_statistics()
            for show_uncertainty in (True, False):
                with self.subTest(
                    unfolding=histogram.unfolding,
                    degree=histogram.polynomial_degree,
                    uncertainty=show_uncertainty,
                ):
                    plot_class = ComplexEnergyHistogramPlot
                    plot = plot_class(
                        data=histogram,
                        context=simulation.manifest,
                        show_uncertainty=show_uncertainty,
                    )
                    with patch.object(Plot, "finish_plot"):
                        plot.plot("unused")
                    self.assertEqual(plot.axes.ylabel, r"$\Gamma / \overline{s}$")
                    legend = r"$\overline{\Gamma_\mu}(E)$"
                    self.assertEqual(plot.legend.labels[1], legend)
                    self.assertEqual(
                        plot._rendered_legend.labels[1],
                        legend,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(plot.ax.lines[0].get_ydata()),
                        histogram.conditional_average_vertical_values,
                    )
                    bands = [
                        item
                        for item in plot.ax.collections
                        if isinstance(item, PolyCollection)
                    ]
                    self.assertEqual(len(bands), int(show_uncertainty))
                    if show_uncertainty:
                        mean = histogram.conditional_average_vertical_values
                        error = (
                            histogram.conditional_average_vertical_values_standard_error
                        )
                        vertices = np.asarray(
                            bands[0].get_paths()[0].vertices, dtype=float
                        )
                        self.assertAlmostEqual(
                            float(vertices[:, 1].min()), float(np.nanmin(mean - error))
                        )
                        self.assertAlmostEqual(
                            float(vertices[:, 1].max()), float(np.nanmax(mean + error))
                        )
                    self.assertEqual(plot.axes.xlabel, "$E / E_0$")
                    self.assertEqual(plot.ax.get_yscale(), "log")
                    np.testing.assert_array_equal(plot.xlim, (-1.2, 1.2))
                    np.testing.assert_allclose(np.log10(plot.ylim), (-2.5, 4.5))
