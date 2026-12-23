"""Weisskopf normalization, exact width references, and realization errors."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.patches import Rectangle
from scipy.integrate import quad
from scipy.special import shichi

from rmtpy import api
from rmtpy.compounds import PoissonCompoundEnsemble
from rmtpy.ensembles import Poisson
from rmtpy.families.pole_statistics import local_widths
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogram,
    ResonanceHistogramPlot,
    UnfoldedResonanceHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from rmtpy.simulations.resonance_statistics.width_histogram import (
    WidthHistogram,
    WidthHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.width_references import (
    perfect_coupling_width_pdf,
    porter_thomas_width_pdf,
    width_reference_parameters,
)
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    DIAGNOSTIC_COLUMNS,
    TransmissionPrediction,
)
from tests.resonance_support import plot_data, saved, scale
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    build_compound,
)


class WeisskopfInterpolationTests(unittest.TestCase):
    def test_default_grid_is_401_points_and_smooth_reference_needs_one_check(self):
        compound = build_compound()
        calls = []
        reference = WeisskopfReference.compute(
            compound, solver=self.solver(lambda e: np.full_like(e, 0.6), calls)
        )
        self.assertEqual(len(calls), 801)
        self.assertEqual(reference.theory_refinement_rounds, 1)
        self.assertEqual(reference.theory_checked_intervals, 400)

    def solver(self, curve, calls):
        def solve(*, compound, energies):
            calls.extend(energies.tolist())
            transmission = np.broadcast_to(
                curve(energies), (compound.num_open_channels, len(energies))
            ).copy()
            return TransmissionPrediction(
                transmission_coefficients=transmission,
                mean_scattering_amplitudes=np.sqrt(1 - transmission).astype(complex),
                diagnostics=np.zeros((len(energies), len(DIAGNOSTIC_COLUMNS))),
                backend="analytic-test",
            )

        return solve

    def test_sharp_reference_refines_reuses_every_solve_and_round_trips(self):
        compound = build_compound()
        radius = compound.ensemble.spectral_radius

        def curve(e):
            return 0.05 + 0.8 / (1 + (e / (0.025 * radius)) ** 2)

        calls = []
        reference = WeisskopfReference.compute(
            compound,
            initial_energies=np.linspace(-radius, radius, 9),
            solver=self.solver(curve, calls),
        )
        self.assertGreater(len(reference.theory_energies), 17)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), len(reference.theory_energies))
        x = np.linspace(-radius, radius, 5001)
        expected = compound.num_open_channels * curve(x) / (2 * np.pi)
        np.testing.assert_allclose(reference.interpolator()(x), expected, rtol=2e-3)
        self.assertTrue(np.isnan(reference.interpolator()(np.array([2 * radius]))[0]))
        with tempfile.TemporaryDirectory() as root:
            reference.save(directory=root)
            loaded = WeisskopfReference.load(Path(root) / reference.to_path)
            assert_data_equal(self, reference, loaded)

    def test_refinement_limit_fails_before_sampling(self):
        compound = build_compound()
        calls = []
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            WeisskopfReference.compute(
                compound,
                initial_energies=np.linspace(-1, 1, 5),
                max_evaluations=9,
                solver=self.solver(lambda e: 0.1 + 0.8 * np.exp(-100 * e**2), calls),
            )
        self.assertEqual(len(calls), 9)

    def test_raw_widths_use_local_scale_and_track_undefined_poles(self):
        simulation = plot_data(compound=build_compound(), realizs=1)
        ensemble = simulation.compound.ensemble
        centers = np.array(
            [0.0, ensemble.spectral_radius * 0.3, ensemble.spectral_radius * 1.1]
        )
        widths = np.array([0.2, 0.4, 0.6])

        def scale(e):
            return 0.2 + 0.01 * e

        y, valid = local_widths(ensemble, centers, widths, scale=scale)
        data = simulation.widths
        data.add_histogram_contribution(y, excluded_count=int((~valid).sum()))
        expected = (
            widths[:2]
            * ensemble.dimension
            * ensemble.spectral_density.weight_pdf(centers[:2])
            / scale(centers[:2])
        )
        indices = np.searchsorted(data.bins, expected, side="right") - 1
        np.testing.assert_array_equal(
            data.counts, np.bincount(indices, minlength=data.num_bins)
        )
        self.assertEqual((data.eligible_count, data.excluded_count), (2, 1))

    def test_required_reference_precedes_sampling_and_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(
                WeisskopfReference,
                "compute",
                side_effect=AssertionError("early normalization"),
            ):
                run = saved(root)
            before = run.id
            with patch.object(
                WeisskopfReference, "compute", wraps=WeisskopfReference.compute
            ) as compute:
                key = api.attach(run, scale(run))
            self.assertEqual(compute.call_count, 1)
            self.assertNotEqual(before, key)
            self.assertEqual(api.load(before, store=root).id, before)
            self.assertEqual(api.load(key, store=root).parent_id, before)

    def test_saved_histogram_rejects_replaced_normalization(self):
        with tempfile.TemporaryDirectory() as root:
            run = saved(root)
            other = saved(root, compound=build_compound(seed=100))
            wrong = api.attach(other, scale(other))
            with self.assertRaisesRegex(ValueError, "Wrong saved"):
                api.histogram(
                    run, observable="widths", edges=[0, 1], opening=0, normalization=wrong
                )
            key = api.attach(run, scale(run))
            hist = api.histogram(
                run, observable="widths", edges=[0, 1], opening=0, normalization=key
            )
            child = api.attach(run, hist)
            self.assertEqual(api.load(child, store=root).details["reference_id"], key)
            payload = Path(root) / "objects" / key / "weisskopf.npy"
            self.assertTrue(payload.exists())
            payload.write_bytes(payload.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                api.load(child, store=root)
            self.assertEqual(api.load(run.id, store=root).id, run.id)
            with self.assertRaises(ValueError):
                api.histogram(
                    run, observable="widths", edges=[0, 1], opening=0, normalization=key
                )


class WidthPDFStatisticsTests(unittest.TestCase):
    def test_pdf_preserves_tail_and_ratio_covariance_and_merges(self):
        samples = (
            np.array([0.1, 0.2, 1.2, 12]),
            np.array([1.1]),
            np.array([]),
            np.array([0.1, 20]),
        )
        data = WidthHistogram.create_raw(support=(0, 2), num_bins=2)
        pieces = []
        for values in samples:
            data.add_histogram_contribution(values)
            piece = WidthHistogram.create_raw(support=(0, 2), num_bins=2)
            piece.add_histogram_contribution(values)
            pieces.append(piece)
        data.compute_statistics()
        counts = np.array([[2, 1], [0, 1], [0, 0], [1, 0]])
        totals = np.array([len(x) for x in samples])
        mean = counts.sum(axis=0) / totals.sum()
        error = (
            np.sqrt(4 / 3 * np.sum((counts - mean * totals[:, None]) ** 2, axis=0))
            / totals.sum()
        )
        np.testing.assert_allclose(data.histogram, mean)
        np.testing.assert_allclose(data.histogram_standard_error, error)
        self.assertEqual(data.overflow, 2)
        self.assertLess(float(data.histogram.sum()), 1)
        merged = pieces[0]
        for piece in pieces[1:]:
            merged.add_data_contribution(piece)
        merged.compute_statistics()
        for name in (
            "histogram",
            "histogram_standard_error",
            "realiz_feature_mean",
            "realiz_cross_products",
        ):
            np.testing.assert_allclose(
                getattr(data, name), getattr(merged, name), atol=1e-15
            )
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            assert_data_equal(self, data, Data.load(Path(root) / data.to_path))

    def test_one_realization_error_is_unavailable_and_atoms_are_counted(self):
        data = WidthHistogram.create_raw()
        data.add_histogram_contribution(np.array([0.0, 1.0, 20.0]), excluded_count=2)
        data.compute_statistics()
        self.assertTrue(np.isnan(data.histogram_standard_error).all())
        self.assertEqual(
            (data.zero_width_count, data.excluded_count, data.overflow), (1, 2, 1)
        )
        with self.assertRaises(ValueError):
            data.add_histogram_contribution(np.array([-0.1]))


class WidthReferenceTests(unittest.TestCase):
    def test_references_normalize_and_have_correct_shape_and_tail(self):
        for beta, channels in (
            (1, 1),
            (1, 2),
            (1, 5),
            (2, 1),
            (2, 3),
            (4, 2),
            (4, 4),
            (4, 8),
        ):
            with self.subTest(beta=beta, channels=channels):

                def ideal(y, beta=beta, channels=channels):
                    return float(
                        perfect_coupling_width_pdf(
                            np.array([y]), beta=beta, channels=channels
                        )[0]
                    )

                def pt(y, beta=beta, channels=channels):
                    return float(
                        porter_thomas_width_pdf(
                            np.array([y]), beta=beta, channels=channels
                        )[0]
                    )

                self.assertAlmostEqual(
                    quad(ideal, 0, np.inf, epsabs=2e-8)[0], 1, places=7
                )
                self.assertAlmostEqual(quad(pt, 0, np.inf)[0], 1, places=7)
                self.assertAlmostEqual(
                    quad(lambda y, pt=pt: y * pt(y), 0, np.inf)[0], 1, places=7
                )
                expected_variance = 1 / (channels if beta == 4 else beta * channels / 2)
                self.assertAlmostEqual(
                    quad(lambda y, pt=pt: (y - 1) ** 2 * pt(y), 0, np.inf)[0],
                    expected_variance,
                    places=7,
                )
                self.assertAlmostEqual(1e8 * ideal(1e4), 1, delta=3e-4)

    def test_gse_coefficients_match_explicit_two_and_four_channel_formulae(self):
        u = np.geomspace(0.01, 100, 61)
        h = np.exp(-u) * shichi(u)[0]
        hp = (1 - np.exp(-2 * u)) / (2 * u) - h
        rho2 = (1 - np.exp(-2 * u)) / (2 * u * u) - np.exp(-2 * u) / u - hp
        rho4 = (
            3 * (1 - np.exp(-2 * u)) / (2 * u * u)
            - 3 * np.exp(-2 * u) / u
            - 3 * np.exp(-2 * u)
            - h
            - u * hp
        )
        np.testing.assert_allclose(
            perfect_coupling_width_pdf(u, beta=4, channels=2), rho2, rtol=1e-8, atol=2e-12
        )
        np.testing.assert_allclose(
            perfect_coupling_width_pdf(u / 2, beta=4, channels=4),
            2 * rho4,
            rtol=1e-7,
            atol=2e-12,
        )

    def test_poisson_flag_and_gse_pairing(self):
        for flag, beta in (("GOE", 1), ("GUE", 2), ("GSE", 4)):
            compound = PoissonCompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=Poisson(seed=123, num_majoranas=8, eigvec_ensemble_flag=flag),
                couplings=0.5,
            )
            self.assertEqual(width_reference_parameters(compound), (beta, 4, None))
        compound = PoissonCompoundEnsemble(
            num_free_complex_fermions=1,
            ensemble=Poisson(seed=123, num_majoranas=6, eigvec_ensemble_flag="GSE"),
            couplings=0.5,
            symmetry_preserving_contacts=False,
        )
        unavailable_reason = width_reference_parameters(compound)[2]
        assert unavailable_reason is not None
        self.assertIn("Kramers", unavailable_reason)
        with self.assertRaises(ValueError):
            perfect_coupling_width_pdf(np.array([1.0]), beta=4, channels=3)


class ResonancePDFPlotTests(PlotTestCase):
    def test_width_display_limits_decimal_labels_and_origin_leave_data_intact(self):
        simulation = plot_data(compound=build_compound(), realizs=1)
        data = simulation.widths
        data.add_histogram_contribution(np.array([0.2, 1.0, 6.0, 12.0]))
        data.compute_statistics()
        histogram, bins = data.histogram.copy(), data.bins.copy()
        for limits in (None, (0.0, 3.0), (0.2, 3.3)):
            plot = WidthHistogramPlot(
                data=data,
                context=simulation.manifest,
                dpi=60,
                xlim=limits or (0.0, 5.0),
            )
            with tempfile.TemporaryDirectory() as root:
                plot.plot(root)
                self.assertTrue((Path(root) / f"{plot.file_name}.png").is_file())
            np.testing.assert_array_equal(plot.ax.get_xlim(), limits or (0.0, 5.0))
            if limits is None:
                self.assertEqual(
                    plot.axes.xtick_labels, tuple(f"${value:.1f}$" for value in range(6))
                )
            if plot.xlim[0] == 0:
                self.assertIn("$0.0$", plot.axes.xtick_labels)
            self.assertTrue(all("." in label for label in plot.axes.xtick_labels))
            zero = plot.axes.yticks.index(0.0)
            self.assertEqual(plot.axes.ytick_labels[zero], "")
            self.assertTrue(
                all("." in label for label in plot.axes.ytick_labels if label)
            )
            plot.fig.canvas.draw()
            np.testing.assert_array_equal(data.histogram, histogram)
            np.testing.assert_array_equal(data.bins, bins)

    def test_width_vertical_limits_ignore_peaks_outside_the_display(self):
        simulation = plot_data(compound=build_compound(), realizs=2)
        data = simulation.widths
        for _ in range(2):
            data.add_histogram_contribution(
                np.concatenate((np.array([1.0]), np.full(100, 8.0)))
            )
        data.compute_statistics()
        plot = WidthHistogramPlot(data=data, context=simulation.manifest)
        plot.set_derived_attributes()
        self.assertLess(plot.ylim[1], 2.0)
        self.assertGreater(data.histogram.max(), 10.0)

    def test_incompatible_gse_reference_is_marked_unavailable(self):
        compound = PoissonCompoundEnsemble(
            num_free_complex_fermions=1,
            ensemble=Poisson(seed=123, num_majoranas=6, eigvec_ensemble_flag="GSE"),
            couplings=0.5,
            symmetry_preserving_contacts=False,
        )
        simulation = plot_data(compound=compound, realizs=1)
        data = simulation.widths
        data.add_histogram_contribution(np.array([0.2, 1.0]))
        data.compute_statistics()
        plot = WidthHistogramPlot(data=data, context=simulation.manifest)
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        self.assertFalse(plot.ax.lines)
        self.assertTrue(any("unavailable" in text.get_text() for text in plot.ax.texts))

    def test_linear_width_pdf_and_center_only_histograms(self):
        simulation = plot_data(compound=build_compound(max_degree=1), realizs=3)
        simulation.widths.add_histogram_contribution(np.array([0.2, 0.9, 2.0]))
        simulation.widths.compute_statistics()
        for show in (True, False):
            plot = WidthHistogramPlot(
                data=simulation.widths,
                context=simulation.manifest,
                show_uncertainty=show,
            )
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            self.assertEqual(plot.ax.get_xscale(), "linear")
            self.assertEqual(plot.ax.get_yscale(), "linear")
            self.assertEqual(len(plot.ax.lines), 2)
            heights: list[float] = []
            for bar in plot.ax.patches:
                assert isinstance(bar, Rectangle)
                heights.append(bar.get_height())
            np.testing.assert_allclose(heights, plot.data.histogram)
            for unfolding in ("raw", "weight", "variate"):
                cls = (
                    ResonanceHistogramPlot
                    if unfolding == "raw"
                    else UnfoldedResonanceHistogramPlot
                )
                data = (
                    simulation.centers
                    if unfolding == "raw"
                    else ResonanceHistogram.create_unfolded(
                        file_name="centers",
                        dimension=2,
                        unfolding=unfolding,
                        polynomial_degree=1 if unfolding == "variate" else None,
                    )
                )
                data.add_histogram_contribution(np.array([-0.2, 0.4]))
                data.compute_statistics()
                plot = cls(
                    data=data,
                    context=simulation.manifest,
                    show_uncertainty=show,
                )
                with patch.object(Plot, "finish_plot"):
                    plot.plot("unused")
                self.assertTrue(
                    all(
                        "open-system spectrum" not in label
                        for label in plot.legend.labels
                    )
                )
                self.assertFalse(plot.ax.collections)
                self.assertFalse(hasattr(plot.data, "open_spectrum"))
