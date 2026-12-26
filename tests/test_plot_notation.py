"""Presentation contracts and independent checks of delay-mean uncertainty."""

import tempfile
import unittest
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt

from rmtpy import api
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.naming import format_fixed_decimal, format_number
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.wigner_time_delay import WignerTimeDelayPlot
from tests import delay_views as delay
from tests.support import PlotTestCase
from tests.test_partial_widths_statistics import estimate, width_plan


class DelayMeanErrorTests(unittest.TestCase):
    def test_accepted_samples_include_tails_and_merge_with_unequal_counts(self):
        data = delay.distribution([[0.2, 0.0, np.nan], [4.0, 8.0, 1000.0]])
        self.assertAlmostEqual(data["mean"].item(), 1012.2 / 5)
        self.assertAlmostEqual(data["mean_se"].item(), abs(0.1 - 1012.0 / 3) / 2)
        np.testing.assert_array_equal(data["counts"].ravel(), [2, 2, 0, 1])
        self.assertEqual(data["draw_retained"].sum(), 5)

    def test_centered_moment_handles_large_offsets_and_singletons(self):
        for values in (
            1.0e8 + np.array([-2.0, 0.0, 3.0, 7.0, 12.0]),
            np.array([1.0e8, 1.0e8 + 16, 1.0e8 + 48], np.float32),
        ):
            expected = np.std(values.astype(float), ddof=1) / np.sqrt(values.size)
            self.assertAlmostEqual(delay.distribution(values)["mean_se"].item(), expected)
            self.assertTrue(np.isnan(delay.distribution([values])["mean_se"].item()))
        self.assertEqual(delay.distribution([2.0, 2.0])["mean_se"].item(), 0.0)

    def test_save_load_restore_and_strict_rejection_of_legacy_archives(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            hist = delay.estimate(run)
            restored = delay.reopen(run, hist)
            for name, array in hist.values.items():
                np.testing.assert_array_equal(restored.values[name], array)
            np.savez(
                run.store / "objects" / restored.id / "old.npz",
                counts=hist.values["counts"],
            )
            with self.assertRaises(ValueError):
                api.load(restored.id, store=root)


class PlotNotationTests(PlotTestCase):
    def test_compact_ensemble_and_compound_names_use_physical_channel_count(self):
        for source in (GOE, GUE, GSE, Poisson, BdGC, BdGD):
            ensemble = source(num_majoranas=8)
            self.assertNotIn("N_", ensemble.latex_name)
            self.assertIn("8", ensemble.latex_name)
        for parity, sign in ((True, "+"), (False, "-")):
            ensemble = SYK(num_majoranas=16, q=4, is_even_parity=parity)
            self.assertEqual(ensemble.to_latex, rf"$\mathrm{{SYK}}^{{{sign}}}_{{4}}(16)$")
        for spc in (True, False):
            compound = SYKCompoundEnsemble(
                ensemble=SYK(num_majoranas=24, q=4),
                num_free_complex_fermions=2,
                symmetry_preserving_contacts=spc,
            )
            self.assertEqual(compound.num_open_channels, 66)
            self.assertIn("; 66, 0.00]", compound.to_latex)
            self.assertEqual("SPC" in compound.to_latex, not spc)
            self.assertIn(r"; 66, \lambda]", compound.format_latex(coupling_sweep=True))
        explicit = CompoundEnsemble(ensemble=GUE(num_majoranas=8), num_open_channels=3)
        self.assertIn("; 3, 0.00]", explicit.to_latex)
        closed = attrs.evolve(explicit, couplings=np.zeros(3))
        self.assertIn(r"; 3, -\infty]", closed.to_latex)
        self.assertEqual(format_fixed_decimal(-0.00001), "0.00")
        self.assertEqual(format_fixed_decimal(1.2), "1.20")

    def test_density_defaults_labels_and_expansion_across_ensembles(self):
        from tests.resonance_support import plot_data

        for ensemble, label in (
            (GOE(seed=123, num_majoranas=8, max_spectral_polynomial_degree=0), "SC"),
            (GUE(seed=123, num_majoranas=8, max_spectral_polynomial_degree=0), "SC"),
            (GSE(seed=123, num_majoranas=8, max_spectral_polynomial_degree=0), "SC"),
            (
                Poisson(seed=123, num_majoranas=8, max_spectral_polynomial_degree=0),
                "unif",
            ),
            (SYK(seed=123, num_majoranas=8, q=2, max_spectral_polynomial_degree=0), "QH"),
            (SYK(seed=123, num_majoranas=8, q=4, max_spectral_polynomial_degree=0), "QH"),
        ):
            with tempfile.TemporaryDirectory() as root:
                spec = api.plan(
                    ensemble,
                    "spectra",
                    sequence=ensemble.sequence,
                    measurements=dict(fields=("energies",), coordinate="raw"),
                )
                run = api.save(
                    api.sample(spec, indices=range(1, 18), workers=1), store=root
                )
                edges = np.linspace(*ensemble.spectral_density.plot_range, 9)
                histogram = api.histogram(run, edges=edges)
                profile = api.coefficient_statistics(run, degree=0, grid=edges)
                np.testing.assert_allclose(
                    profile.reference, ensemble.spectral_density.weight_pdf(edges)
                )
            compound: CompoundEnsemble
            if isinstance(ensemble, Poisson):
                compound = PoissonCompoundEnsemble(ensemble=ensemble, num_open_channels=2)
            elif isinstance(ensemble, SYK):
                compound = SYKCompoundEnsemble(ensemble=ensemble, num_open_channels=2)
            else:
                compound = CompoundEnsemble(ensemble=ensemble, num_open_channels=2)
            resonance = plot_data(compound=compound)
            for resonant in (False, True):
                for peak, custom in ((0.0, False), (8.0, False), (8.0, True)):
                    with self.subTest(
                        ensemble=ensemble.latex_name,
                        resonant=resonant,
                        peak=peak,
                        custom=custom,
                    ):
                        scale = np.pi * ensemble.spectral_radius
                        limits = (0.0, 2.5) if custom else (0.0, 3.25)
                        plot: ResonanceHistogramPlot
                        if resonant:
                            data = resonance.centers
                            data.histogram[:] = peak / scale
                            plot = ResonanceHistogramPlot(
                                data=data, context=resonance.compound, ylim=limits
                            )
                        else:
                            _, ax = plt.subplots()
                            if custom:
                                ax.set_ylim(0, limits[-1] / scale)
                            displayed = histogram.density.copy()
                            displayed[:] = peak / scale
                            from dataclasses import replace

                            step = replace(histogram, density=displayed).plot(ax)
                            np.testing.assert_array_equal(
                                step.get_data().values, displayed
                            )
                            if custom:
                                self.assertAlmostEqual(ax.get_ylim()[1] * scale, 2.5)
                            else:
                                self.assertGreaterEqual(
                                    ax.get_ylim()[1] * scale, max(3.25, peak) - 1e-12
                                )
                            plt.close(ax.figure)
                            continue
                        plot.set_derived_attributes()
                        upper = plot.ylim[1] * scale
                        if custom:
                            self.assertAlmostEqual(upper, 2.5)
                        elif peak:
                            self.assertGreaterEqual(upper, peak)
                        elif upper > 3.25 + 1e-10:
                            energies = np.linspace(
                                *ensemble.spectral_density.plot_range, 1000
                            )
                            self.assertGreater(
                                float(
                                    np.max(ensemble.spectral_density.weight_pdf(energies))
                                )
                                * scale,
                                3.25,
                            )
                        else:
                            self.assertAlmostEqual(upper, 3.25)
                            self.assertEqual(
                                plot.axes.ytick_labels,
                                ("$0.0$", "$1.0$", "$2.0$", "$3.0$"),
                            )
                        self.assertEqual(
                            plot.legend.labels[1], rf"$\rho_{{\mathrm{{{label}}}}}(E)$"
                        )
                        self.assertEqual(plot.legend.labels[0], "MC")
                        self.assertIn(plot.simulation_statement(), plot.axes.title)

    def test_indexed_width_axes_are_dimensionless_with_decade_labels(self):
        with tempfile.TemporaryDirectory() as root:
            run = api.save(
                api.sample(width_plan(), indices=range(1, 19), workers=1), store=root
            )
            for channel, symbol in ((1, r"\Gamma_{0,1}"), ("total", r"\Gamma_{0}")):
                view = estimate(
                    run, state=0, channel=channel, edges=np.geomspace(0.005, 25.0, 61)
                )
                figure, axes = plt.subplots()
                api.plot(view, predictions=(), axes=axes, quantity="log_density")
                figure.canvas.draw()
                self.assertIn(f"${symbol}$ PDF", axes.get_title())
                self.assertEqual(axes.get_xlabel(), rf"${symbol}/\overline{{{symbol}}}$")
                self.assertEqual(
                    axes.get_ylabel(),
                    rf"$\overline{{{symbol}}}\,\widehat{{f}}_{{{symbol}}}$",
                )
                for axis in (axes.xaxis, axes.yaxis):
                    self.assertEqual(axis.get_scale(), "log")
                    self.assertIn(
                        "$10^{0}$", [t.get_text() for t in axis.get_ticklabels()]
                    )
                self.assertIn("$10^{+1}$", [t.get_text() for t in axes.get_yticklabels()])
                self.assertNotIn(r"\log", axes.get_xlabel() + axes.get_ylabel())
                plt.close(figure)

    def test_delay_mean_legends_scale_errors_and_use_result_couplings(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, multipliers=(1.0, 2.0))
            for coord in ("raw", "ensemble"):
                result = delay.estimate(run, coordinate=coord)
                for i, m in enumerate(run.plan.multipliers):
                    fig = delay.figure(result, strength=i, scale=8.0)
                    top = fig.axes[0]
                    self.assertIn(f"m = {m:g}", top.get_title())
                    mean, se = (
                        format_number(result.values[key][i, 0] / 8)
                        for key in ("mean", "mean_se")
                    )
                    self.assertIn(rf"= {mean} \pm {se}$", top.lines[-1].get_label())
                    self.assertIn(
                        top.lines[-1].get_label(),
                        [text.get_text() for text in top.get_legend().get_texts()],
                    )
                    plt.close(fig)

    def test_wigner_reference_has_a_distinct_color(self):
        from tests.resonance_support import plot_data

        simulation = plot_data()
        plot = WignerTimeDelayPlot(data=simulation.delay, context=simulation.compound)
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        self.assertEqual(plot.ax.lines[0].get_color(), "#0072B2")
        plt.close(plot.fig)

    def test_scattering_observables_use_center_energy_and_semicolon_arguments(self):
        from rmtpy import api
        from tests.scattering_support import measured

        run = measured(center=0.126, loss=0.2)
        for quantity in ("normal", "intensity", "residual"):
            fig, ax = plt.subplots()
            api.plot(
                run,
                axes=ax,
                predictions=(),
                quantity=quantity,
                component="imag" if quantity == "normal" else "real",
            )
            self.assertIn("0.126", ax.get_title())
            self.assertIn("(0, 1); (1, 2)", ax.get_ylabel())
            self.assertTrue(ax.get_legend().get_texts())
            plt.close(fig)
