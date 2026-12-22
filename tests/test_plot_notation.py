"""Presentation contracts and independent checks of delay-mean uncertainty."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt

from rmtpy import api
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.naming import format_fixed_decimal
from rmtpy.simulations import ResonanceStatisticsSimulation
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.partial_widths_statistics.partial_width_histogram import (
    PartialWidthHistogram,
    PartialWidthHistogramPlot,
)
from rmtpy.simulations.partial_widths_statistics.total_width_histogram import (
    TotalWidthHistogram,
    TotalWidthHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.wigner_time_delay import WignerTimeDelayPlot
from rmtpy.simulations.scattering_correlations.scattering_correlations import (
    ScatteringCorrelationsPlot,
)
from rmtpy.simulations.scattering_correlations.scattering_fluctuations import (
    ScatteringFluctuationsPlot,
)
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogram,
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from tests.scattering_support import build_scattering_simulation, mock_references
from tests.support import PlotTestCase, build_simulation


def delay_histogram() -> TimeDelayHistogram:
    return TimeDelayHistogram(
        support=(0.0, 2.0),
        log_base=10.0,
        num_bins=4,
        scale=1.0,
        energy=0.0,
        energy_index=0,
    )


class DelayMeanErrorTests(unittest.TestCase):
    def test_accepted_samples_include_tails_and_merge_with_unequal_counts(self):
        groups = (np.array([-2.0, 0.0]), np.array([4.0, 8.0, 1000.0]))
        first, second = delay_histogram(), delay_histogram()
        self.assertIsNone(first.mean_time_delay_standard_error)
        first.add_histogram_contribution(groups[0])
        second.add_histogram_contribution(groups[1], rejected_count=7)
        first.add_data_contribution(second)
        first.add_histogram_contribution(np.empty(0), rejected_count=2)
        values = np.concatenate(groups)
        assert first.mean_time_delay is not None
        assert first.mean_time_delay_standard_error is not None
        self.assertAlmostEqual(first.mean_time_delay, float(np.mean(values)))
        self.assertAlmostEqual(
            first.mean_time_delay_standard_error,
            float(np.std(values, ddof=1) / np.sqrt(values.size)),
        )
        self.assertAlmostEqual(
            first.time_delay_m2, float(np.sum((values - values.mean()) ** 2))
        )
        first.compute_statistics()
        first.reset_statistics()
        first._validate_accumulators()
        self.assertEqual(first.sample_count - first.rejected_count, 5)
        self.assertEqual((first.underflow, first.overflow), (2, 1))

    def test_centered_moment_handles_large_offsets_and_singletons(self):
        values = 1e8 + np.array([-2.0, 0.0, 3.0, 7.0, 12.0])
        individual, batch = delay_histogram(), delay_histogram()
        for value in values:
            individual.add_histogram_contribution(np.array([value]))
        batch.add_histogram_contribution(values)
        expected = float(np.std(values, ddof=1) / np.sqrt(values.size))
        assert individual.mean_time_delay_standard_error is not None
        assert batch.mean_time_delay_standard_error is not None
        self.assertAlmostEqual(individual.mean_time_delay_standard_error, expected)
        self.assertAlmostEqual(batch.mean_time_delay_standard_error, expected)
        rounded = np.array([1e8, 1e8 + 16, 1e8 + 48], dtype=np.float32)
        single_precision = delay_histogram()
        single_precision.add_histogram_contribution(rounded)
        assert single_precision.mean_time_delay_standard_error is not None
        self.assertAlmostEqual(
            single_precision.mean_time_delay_standard_error,
            float(np.std(rounded.astype(np.float64), ddof=1) / np.sqrt(rounded.size)),
        )
        singleton = delay_histogram()
        singleton.add_histogram_contribution(np.array([2.0]))
        self.assertIsNone(singleton.mean_time_delay_standard_error)
        singleton.add_histogram_contribution(np.array([2.0]))
        self.assertEqual(singleton.mean_time_delay_standard_error, 0.0)

    def test_save_load_restore_and_strict_rejection_of_legacy_archives(self):
        data = delay_histogram()
        data.add_histogram_contribution(np.array([1.0, 3.0, 1000.0]))
        data.compute_statistics()
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            path = Path(root) / data.to_path
            loaded = TimeDelayHistogram.load(path)
            restored = delay_histogram()
            restored.restore(loaded)
            self.assertEqual(restored.time_delay_m2, data.time_delay_m2)
            self.assertEqual(
                restored.mean_time_delay_standard_error,
                data.mean_time_delay_standard_error,
            )
            with np.load(path, allow_pickle=False) as archive:
                payload = {
                    name: archive[name]
                    for name in archive.files
                    if name != "time_delay_m2"
                }
            np.savez_compressed(path, **payload)
            with self.assertRaisesRegex(ValueError, "rerun the simulation"):
                Data.load(path)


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
        baseline = build_simulation("resonance", max_degree=0)
        assert isinstance(baseline, ResonanceStatisticsSimulation)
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
            resonance = attrs.evolve(baseline, compound=compound)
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
                            data = resonance.raw_buffers.resonance_centers
                            data.histogram[:] = peak / scale
                            plot = ResonanceHistogramPlot(
                                data=data, context=resonance.manifest, ylim=limits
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
        simulation = build_simulation("widths", max_degree=0)
        for plot, symbol in (
            (
                PartialWidthHistogramPlot(
                    data=PartialWidthHistogram.create(state_index=0, channel_index=1),
                    context=simulation.manifest,
                ),
                r"\Gamma_{01}",
            ),
            (
                TotalWidthHistogramPlot(
                    data=TotalWidthHistogram.create(state_index=0),
                    context=simulation.manifest,
                ),
                r"\Gamma_{0}",
            ),
        ):
            plot.set_derived_attributes()
            self.assertIn(f"${symbol}$ PDF: $S", plot.axes.title)
            self.assertEqual(plot.axes.xlabel, rf"${symbol}/\overline{{{symbol}}}$")
            self.assertEqual(
                plot.axes.ylabel, rf"$\overline{{{symbol}}}\,\widehat{{f}}_{{{symbol}}}$"
            )
            self.assertIn("$10^{0}$", plot.axes.xtick_labels)
            self.assertIn("$10^{0}$", plot.axes.ytick_labels)
            self.assertIn("$10^{+1}$", plot.axes.ytick_labels)
            self.assertNotIn(r"\log", plot.axes.xlabel + plot.axes.ylabel)

    def test_delay_mean_legends_scale_errors_and_use_result_couplings(self):
        simulation = build_simulation(
            "delays", max_degree=0, coupling_multipliers=(0.1, 1.0, 10.0)
        )
        for data in simulation:
            assert isinstance(data, TimeDelayHistogram)
            values = data.scale * np.array([1.15, 3.15])
            data.add_histogram_contribution(values)
            cls = (
                TimeDelayHistogramPlot
                if data.unfolding == "raw"
                else UnfoldedTimeDelayHistogramPlot
            )
            plot = cls(data=data, context=simulation.manifest, show_uncertainty=False)
            plot.set_derived_attributes()
            self.assertEqual(plot.legend.labels[0], "MC")
            self.assertIn(f", {plot.compound.coupling_alpha:.2f}]", plot.axes.title)
            symbol = "t" if data.unfolding == "raw" else r"\tau"
            self.assertIn(rf"\overline{{{symbol}}} / {symbol}_0", plot.legend.labels[-1])
            expected_values = (
                r"0.26875 \pm 0.12500" if data.unfolding == "raw" else r"2.15 \pm 1.00"
            )
            self.assertIn(rf"= {expected_values}$", plot.legend.labels[-1])
            self.assertEqual(plot.monte_carlo_label("custom samples"), "custom samples")

    def test_wigner_reference_has_a_distinct_color(self):
        simulation = build_simulation("resonance", max_degree=0)
        assert isinstance(simulation, ResonanceStatisticsSimulation)
        plot = WignerTimeDelayPlot(
            data=simulation.raw_buffers.wigner_time_delay, context=simulation.manifest
        )
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        self.assertEqual(plot.ax.lines[0].get_color(), "#0072B2")
        plt.close(plot.fig)

    def test_scattering_observables_use_center_energy_and_semicolon_arguments(self):
        simulation = attrs.evolve(
            build_scattering_simulation(),
            center_energy=0.126,
            absorption=0.2,
            inelastic_indices=((0, 1),),
        )
        with mock_references():
            simulation.execute()
        data = simulation.results[1.0].data
        for plot, label in (
            (
                ScatteringCorrelationsPlot(
                    data=data, context=simulation.manifest, part="imag"
                ),
                r"$-\Lambda\,\operatorname{Im}\,C_{00;00}(\varepsilon)$",
            ),
            (
                ScatteringFluctuationsPlot(
                    data=data, context=simulation.manifest, observable="cross_section"
                ),
                r"$\Lambda^2\,C_\sigma(\varepsilon)$",
            ),
            (
                ScatteringFluctuationsPlot(
                    data=data, context=simulation.manifest, observable="non_gaussian"
                ),
                r"$\Lambda^2\,\delta_4(\varepsilon)$",
            ),
        ):
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            self.assertEqual(plot.axes.ylabel, label)
            self.assertIn("$E = 0.13$", plot.axes.title.split(": $S")[0])
            self.assertIn(r"\gamma=0.2", plot.axes.title.split(": $S")[0])
            self.assertEqual(plot.legend.labels[0], plot.monte_carlo_label())
            self.assertIn(plot.simulation_statement(), plot.axes.title)
            plt.close(plot.fig)
