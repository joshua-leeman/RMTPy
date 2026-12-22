"""Weisskopf references use physical time and follow each delay unfolding."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt

from rmtpy import api
from rmtpy.simulations import Simulation
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.time_delay_statistics import TimeDelayStatisticsSimulation
from rmtpy.simulations.time_delay_statistics.spectral_form_factors_overlay import (
    SpectralFormFactorsOverlay,
)
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogram,
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from rmtpy.simulations.unfolding import unfold_time_delays
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    build_compound,
    no_sampling,
)

THEORY = (
    "rmtpy.simulations.time_delay_statistics.time_delay_statistics_simulation."
    "predict_transmission"
)


def saved_overlay(root, ensemble):
    plan = api.plan(
        ensemble,
        "spectra",
        sequence=api.Sequence(101),
        measurements={"fields": ("energies",), "coordinate": "raw"},
    )
    run = api.save(api.sample(plan, indices=range(1, 33), workers=1), store=root)
    ids = []
    variants = [{"coordinate": "raw"}, {"coordinate": "ensemble"}]
    variants.extend(
        {"coordinate": "fit", "degree": degree}
        for degree in range(1, ensemble.max_spectral_polynomial_degree + 1)
    )
    for variant in variants:
        power = api.estimate(
            run,
            statistic={
                "kind": "power",
                "times": np.geomspace(0.01, 100, 21),
                "window": None,
                **variant,
            },
            uncertainty="delete_draw",
        )
        ids.append(api.attach(run, power))
    with no_sampling():
        return SpectralFormFactorsOverlay.open(
            store=root, estimates=ids, ensemble=ensemble
        )


class WeisskopfReferenceTests(unittest.TestCase):
    def test_physical_units_all_channels_sorted_energies_and_effective_couplings(self):
        compound = build_compound()
        simulation = TimeDelayStatisticsSimulation(
            compound=compound,
            energies=[0.2, -0.1, 0.0],
            realizs=2,
            coupling_multipliers=(0.5, 2.0),
        )
        sequence = deepcopy(compound.ensemble.sequence)

        def predict(*, energies, compound, reference_model):
            self.assertEqual(reference_model, "ensemble")
            np.testing.assert_array_equal(energies, [-0.1, 0.0, 0.2])
            return SimpleNamespace(
                transmission_coefficients=np.array(
                    [
                        0.1 * amplitude + 0.01 * energies
                        for amplitude in compound.couplings
                    ]
                )
            )

        with no_sampling(), patch(THEORY, side_effect=predict) as solve:
            references = simulation._weisskopf_times
            self.assertIs(simulation._weisskopf_times, references)
            self.assertEqual(solve.call_count, 2)
        for multiplier, call in zip((0.5, 2.0), solve.call_args_list, strict=True):
            np.testing.assert_array_equal(
                call.kwargs["compound"].couplings, multiplier * compound.couplings
            )
            total_transmission = (
                0.1 * multiplier * compound.couplings.sum() + 0.02 * simulation.energies
            )
            expected = (
                2
                * np.pi
                * compound.ensemble.dimension
                * compound.ensemble.spectral_density.weight_pdf(simulation.energies)
                / total_transmission
            )
            np.testing.assert_allclose(references[multiplier], expected)
            self.assertFalse(references[multiplier].flags.writeable)
        self.assertEqual(compound.ensemble.sequence, sequence)

    def test_unavailable_references_and_singleton_energy(self):
        compound = build_compound()
        radius = compound.ensemble.spectral_radius
        simulation = TimeDelayStatisticsSimulation(
            compound=compound,
            energies=[2 * radius, 0.0, -2 * radius],
            realizs=1,
            coupling_multipliers=(1.0,),
        )
        with patch(
            THEORY,
            return_value=SimpleNamespace(
                transmission_coefficients=np.array([[0.3, 0.3, 0.3], [0.7, 0.7, 0.7]])
            ),
        ) as solve:
            times = simulation._weisskopf_times[1.0]
        np.testing.assert_array_equal(
            solve.call_args.kwargs["energies"], [-2 * radius, 0.0, 2 * radius]
        )
        self.assertTrue(np.isnan(times[[0, 2]]).all())
        self.assertGreater(times[1], 0.0)

        for total in (0.0, -1.0, np.nan, np.inf):
            run = TimeDelayStatisticsSimulation(
                compound=compound, energies=[0.0], realizs=1, coupling_multipliers=(1.0,)
            )
            with (
                self.subTest(total=total),
                patch(
                    THEORY,
                    return_value=SimpleNamespace(
                        transmission_coefficients=np.full((2, 1), total / 2)
                    ),
                ),
            ):
                self.assertTrue(np.isnan(run._weisskopf_times[1.0][0]))

        for closed, energies in ((True, [0.0]), (False, [2 * radius])):
            run = TimeDelayStatisticsSimulation(
                compound=attrs.evolve(compound, couplings=np.zeros(2))
                if closed
                else compound,
                energies=energies,
                realizs=1,
                coupling_multipliers=(1.0,),
            )
            with (
                self.subTest(closed=closed),
                patch(
                    THEORY,
                    return_value=SimpleNamespace(
                        transmission_coefficients=np.full((2, len(energies)), 0.5)
                    ),
                ) as solve,
            ):
                self.assertTrue(np.isnan(run._weisskopf_times[1.0]).all())
                if closed:
                    solve.assert_not_called()
                else:
                    solve.assert_called_once()
                    self.assertTrue(
                        np.isfinite(run._transmission_coefficients[1.0]).all()
                    )

    def test_unfold_each_realization_before_averaging_and_reject_invalid_cdfs(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(max_degree=1),
            energies=[0.2, -0.3],
            realizs=3,
            coupling_multipliers=(1.0,),
        )
        result = simulation.results[1.0]
        delays = np.array([[2.0, 4.0], [3.0, 6.0]])

        def cdf_a(values):
            return 0.5 + values + 5 * values**3

        def cdf_b(values):
            return 0.5 + 2 * values + 10 * values**3

        def invalid_cdf(values):
            return -values

        with patch(
            THEORY,
            return_value=SimpleNamespace(transmission_coefficients=np.ones((2, 2))),
        ) as solve:
            for cdf in (cdf_a, cdf_b, invalid_cdf):
                simulation._accumulate_time_delays(
                    delays,
                    result,
                    cdfs=(cdf,),
                    eigenvectors=np.broadcast_to(np.eye(2), (2, 2, 2)),
                )
            solve.assert_called_once()

        for index, energy in enumerate(simulation.energies):
            raw = result.raw_buffers.time_delays[index]
            raw_time = simulation._weisskopf_times[1.0][index]
            self.assertAlmostEqual(raw.weisskopf_time, raw_time)
            self.assertEqual(raw.weisskopf_time_count, 3)
            weight = result.wgt_unfolded_buffers.time_delays[index]
            expected_weight = unfold_time_delays(
                np.array([raw_time]),
                energy=float(energy),
                cdf=simulation.compound.ensemble.spectral_density.weight_cdf,
                dimension=simulation.compound.ensemble.dimension,
            )[0]
            self.assertAlmostEqual(weight.weisskopf_time, expected_weight)
            variate = result.var_unfolded_buffers[0].time_delays[index]
            assert variate.weisskopf_time is not None
            transformed = [
                unfold_time_delays(
                    np.array([raw_time]),
                    energy=float(energy),
                    cdf=cdf,
                    dimension=simulation.compound.ensemble.dimension,
                )[0]
                for cdf in (cdf_a, cdf_b)
            ]
            self.assertAlmostEqual(variate.weisskopf_time, float(np.mean(transformed)))
            self.assertEqual(variate.weisskopf_time_count, 2)
            self.assertEqual(variate.rejected_count, 2)
            # Transforming with the mean fitted CDF would give a different marker.
            self.assertNotAlmostEqual(
                variate.weisskopf_time, float(1 / np.mean(np.reciprocal(transformed)))
            )
        for data in simulation:
            self.assertEqual(data.realizs, 3)
            self.assertEqual(data.sample_count, 6)
            data._validate_accumulators()

    def test_saved_unequal_runs_pool_references_without_theory_or_sampling(self):
        sources = []
        with tempfile.TemporaryDirectory() as root:
            for index, realizs in enumerate((1, 3)):
                simulation = TimeDelayStatisticsSimulation(
                    compound=build_compound(max_degree=1, seed=101 + index),
                    energies=[0.2, -0.1],
                    realizs=realizs,
                    coupling_multipliers=(0.5, 1.0),
                )
                simulation.execute()
                directory = simulation.save(Path(root) / f"job_{index}_outputs")
                with (
                    no_sampling(),
                    patch(THEORY, side_effect=AssertionError("Theory solve")),
                ):
                    restored = TimeDelayStatisticsSimulation.load(directory)
                for original, loaded in zip(simulation, restored, strict=True):
                    assert_data_equal(self, original, loaded)
                sources.append(simulation)
            with no_sampling(), patch(THEORY, side_effect=AssertionError("Theory solve")):
                pooled = TimeDelayStatisticsSimulation.aggregate(root)
                saved = pooled.save(Path(root) / "pooled")
                restored = Simulation.load(saved)
            for first, second, actual, loaded in zip(
                *sources, pooled, restored, strict=True
            ):
                total = first.weisskopf_time_sum + second.weisskopf_time_sum
                count = first.weisskopf_time_count + second.weisskopf_time_count
                self.assertAlmostEqual(actual.weisskopf_time_sum, total)
                self.assertEqual(actual.weisskopf_time_count, count)
                self.assertEqual(actual.weisskopf_time, total / count if count else None)
                delay_sum = first.time_delay_sum + second.time_delay_sum
                accepted = (
                    first.sample_count
                    - first.rejected_count
                    + second.sample_count
                    - second.rejected_count
                )
                self.assertAlmostEqual(actual.time_delay_sum, delay_sum)
                self.assertEqual(
                    actual.mean_time_delay, delay_sum / accepted if accepted else None
                )
                assert_data_equal(self, actual, loaded)


class WeisskopfHistogramTests(unittest.TestCase):
    def test_invalid_and_out_of_range_markers_and_weighted_merge(self):
        def histogram():
            return TimeDelayHistogram(
                support=(0.0, 2.0),
                log_base=10.0,
                num_bins=2,
                scale=1.0,
                energy=0.0,
                energy_index=0,
            )

        first, second = histogram(), histogram()
        first.add_histogram_contribution(np.array([5.0]), weisskopf_time=0.25)
        for reference in (1000.0, 2000.0, np.nan, np.inf, 0.0, -1.0, None):
            second.add_histogram_contribution(np.array([5.0]), weisskopf_time=reference)
        first.add_data_contribution(second)
        self.assertEqual(first.weisskopf_time_count, 3)
        assert first.weisskopf_time is not None
        self.assertAlmostEqual(first.weisskopf_time, 3000.25 / 3)
        first._validate_accumulators()
        first.compute_statistics()
        first.reset_statistics()
        assert first.weisskopf_time is not None
        self.assertAlmostEqual(first.weisskopf_time, 3000.25 / 3)

        for total, count in ((1.0, 0), (0.0, 1), (2.0, True), (1.0, 9)):
            with self.subTest(total=total, count=count), self.assertRaises(ValueError):
                attrs.evolve(first, weisskopf_time_sum=total, weisskopf_time_count=count)


class WeisskopfPlotTests(PlotTestCase):
    def test_all_variants_draw_on_foreground_axis_in_histogram_coordinates(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(max_degree=1),
            energies=[0.0],
            realizs=1,
            coupling_multipliers=(1.0,),
        )
        with tempfile.TemporaryDirectory() as root:
            overlay = saved_overlay(root, simulation.compound.ensemble)
        for data in simulation:
            reference = 3 * data.scale
            normalized = "0.75" if data.unfolding == "raw" else "3"
            symbol = "t" if data.unfolding == "raw" else r"\tau"
            reference_label = (
                rf"${symbol}_{{\mathrm{{W}}}} / {symbol}_0 = {normalized}$"
                if data.quantity == "collision"
                else rf"${symbol}_{{\mathrm{{H}}}} / \Lambda$"
            )
            mean_label = (
                rf"$\overline{{{symbol}}} / {symbol}_0 = {normalized} \pm \mathrm{{N/A}}$"
            )
            data.add_histogram_contribution(
                np.array([reference]),
                weisskopf_time=reference,
                proper_reference_time=reference,
            )
            data.compute_statistics()
            for selected_overlay in (None, overlay):
                with self.subTest(
                    unfolding=data.unfolding, overlay=selected_overlay is not None
                ):
                    plot_type = (
                        TimeDelayHistogramPlot
                        if data.unfolding == "raw"
                        else UnfoldedTimeDelayHistogramPlot
                    )
                    plot = plot_type(
                        data=data,
                        context=simulation.manifest,
                        spectral_form_factors=selected_overlay,
                    )
                    with (
                        no_sampling(),
                        patch(THEORY, side_effect=AssertionError("Theory solve")),
                        patch.object(Plot, "finish_plot"),
                    ):
                        plot.plot(Path("unused"))
                        first_labels = plot.legend.labels
                        plt.close(plot.fig)
                        plot.plot(Path("unused"))
                        self.assertEqual(plot.legend.labels, first_labels)
                    axis = (
                        plot.ax
                        if selected_overlay is None or data.log_base is None
                        else plot.form_factors_ax
                    )
                    markers = [
                        line for line in axis.lines if line.get_label() == reference_label
                    ]
                    self.assertEqual(len(markers), 1)
                    marker = markers[0]
                    np.testing.assert_allclose(
                        np.asarray(marker.get_xdata()), [reference, reference]
                    )
                    np.testing.assert_allclose(np.asarray(marker.get_ydata()), [0.0, 1.0])
                    self.assertEqual(marker.get_linestyle(), "--")
                    self.assertEqual(marker.get_color(), "Black")
                    self.assertEqual(marker.get_linewidth(), 1.8)
                    self.assertEqual(marker.get_zorder(), 10)
                    means = [
                        line for line in axis.lines if line.get_label() == mean_label
                    ]
                    self.assertEqual(len(means), 1)
                    mean = means[0]
                    # These samples deliberately make both reference positions coincide.
                    np.testing.assert_allclose(
                        np.asarray(mean.get_xdata()), [reference, reference]
                    )
                    np.testing.assert_allclose(np.asarray(mean.get_ydata()), [0.0, 1.0])
                    self.assertEqual(
                        mean.get_color(),
                        "#007A5E" if data.quantity == "collision" else "#CC79A7",
                    )
                    self.assertEqual(mean.get_linestyle(), "-")
                    self.assertEqual(mean.get_linewidth(), 1.8)
                    self.assertEqual(mean.get_zorder(), 11)
                    self.assertIs(axis.lines[-1], mean)
                    self.assertTrue(
                        all(
                            line.get_zorder() < 10
                            for line in axis.lines
                            if line is not marker and line is not mean
                        )
                    )
                    self.assertEqual(plot.legend.labels.count(reference_label), 1)
                    self.assertEqual(plot.legend.labels.count(mean_label), 1)
                    np.testing.assert_allclose(plot.xlim, data.bins[[0, -1]])
                    plt.close(plot.fig)

    def test_unavailable_reference_has_no_line_or_legend_entry(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(),
            energies=[0.0],
            realizs=1,
            coupling_multipliers=(1.0,),
        )
        data = simulation.results[1.0].raw_buffers.time_delays[0]
        plot = TimeDelayHistogramPlot(data=data, context=simulation.manifest)
        with patch.object(Plot, "finish_plot"):
            plot.plot(Path("unused"))
        self.assertFalse(
            any(label.startswith(plot.weisskopf_legend) for label in plot.legend.labels)
        )
        self.assertFalse(
            any(
                isinstance(label := line.get_label(), str)
                and label.startswith(plot.weisskopf_legend)
                for line in plot.ax.lines
            )
        )
        self.assertFalse(
            any(label.startswith(plot.mean_delay_legend) for label in plot.legend.labels)
        )

    def test_nonpositive_means_are_omitted_and_out_of_range_means_keep_limits(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(),
            energies=[0.0],
            realizs=1,
            coupling_multipliers=(1.0,),
        )
        original = simulation.results[1.0].raw_buffers.time_delays[0]
        for value in (0.0, -1.0, 10 * original.bins[-1]):
            with self.subTest(value=value):
                data = attrs.evolve(original)
                data.add_histogram_contribution(np.array([value]))
                plot = TimeDelayHistogramPlot(data=data, context=simulation.manifest)
                with patch.object(Plot, "finish_plot"):
                    plot.plot(Path("unused"))
                markers = [
                    line
                    for line in plot.ax.lines
                    if isinstance(label := line.get_label(), str)
                    and label.startswith(r"$\overline{t} / t_0 =")
                ]
                if value <= 0.0:
                    self.assertFalse(markers)
                    self.assertFalse(
                        any(
                            label.startswith(r"$\overline{t} / t_0 =")
                            for label in plot.legend.labels
                        )
                    )
                else:
                    self.assertEqual(len(markers), 1)
                    np.testing.assert_allclose(
                        np.asarray(markers[0].get_xdata()), [value, value]
                    )
                np.testing.assert_allclose(plot.xlim, data.bins[[0, -1]])
                plt.close(plot.fig)

    def test_normalized_labels_match_ticks_and_preserve_custom_captions(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(max_degree=1),
            energies=[0.0],
            realizs=1,
            coupling_multipliers=(1.0,),
        )
        for original in simulation:
            if original.unfolding == "raw":
                cases = ((original.scale, "0.25"), (4 * original.scale, "1"))
                plot_type = TimeDelayHistogramPlot
            else:
                cases = ((original.scale, "1"), (original.scale / 4, "0.25"))
                plot_type = UnfoldedTimeDelayHistogramPlot
            for value, normalized in cases:
                with self.subTest(unfolding=original.unfolding, value=value):
                    data = attrs.evolve(original)
                    data.add_histogram_contribution(
                        np.array([value]),
                        weisskopf_time=value,
                        proper_reference_time=value,
                    )
                    plot = plot_type(
                        data=data,
                        context=simulation.manifest,
                        weisskopf_legend="Predicted escape",
                        mean_delay_legend="Sample mean",
                        histogram_color="#E8B03F",
                        mean_delay_color="#CC79A7",
                        weisskopf_style="dotted",
                        mean_delay_style="dashdot",
                    )
                    with patch.object(Plot, "finish_plot"):
                        plot.plot(Path("unused"))
                    symbol = "t" if data.unfolding == "raw" else r"\tau"
                    expected_reference = (
                        rf"Predicted escape (${symbol}_{{\mathrm{{W}}}} / {symbol}_0 = {normalized}$)"
                        if data.quantity == "collision"
                        else rf"Predicted escape (${symbol}_{{\mathrm{{H}}}} / \Lambda$)"
                    )
                    expected_mean = rf"Sample mean ($\overline{{{symbol}}} / {symbol}_0 = {normalized} \pm \mathrm{{N/A}}$)"
                    self.assertIn(expected_reference, plot.legend.labels)
                    self.assertIn(expected_mean, plot.legend.labels)
                    self.assertEqual(plot.ax.lines[-2].get_label(), expected_reference)
                    self.assertEqual(plot.ax.lines[-1].get_label(), expected_mean)
                    self.assertEqual(plot.weisskopf_legend, "Predicted escape")
                    self.assertEqual(plot.mean_delay_legend, "Sample mean")
                    self.assertEqual(data.weisskopf_time, value)
                    self.assertEqual(data.mean_time_delay, value)
                    self.assertEqual(plot.histogram_color, "#E8B03F")
                    for axis in (plot.ax, plot.log_ax):
                        self.assertEqual(axis.lines[-2].get_linestyle(), ":")
                        self.assertEqual(axis.lines[-1].get_linestyle(), "-.")
                        self.assertEqual(axis.lines[-1].get_color(), "#CC79A7")
                    plt.close(plot.fig)

    def test_labels_use_five_significant_digits_for_small_and_large_times(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(),
            energies=[0.0],
            realizs=1,
            coupling_multipliers=(1.0,),
        )
        original = simulation.results[1.0].wgt_unfolded_collision_buffers.time_delays[0]
        for normalized, text in (
            (1.23456789, "1.2346"),
            (1.23456789e-9, "1.2346e-9"),
            (1.23456789e8, "1.2346e8"),
        ):
            with self.subTest(normalized=normalized):
                data = attrs.evolve(original)
                time = normalized * data.scale
                data.add_histogram_contribution(np.array([time]), weisskopf_time=time)
                plot = UnfoldedTimeDelayHistogramPlot(
                    data=data, context=simulation.manifest
                )
                plot.set_derived_attributes()
                self.assertEqual(
                    plot.legend.labels[-2],
                    rf"$\tau_{{\mathrm{{W}}}} / \tau_0 = {text}$",
                )
                self.assertEqual(
                    plot.legend.labels[-1],
                    rf"$\overline{{\tau}} / \tau_0 = {text} \pm \mathrm{{N/A}}$",
                )
