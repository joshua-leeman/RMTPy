"""Dense checks for one-pass losses, removed errors, and dedicated plot scales."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import attrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.special import rel_entr, xlogy

from rmtpy.ensembles import GOE, GSE, GUE, SYK, Poisson
from rmtpy.simulations import CDOEstimateSimulation
from rmtpy.simulations.cdo_estimate import CDOEstimateData
from rmtpy.simulations.cdo_estimate.batch_uncertainty import (
    LossBatchAccumulator,
    batch_layout,
)
from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot import CDOEstimatePlot
from rmtpy.simulations.cdo_estimate.density_statistics import (
    all_losses,
    estimate_populations,
    plotted_loss,
)
from rmtpy.simulations.cdo_estimate.mean_state_plots import (
    MeanStateTraceDistancePlot,
    PurityPlot,
    VonNeumannEntropyPlot,
)
from tests.cdo_support import prepared_data, reference_for
from tests.support import assert_observed_draws, no_sampling


def synthetic_state(samples):
    count, dimension, times = samples.shape
    p = samples.mean(axis=0)
    data = CDOEstimateData(
        dimension=dimension,
        num_times=times,
        time_chunk_size=2,
        initial_state_index=1,
        populations=p,
        population_cross_products=((samples - p) ** 2).sum(axis=(0, 1)),
        survival_cross_products=((samples[:, 1] - p[1]) ** 2).sum(axis=0),
    )
    prepared_data(data)
    batch = LossBatchAccumulator(data, count, data.prepared_form_factors[1:])
    for index, sample in enumerate(samples):
        for start in range(0, times, 2):
            block = slice(start, min(start + 2, times))
            batch.add(index, block, sample[:, block])
    object.__setattr__(data, "realizs", count)
    batch.finish()
    data.compute_statistics()
    return data


def samples_for(count, seed=71):
    return (
        np.random.default_rng(seed)
        .dirichlet([9, 4, 2, 1], size=(count, 5))
        .transpose(0, 2, 1)
    )


def save_figure_stub(_figure: Figure, path: str | Path, **_options: object) -> None:
    _ = Path(path).write_bytes(b"two-panel CDO plot")


class SinglePassStatisticsTests(unittest.TestCase):
    def test_observables_identities_normalization_and_removed_fields(self):
        data = synthetic_state(samples_for(19))
        p = data.populations
        np.testing.assert_allclose(data.purity, (p * p).sum(axis=0))
        np.testing.assert_allclose(data.von_neumann_entropy, -xlogy(p, p).sum(axis=0))
        for field in (
            "purity_standard_error",
            "von_neumann_entropy_standard_error",
            "mean_state_trace_distance_standard_error",
            "replay_sources",
            "spectral_replay_sources",
            "quadratic_observable_mask",
            "uncertainty_complete",
        ):
            self.assertFalse(hasattr(data, field), field)
        values = all_losses(data, p, slice(None))
        for c in range(1, 4):
            q = estimate_populations(data, c, slice(None))
            hs = ((p - q) ** 2).sum(axis=0)
            kl = rel_entr(p, q).sum(axis=0)
            np.testing.assert_allclose(values[1, 0, c], hs)
            np.testing.assert_allclose(values[1, 1, c], kl)
            np.testing.assert_allclose(values[0, 0, c], 1 - data.purity + hs)
            np.testing.assert_allclose(values[0, 1, c], data.von_neumann_entropy + kl)
            for j, quantity in enumerate(
                ("hilbert_schmidt_divergence", "kullback_leibler_divergence")
            ):
                factor = 1 - 1 / data.dimension if j == 0 else np.log(data.dimension)
                regular, error = plotted_loss(data, quantity, "absolute", c)
                np.testing.assert_allclose(regular, values[0, j, c] / factor)
                assert error is not None
                np.testing.assert_allclose(
                    error, data.divergence_standard_errors[0, j, c - 1] / factor
                )
                excess, error = plotted_loss(data, quantity, "scaled_excess", c)
                scale = data.dimension ** (2 if j == 0 else 1)
                np.testing.assert_allclose(excess, scale * values[1, j, c])
                assert error is not None
                np.testing.assert_allclose(
                    error, scale * data.divergence_standard_errors[1, j, c - 1]
                )
        for mode in ("absolute", "scaled_excess", "ratio"):
            _, error = plotted_loss(data, "hilbert_schmidt_divergence", mode, 0)
            self.assertIsNone(error)
        np.testing.assert_allclose(
            data.mean_state_trace_distance,
            0.5 * abs(p - estimate_populations(data, 0, slice(None))).sum(axis=0),
        )

    def test_regular_errors_equal_realization_loss_standard_errors(self):
        samples = samples_for(19)
        data = synthetic_state(samples)
        for c in range(1, 4):
            q = estimate_populations(data, c, slice(None))
            hs = 1 + (q * q).sum(axis=0) - 2 * np.einsum("rdt,dt->rt", samples, q)
            kl = -xlogy(samples, q).sum(axis=1)
            expected = np.stack(
                (hs.std(axis=0, ddof=1), kl.std(axis=0, ddof=1))
            ) / np.sqrt(len(samples))
            np.testing.assert_allclose(
                data.divergence_standard_errors[0, :, c - 1], expected, atol=2e-16
            )

    def test_batches_match_dense_excess_and_ratio_with_remainder(self):
        samples = samples_for(19)
        data = synthetic_state(samples)
        groups, m = batch_layout(len(samples))
        means = samples[: groups * m].reshape(groups, m, 4, 5).mean(axis=1)
        values = np.stack([all_losses(data, p, slice(None))[1:, :, 1:] for p in means])
        variance = values.var(axis=0, ddof=1)
        self.assertEqual(data.batch_degrees_of_freedom, groups - 1)
        np.testing.assert_allclose(
            data.batch_variance_constants[0], (groups - 1) * m * variance, atol=1e-15
        )
        np.testing.assert_allclose(
            data.batch_variance_constants[1], (groups - 1) * m * m * variance, atol=1e-14
        )
        for c in range(3):
            near = data.quadratic_excess_mask[c]
            expected = (
                np.where(near, (m / len(samples)) ** 2, m / len(samples))
                * variance[:, :, c]
            )
            np.testing.assert_allclose(
                data.divergence_standard_errors[1:, :, c] ** 2, expected, atol=1e-15
            )
        changed = samples.copy()
        changed[-1] = np.array([0.1, 0.2, 0.3, 0.4])[:, None]
        other = synthetic_state(changed)
        np.testing.assert_allclose(
            data.batch_variance_constants, other.batch_variance_constants
        )
        self.assertGreater(np.max(abs(other.populations - data.populations)), 0)

    def test_unequal_jobs_pool_constants_and_degrees_of_freedom(self):
        pieces = [samples_for(n, seed) for n, seed in ((5, 11), (13, 12), (1, 13))]
        records = [synthetic_state(x) for x in pieces]
        aggregate = CDOEstimateData(
            dimension=4, num_times=5, initial_state_index=1, time_chunk_size=2
        )
        prepared_data(aggregate)
        for data in records:
            aggregate.add_data_contribution(data)
        aggregate.compute_statistics()
        total = np.concatenate(pieces)
        np.testing.assert_allclose(aggregate.populations, total.mean(axis=0), atol=2e-16)
        np.testing.assert_allclose(
            aggregate.population_cross_products,
            ((total - total.mean(axis=0)) ** 2).sum(axis=(0, 1)),
            atol=2e-15,
        )
        np.testing.assert_allclose(
            aggregate.batch_variance_constants,
            sum(d.batch_variance_constants for d in records),
        )
        df = sum(d.batch_degrees_of_freedom for d in records)
        self.assertEqual(aggregate.batch_degrees_of_freedom, df)
        for c in range(3):
            near = aggregate.quadratic_excess_mask[c]
            variance = (
                np.where(
                    near,
                    aggregate.batch_variance_constants[1, :, :, c] / len(total) ** 2,
                    aggregate.batch_variance_constants[0, :, :, c] / len(total),
                )
                / df
            )
            np.testing.assert_allclose(
                aggregate.divergence_standard_errors[1:, :, c] ** 2, variance, atol=1e-16
            )

    def test_unavailable_batch_errors_and_singular_losses(self):
        records = [synthetic_state(samples_for(1, seed)) for seed in (31, 32)]
        for data in records:
            self.assertEqual(data.batch_degrees_of_freedom, 0)
            self.assertTrue(np.isnan(data.divergence_standard_errors).all())
        records[0].add_data_contribution(records[1])
        records[0].compute_statistics()
        self.assertTrue(np.isfinite(records[0].divergence_standard_errors[0]).all())
        self.assertTrue(np.isnan(records[0].divergence_standard_errors[1:]).all())
        pure = np.zeros((4, 4, 5))
        pure[:, 1] = 1
        data = synthetic_state(pure)
        np.testing.assert_array_equal(data.purity, 1)
        np.testing.assert_array_equal(data.von_neumann_entropy, 0)
        self.assertTrue(np.isnan(data.divergence_standard_errors[2]).all())


class SinglePassExecutionAndPlotTests(unittest.TestCase):
    def test_one_sampler_call_and_indexed_continuation_for_supported_ensembles(self):
        cases = (
            GOE(num_majoranas=6, dtype="float32"),
            GOE(num_majoranas=6, dtype="float64"),
            GUE(num_majoranas=6, dtype="complex64"),
            GUE(num_majoranas=6, dtype="complex128"),
            GSE(num_majoranas=6),
            SYK(num_majoranas=8, q=4),
            Poisson(num_majoranas=6, eigvec_ensemble_flag="GSE"),
        )
        for base in cases:
            with self.subTest(ensemble=type(base).__name__, dtype=base.dtype):
                ensemble = attrs.evolve(base, seed=308, max_spectral_polynomial_degree=1)
                next(ensemble.eigsys_stream((1,)))
                control = attrs.evolve(ensemble)
                observed = []
                list(control.eigsys_stream(range(2, 7), observe=observed.append))
                reference = reference_for(ensemble)
                simulation = CDOEstimateSimulation(
                    ensemble=ensemble,
                    realizs=5,
                    indices=range(2, 7),
                    spectral_reference=reference,
                )
                original = type(ensemble).eigsys_stream
                with patch.object(
                    type(ensemble), "eigsys_stream", autospec=True, side_effect=original
                ) as sampler:
                    simulation.execute()
                self.assertEqual(sampler.call_count, 1)
                self.assertIs(sampler.call_args.args[0], ensemble)
                assert_observed_draws(self, simulation, observed)
                self.assertTrue(
                    all(
                        d.realizs == 5 and d.batch_degrees_of_freedom == 1
                        for d in simulation
                    )
                )
                with tempfile.TemporaryDirectory() as root, no_sampling():
                    path = simulation.save(root)
                    restored = CDOEstimateSimulation.load(path)
                    for before, after in zip(simulation, restored, strict=True):
                        np.testing.assert_array_equal(
                            before.batch_variance_constants,
                            after.batch_variance_constants,
                        )
                        np.testing.assert_array_equal(
                            before.divergence_standard_errors,
                            after.divergence_standard_errors,
                        )

    def test_two_panel_observables_and_unchanged_data(self):
        data = synthetic_state(samples_for(8))
        ensemble = GOE(seed=123, num_majoranas=6, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=8, spectral_reference=reference_for(ensemble)
        ).manifest
        sequence = deepcopy(ensemble.sequence)
        nonuniform = data.populations.copy()
        for populations in (
            np.broadcast_to(np.array([1, 0, 0, 0])[:, None], (4, 5)),
            np.full((4, 5), 1 / 4),
            np.broadcast_to(np.array([0.25001, 0.24999, 0.25, 0.25])[:, None], (4, 5)),
            nonuniform,
        ):
            data.populations[:] = populations
            data.compute_statistics()
            purity, entropy = data.purity.copy(), data.von_neumann_entropy.copy()
            for cls in (PurityPlot, VonNeumannEntropyPlot):
                for show in (True, False):
                    plot = cls(data=data, context=context, show_uncertainty=show)
                    with no_sampling(), patch.object(cls, "finish_plot"):
                        plot.plot(Path("unused"))
                    raw = purity if cls is PurityPlot else entropy
                    level = 1 / 4 if cls is PurityPlot else np.log(4)
                    deviations = raw - level if cls is PurityPlot else level - raw
                    positive = np.isfinite(deviations) & (deviations > 0)
                    guide = 4**-2 if cls is PurityPlot else 4**-1
                    np.testing.assert_array_equal(plot.ax.lines[0].get_ydata(), raw)
                    np.testing.assert_allclose(
                        np.asarray(plot.deviation_ax.lines[0].get_ydata(), dtype=float),
                        np.where(positive, deviations, np.nan),
                    )
                    np.testing.assert_allclose(
                        np.asarray(plot.ax.lines[1].get_ydata(), dtype=float), level
                    )
                    np.testing.assert_allclose(
                        np.asarray(plot.deviation_ax.lines[1].get_ydata(), dtype=float),
                        guide,
                    )
                    self.assertEqual(plot.ax.get_yscale(), "linear")
                    self.assertEqual(plot.deviation_ax.get_yscale(), "log")
                    np.testing.assert_allclose(
                        plot.deviation_ax.yaxis.get_transform().transform([0.01, 1, 100]),
                        [-2, 0, 2],
                    )
                    self.assertTrue(
                        plot.ax.get_shared_x_axes().joined(plot.ax, plot.deviation_ax)
                    )
                    self.assertEqual(plot.axes.xlabel, "")
                    self.assertTrue(plot.deviation_ax.get_xlabel())
                    self.assertEqual(
                        plot.axes.ylabel,
                        r"$\gamma(t)$" if cls is PurityPlot else "$S(t)$",
                    )
                    self.assertEqual(
                        plot.deviation_ax.get_ylabel(),
                        r"$\gamma(t)-1/D$" if cls is PurityPlot else r"$\ln D-S(t)$",
                    )
                    self.assertIn("Maximally mixed", plot._rendered_legend.labels[-1])
                    self.assertIn(
                        "scale guide", str(plot.deviation_ax.lines[1].get_label())
                    )
                    self.assertEqual(plot.deviation_ax.lines[1].get_linestyle(), ":")
                    self.assertEqual(len(plot.fig.axes), 2)
                    self.assertEqual(len(plot.ax.collections), 0)
                    self.assertEqual(len(plot.deviation_ax.collections), 0)
                    default_width, default_height = plt.rcParams["figure.figsize"]
                    np.testing.assert_allclose(
                        plot.fig.get_size_inches(),
                        [default_width, 1.5 * default_height],
                        atol=1 / plot.fig.dpi,  # Canvas sizes can round to whole pixels.
                    )
                    self.assertAlmostEqual(
                        plot.ax.get_position().height,
                        plot.deviation_ax.get_position().height,
                    )
                    lower, upper = plot.ax.get_ylim()
                    self.assertEqual(lower, 0)
                    self.assertGreaterEqual(upper, 1.1 * max(level, float(raw.max())))
                    lower, upper = plot.deviation_ax.get_ylim()
                    self.assertLessEqual(lower, guide)
                    self.assertGreaterEqual(upper, guide)
                    if positive.any():
                        self.assertLessEqual(lower, deviations[positive].min())
                        self.assertGreaterEqual(upper, deviations[positive].max())
                        self.assertFalse(plot.deviation_ax.texts)
                    else:
                        np.testing.assert_allclose(
                            (lower, upper), (guide / 10, guide * 10)
                        )
                        self.assertTrue(plot.deviation_ax.texts)
                    for label in plot.deviation_ax.get_yticklabels():
                        self.assertTrue(label.get_text().startswith("$10^"))
                    plt.close(plot.fig)
            np.testing.assert_array_equal(data.purity, purity)
            np.testing.assert_array_equal(data.von_neumann_entropy, entropy)
            np.testing.assert_array_equal(data.populations, populations)
            self.assertEqual(data.realizs, 8)
        self.assertEqual(ensemble.sequence, sequence)

    def test_deviation_limits_masks_and_overrides(self):
        data = synthetic_state(samples_for(8))
        ensemble = GOE(seed=123, num_majoranas=6, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=8, spectral_reference=reference_for(ensemble)
        ).manifest
        for cls in (PurityPlot, VonNeumannEntropyPlot):

            def store_departures(values, plot_cls=cls):
                if plot_cls is PurityPlot:
                    data.purity[:] = 1 / 4 + values
                else:
                    data.von_neumann_entropy[:] = np.log(4) - values

            store_departures(np.array([0.001, 0.002, 0.003, 0.7, 0.7]))
            time_limits = (float(data.times[0]), float(data.times[2]))
            plot = cls(data=data, context=context, xlim=time_limits)
            with patch.object(cls, "finish_plot"):
                plot.plot(Path("unused"))
            visible_limits = plot.deviation_ax.get_ylim()
            self.assertEqual(plot.xlim, time_limits)
            np.testing.assert_array_equal(plot.ax.get_xlim(), time_limits)
            np.testing.assert_array_equal(plot.deviation_ax.get_xlim(), time_limits)
            plt.close(plot.fig)
            store_departures(np.array([0.001, 0.002, 0.003, 0.001, 0.001]))
            plot = cls(data=data, context=context, xlim=time_limits)
            with patch.object(cls, "finish_plot"):
                plot.plot(Path("unused"))
            np.testing.assert_array_equal(plot.deviation_ax.get_ylim(), visible_limits)
            plt.close(plot.fig)

            store_departures(np.array([0, 0.01, -0.01, np.nan, np.inf]))
            plot = cls(
                data=data,
                context=context,
                xlim=time_limits,
                ylim=(0.1, 2),
                deviation_ylim=(1e-5, 0.1),
            )
            with (
                tempfile.TemporaryDirectory() as root,
                no_sampling(),
                patch.object(Figure, "savefig", new=save_figure_stub),
            ):
                plot.plot(root)
            np.testing.assert_allclose(
                np.asarray(plot.deviation_ax.lines[0].get_ydata(), dtype=float),
                [np.nan, 0.01, np.nan, np.nan, np.nan],
                atol=1e-14,
            )
            self.assertTrue(
                np.isfinite(
                    np.asarray(plot.ax.lines[0].get_ydata(), dtype=float)[:3]
                ).all()
            )
            np.testing.assert_array_equal(plot.ax.get_ylim(), (0.1, 2))
            np.testing.assert_array_equal(plot.deviation_ax.get_ylim(), (1e-5, 0.1))
            np.testing.assert_array_equal(plot.deviation_ax.get_xlim(), time_limits)
            self.assertFalse(
                any(label.get_visible() for label in plot.ax.get_xticklabels())
            )
            self.assertTrue(plot.ax.get_title())
            self.assertEqual(plot.deviation_ax.get_title(), "")
            plt.close(plot.fig)

            store_departures(np.full(5, np.nan))
            plot = cls(data=data, context=context)
            with patch.object(cls, "finish_plot"):
                plot.plot(Path("unused"))
            self.assertTrue(plot.ax.texts)
            self.assertTrue(plot.deviation_ax.texts)
            guide = 4**-2 if cls is PurityPlot else 4**-1
            np.testing.assert_allclose(
                plot.deviation_ax.get_ylim(), (guide / 10, guide * 10)
            )
            plt.close(plot.fig)
            for limits in (
                (0, 1),
                (-1, 1),
                (1, 1),
                (2, 1),
                (np.nan, 1),
                (1, np.inf),
                (1,),
            ):
                with self.assertRaisesRegex(ValueError, "Deviation y limits"):
                    cls(data=data, context=context, deviation_ylim=limits)

    def test_reference_bands_exclude_black_baseline(self):
        data = synthetic_state(samples_for(19))
        ensemble = GOE(seed=123, num_majoranas=6, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=19, spectral_reference=reference_for(ensemble)
        ).manifest
        for mode in ("absolute", "scaled_excess", "ratio"):
            for visible in (True, False):
                plot = CDOEstimatePlot(
                    data=data,
                    context=context,
                    form_factors=data.prepared_form_factors,
                    mode=mode,
                    show_uncertainty=visible,
                )
                with patch.object(type(plot), "finish_plot"):
                    plot.plot(Path("unused"))
                self.assertEqual(len(plot.ax.collections), 2 if visible else 0)
                self.assertEqual(
                    plot.ax.lines[0].get_zorder(), 3 if mode == "scaled_excess" else 2
                )
                for band in plot.ax.collections:
                    self.assertEqual(band.get_alpha(), plot.uncertainty_band_alpha)
                reference_offset = 0 if mode == "scaled_excess" else 1
                for line, handle in zip(
                    plot.ax.lines[reference_offset:],
                    plot.legend.handles[reference_offset:],
                    strict=True,
                ):
                    self.assertEqual(
                        line.get_alpha(), 0.75 if mode == "scaled_excess" else 1
                    )
                    assert isinstance(handle, Line2D)
                    self.assertEqual(handle.get_alpha(), line.get_alpha())
                plot._rendered_legend.configure(plot.ax)
                rendered_legend = plot.ax.get_legend()
                assert rendered_legend is not None
                np.testing.assert_array_equal(
                    [line.get_alpha() for line in rendered_legend.findobj(Line2D)],
                    [0.75, 0.75] if mode == "scaled_excess" else [1, 1, 1],
                )
                plt.close(plot.fig)

    def test_trace_limits_use_visible_values_headroom_and_zero_fallback(self):
        data = synthetic_state(samples_for(8))
        ensemble = GOE(seed=123, num_majoranas=6, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=8, spectral_reference=reference_for(ensemble)
        ).manifest
        for values in (np.linspace(0.01, 0.04, 5), np.zeros(5), np.full(5, np.nan)):
            data.mean_state_trace_distance[:] = values
            plot = MeanStateTraceDistancePlot(data=data, context=context)
            with patch.object(type(plot), "finish_plot"):
                plot.plot(Path("unused"))
            lo, hi = plot.ax.get_ylim()
            self.assertEqual(lo, 0)
            self.assertEqual(plot.ax.get_yscale(), "linear")
            self.assertEqual(len(plot.ax.collections), 0)
            self.assertIn(r"d_{\mathrm{Tr}}", plot.axes.ylabel)
            if np.isfinite(values).all() and values.max() > 0:
                self.assertGreaterEqual(hi, 1.1 * values.max())
                self.assertLess(hi, 0.1)
            else:
                self.assertEqual(hi, 1 / 4)
            if np.isnan(values).all():
                self.assertTrue(plot.ax.texts)
            plt.close(plot.fig)
        data.mean_state_trace_distance[:] = [0.02, 0.03, 0.04, 1, 1]
        limits = (float(data.times[0]), float(data.times[2]))
        plot = MeanStateTraceDistancePlot(data=data, context=context, xlim=limits)
        with patch.object(type(plot), "finish_plot"):
            plot.plot(Path("unused"))
        self.assertLess(plot.ax.get_ylim()[1], 0.1)
        np.testing.assert_array_equal(plot.xlim, limits)
        plt.close(plot.fig)


if __name__ == "__main__":
    unittest.main()
