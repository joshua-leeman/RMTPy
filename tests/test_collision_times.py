"""Independent checks of collision samples, logarithmic histograms and Eq. (16)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

from rmtpy.compounds._scattering import ScatteringWorkspace
from rmtpy.simulations import TimeDelayStatisticsSimulation
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogram,
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from rmtpy.simulations.unfolding import unfold_time_delays
from rmtpy.universal import time_delay_pdf
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    build_compound,
    histogram_counts,
    no_sampling,
)

THEORY = "rmtpy.simulations.time_delay_statistics.time_delay_statistics_simulation.predict_transmission"


def predict(transmissions):
    return SimpleNamespace(transmission_coefficients=np.asarray(transmissions).T)


def accepted_mean(histogram: TimeDelayHistogram) -> float:
    value = histogram.mean_time_delay
    assert value is not None
    return value


class CollisionSamplingTests(unittest.TestCase):
    def test_complex_eigenvectors_mix_physical_channels_before_unfolding(self):
        compound = attrs.evolve(build_compound(max_degree=0), couplings=[0.3, 0.8])
        simulation = TimeDelayStatisticsSimulation(
            compound=compound,
            energies=[0.0, 0.1],
            realizs=1,
            coupling_multipliers=(1.0,),
            delay_num_bins=30,
        )
        transmissions = np.array([[0.2, 0.8], [0.4, 0.9]])
        vectors = np.array(
            [
                [[np.sqrt(0.8), np.sqrt(0.2)], [1j * np.sqrt(0.2), -1j * np.sqrt(0.8)]],
                [[1, 1j], [1j, 1]],
            ],
            dtype=complex,
        )
        vectors[1] /= np.sqrt(2)
        delays = np.array([[2.0, 7.0], [3.0, 11.0]])
        matrices = np.einsum("eab,eb,ecb->eac", vectors, delays, vectors.conj())
        result = simulation.results[1.0]
        workspace = ScatteringWorkspace(matrices.shape, matrices.dtype, delay=True)
        with patch(THEORY, return_value=predict(transmissions)) as solver:
            simulation._prepare_references()
            with patch.object(workspace, "wigner_smith", return_value=matrices) as matrix:
                simulation._accumulate_reaction_pair(
                    workspace, matrices, matrices, result, cdfs=()
                )
            self.assertEqual(matrix.call_count, 1)
            self.assertEqual(solver.call_count, 1)
        expected = delays / np.einsum("eab,ea->eb", np.abs(vectors) ** 2, transmissions)
        for index, values in enumerate(expected):
            raw = result.raw_collision_buffers.time_delays[index]
            weight = result.wgt_unfolded_collision_buffers.time_delays[index]
            np.testing.assert_array_equal(
                raw.counts, histogram_counts((values,), bins=raw.bins)
            )
            self.assertAlmostEqual(accepted_mean(raw), float(np.mean(values)))
            unfolded = unfold_time_delays(
                values,
                energy=float(simulation.energies[index]),
                cdf=compound.ensemble.spectral_density.weight_cdf,
                dimension=compound.ensemble.dimension,
            )
            self.assertAlmostEqual(accepted_mean(weight), float(np.mean(unfolded)))
            unfolded_first = unfold_time_delays(
                delays[index],
                energy=float(simulation.energies[index]),
                cdf=compound.ensemble.spectral_density.weight_cdf,
                dimension=compound.ensemble.dimension,
            ) / np.einsum("ab,a->b", np.abs(vectors[index]) ** 2, transmissions[index])
            self.assertFalse(np.allclose(unfolded, unfolded_first, rtol=1e-6))
            self.assertEqual(raw.sample_count, 2)

    def test_uniform_scalar_and_array_couplings_use_eigenvalues_only(self):
        for couplings in (0.5, [0.5, 0.5]):
            simulation = TimeDelayStatisticsSimulation(
                compound=attrs.evolve(build_compound(max_degree=0), couplings=couplings),
                energies=[0],
                realizs=1,
                coupling_multipliers=(1,),
            )
            with (
                patch(THEORY, return_value=predict([[0.25, 0.25]])),
                patch(
                    "numpy.linalg.eigh",
                    side_effect=AssertionError("Eigenvectors requested"),
                ),
            ):
                simulation.execute()
            result = simulation.results[1]
            self.assertAlmostEqual(
                accepted_mean(result.raw_collision_buffers.time_delays[0]),
                accepted_mean(result.raw_buffers.time_delays[0]) / 0.25,
            )

    def test_closed_channel_divisions_reject_samples_without_losing_accounting(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=attrs.evolve(build_compound(max_degree=0), couplings=[0, 0.5]),
            energies=[0],
            realizs=1,
            coupling_multipliers=(1,),
        )
        with patch(THEORY, return_value=predict([[0, 0.5]])):
            simulation._prepare_references()
            simulation._accumulate_time_delays(
                np.array([[0.0, 2.0]]),
                simulation.results[1],
                cdfs=(),
                eigenvectors=np.eye(2)[None],
            )
        for data in simulation.results[1].raw_collision_buffers:
            self.assertEqual((data.sample_count, data.rejected_count), (2, 1))
            self.assertEqual(data.mean_time_delay, 4)
            data._validate_accumulators()


class CollisionGridTests(unittest.TestCase):
    def test_logarithmic_ranges_and_tail_inclusive_means(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(max_degree=1),
            energies=[0],
            realizs=1,
            coupling_multipliers=(1,),
            delay_num_bins=8,
        )
        with patch(THEORY, return_value=predict([[0.5, 0.5]])):
            simulation._prepare_references()
            simulation._accumulate_time_delays(
                np.array([[1.0, 1e8]]),
                simulation.results[1],
                cdfs=(lambda x: x,),
                eigenvectors=np.eye(2)[None],
            )
        for data in simulation:
            self.assertEqual(data.log_base, simulation.compound.ensemble.dimension)
            self.assertEqual(data.sample_count, 2)
            self.assertGreater(data.overflow, 0)
            self.assertGreater(accepted_mean(data), data.bins[-1])
            data._validate_accumulators()

    def test_unavailable_references_reject_collision_times(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=attrs.evolve(build_compound(max_degree=0), couplings=np.zeros(2)),
            energies=[0, 100],
            realizs=1,
            coupling_multipliers=(1,),
        )
        simulation.execute()
        for buffers in (
            simulation.results[1].raw_collision_buffers,
            simulation.results[1].wgt_unfolded_collision_buffers,
        ):
            for data in buffers:
                self.assertEqual(data.rejected_count, 2)
                self.assertIsNone(data.reference_time)
                self.assertIsNone(data.mean_time_delay)

    def test_round_trip_and_pooling_use_saved_theory(self):
        sources = []
        with tempfile.TemporaryDirectory() as root:
            for index, realizs in enumerate((1, 3)):
                simulation = TimeDelayStatisticsSimulation(
                    compound=attrs.evolve(
                        build_compound(max_degree=1, seed=40 + index),
                        couplings=[0.3, 0.8],
                    ),
                    energies=[0.1, 0],
                    realizs=realizs,
                    coupling_multipliers=(0.5, 1),
                )
                simulation.execute()
                saved = simulation.save(Path(root) / f"job_{index}_outputs")
                with (
                    no_sampling(),
                    patch(THEORY, side_effect=AssertionError("Theory solve")),
                ):
                    loaded = TimeDelayStatisticsSimulation.load(saved)
                for actual, expected in zip(loaded, simulation, strict=True):
                    assert_data_equal(self, actual, expected)
                sources.append(simulation)
            with no_sampling(), patch(THEORY, side_effect=AssertionError("Theory solve")):
                pooled = TimeDelayStatisticsSimulation.aggregate(root)
            for first, second, result in zip(*sources, pooled, strict=True):
                np.testing.assert_array_equal(result.counts, first.counts + second.counts)
                self.assertEqual(
                    result.sample_count, first.sample_count + second.sample_count
                )
                self.assertEqual(
                    result.proper_reference_time_count,
                    first.proper_reference_time_count
                    + second.proper_reference_time_count,
                )
                self.assertAlmostEqual(
                    result.time_delay_sum, first.time_delay_sum + second.time_delay_sum
                )

    def test_fresh_runs_save_only_logarithmic_histograms(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(max_degree=1),
            energies=[0, 0.1],
            realizs=1,
            coupling_multipliers=(0.5, 1),
        )
        simulation.execute()
        self.assertEqual(len(tuple(simulation)), 20)
        for result in simulation.results.values():
            for buffers in result.buffers:
                self.assertFalse(hasattr(buffers, "linear_time_delays"))
        with tempfile.TemporaryDirectory() as root:
            saved = simulation.save(root)
            archives = tuple(saved.rglob("*_data.npz"))
            self.assertEqual(len(archives), 20)
            self.assertTrue(all("_linear" not in path.name for path in archives))
            for path in archives:
                with np.load(path, allow_pickle=False) as archive:
                    self.assertNotIn("automatic_linear_range", archive.files)
        parameters = simulation.manifest.configuration["parameters"]
        self.assertNotIn("raw_linear_delay_range", parameters)
        self.assertNotIn("unfolded_linear_delay_range", parameters)


class Equation16Tests(unittest.TestCase):
    def test_normalization_moments_and_ideal_recovery(self):
        for transmission in (1.0, 0.33, 0.04, 0.001):
            g = 2 / transmission - 1

            def discriminant(s, g=g):
                return (
                    -(s**4)
                    + 6 * g * s**3
                    + (11 - 12 * g * g) * s * s
                    + 8 * g * (g * g - 1) * s
                    + 1
                    - g * g
                )

            if transmission == 1:
                lower, upper = 3 - np.sqrt(8), 3 + np.sqrt(8)
            else:
                lower = brentq(discriminant, 1 / (64 * g), 1.0)
                upper = brentq(discriminant, 1.0, 16 * g)

            def density(s, transmission=transmission):
                return float(
                    time_delay_pdf(
                        np.array([s]),
                        num_open_channels=1,
                        heisenberg_time=1,
                        transmission=transmission,
                    )[0]
                )

            moments = [
                quad(
                    lambda x, n=n: np.exp((n + 1) * x) * density(np.exp(x)),
                    np.log(lower),
                    np.log(upper),
                    epsabs=1e-8,
                )[0]
                for n in (0, 1, 2)
            ]
            np.testing.assert_allclose(
                moments, (1, 1, 2 / transmission), rtol=2e-7, atol=1e-8
            )
            np.testing.assert_allclose([density(lower * 0.99), density(upper * 1.01)], 0)
            points = np.geomspace(lower * 1.001, upper * 0.999, 60)
            self.assertTrue(
                np.all(
                    time_delay_pdf(
                        points,
                        num_open_channels=1,
                        heisenberg_time=1,
                        transmission=transmission,
                    )
                    >= 0
                )
            )
        points = np.geomspace(0.01, 10, 200)
        expected = time_delay_pdf(points, num_open_channels=1, heisenberg_time=1)
        actual = np.array(
            [max(np.roots([1, 2 - s, 1, s]).imag) / (np.pi * s * s) for s in points]
        )
        np.testing.assert_allclose(actual, expected, atol=5e-13)

    def test_invalid_transmission_and_nonpositive_times(self):
        for transmission in (0, -1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                time_delay_pdf(
                    np.array([1.0]),
                    num_open_channels=2,
                    heisenberg_time=1,
                    transmission=transmission,
                )
        np.testing.assert_array_equal(
            time_delay_pdf(
                np.array([-1.0, 0.0, np.nan]),
                num_open_channels=2,
                heisenberg_time=1,
                transmission=0.3,
            ),
            0,
        )


class CollisionPlotTests(PlotTestCase):
    def test_saved_pdf_uses_mean_transmission_and_collision_jacobian(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=attrs.evolve(build_compound(max_degree=0), couplings=[0.3, 0.8]),
            energies=[0],
            realizs=1,
            coupling_multipliers=(1,),
        )
        simulation.execute()
        for data in simulation:
            plot_type = (
                TimeDelayHistogramPlot
                if data.unfolding == "raw"
                else UnfoldedTimeDelayHistogramPlot
            )
            plot = plot_type(data=data, context=simulation.manifest)
            with (
                patch.object(Plot, "finish_plot"),
                no_sampling(),
                patch(THEORY, side_effect=AssertionError("Theory solve")),
            ):
                plot.plot("unused")
            self.assertEqual(plot.ax.get_xscale(), "log")
            self.assertEqual(plot.ax.get_yscale(), "linear")
            self.assertEqual(plot.log_ax.get_yscale(), "log")
            self.assertEqual(
                plot.log_ax.get_xlabel(),
                r"$t / t_0$" if data.unfolding == "raw" else r"$\tau / \tau_0$",
            )
            curve = next(
                line
                for line in plot.ax.lines
                if cast(str, line.get_label()).startswith(r"Eq.\ (16)")
            )
            transmission = float(np.mean(data.transmission_coefficients))
            factor = transmission if data.quantity == "collision" else 1
            expected = factor * time_delay_pdf(
                factor * np.asarray(curve.get_xdata()),
                num_open_channels=simulation.compound.num_open_channels,
                heisenberg_time=cast(float, data.heisenberg_time)
                if data.unfolding == "raw"
                else 2 * np.pi,
                transmission=transmission,
            )
            actual = np.asarray(curve.get_ydata(), dtype=float)
            np.testing.assert_allclose(actual[actual > 0], expected[actual > 0])
            self.assertIn("mean-transmission approx.", cast(str, curve.get_label()))
            self.assertEqual(plot.ax.lines[-1].get_linestyle(), "-")
            symbol = "t" if data.unfolding == "raw" else r"\tau"
            self.assertTrue(
                cast(str, plot.ax.lines[-1].get_label()).startswith(
                    rf"$\overline{{{symbol}}} / {symbol}_0 ="
                )
            )
            plt.close(plot.fig)
