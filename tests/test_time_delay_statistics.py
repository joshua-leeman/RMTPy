import unittest
from copy import deepcopy
from pathlib import Path
from typing import override
from unittest.mock import patch

import attrs
import numpy as np
from scipy.interpolate import PchipInterpolator

from rmtpy.simulations import (
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogram,
)
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    unfold_time_delays,
)
from tests.support import (
    as_energy_argument,
    bounded_test_matrix,
    build_compound,
    fake_delay_stream,
    histogram_counts,
)


class DelayUnfoldingTests(unittest.TestCase):
    def test_reciprocal_width_unfolding_and_sample_validation(self) -> None:
        time_delays = np.array([2.0, 4.0, np.nan, np.inf, 0.0, -1.0])
        unfolded = unfold_time_delays(
            time_delays, energy=0.25, cdf=lambda values: values, dimension=2
        )
        np.testing.assert_allclose(unfolded, np.array([1.0, 2.0]))
        empty = unfold_time_delays(
            np.array([0.0, -1.0, np.nan]),
            energy=0.0,
            cdf=lambda values: values,
            dimension=2,
        )
        self.assertEqual(empty.size, 0)
        simulation = TimeDelayStatisticsSimulation(
            coupling_multipliers=(1.0,),
            compound=build_compound(),
            energies=as_energy_argument((-0.1, 0.1)),
            realizs=1,
        )
        malformed = np.ones((2, 1))
        with (
            fake_delay_stream(return_value=iter(((malformed, np.array([-0.5, 0.5])),))),
            self.assertRaises(ValueError),
        ):
            simulation.execute()
        self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
        with self.assertRaises(RuntimeError):
            simulation.execute()
        with self.assertRaises(RuntimeError):
            _ = simulation.save()
        with self.assertRaises(RuntimeError):
            simulation.plot(Path("unused"))


class DelaySamplingTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        matrix_patch = patch(
            "rmtpy.ensembles.goe.build_goe_matrix", new=bounded_test_matrix
        )
        _ = matrix_patch.start()
        self.addCleanup(matrix_patch.stop)

    def test_seeded_sampling_and_unfolding_match_control(self) -> None:
        simulation = TimeDelayStatisticsSimulation(
            coupling_multipliers=(1.0,),
            compound=build_compound(max_degree=2, seed=314159),
            energies=as_energy_argument((-0.1, 0.1)),
            realizs=2,
        )
        control = build_compound(max_degree=2, seed=314159)
        initial_rng_state = deepcopy(simulation.compound.rng_state)
        cdf_factory = TruncatedPolynomialCDFFactory(
            density=control.ensemble.spectral_density, degrees=(1, 2)
        )
        samples: list[np.ndarray] = []
        variate_cdfs_by_sample: list[tuple[PchipInterpolator, ...]] = []
        for time_delays, closed_eigenvalues in control.time_delays_stream(
            energies=simulation.energies, realizs=2
        ):
            samples.append(time_delays.copy())
            coefficients = control.ensemble.spectral_density.compute_variate_coeffs(
                closed_eigenvalues
            )
            variate_cdfs_by_sample.append(
                cdf_factory.build_interpolators_from_coeffs(coefficients)
            )
        simulation.execute()
        self.assertEqual(simulation.compound.rng_state, control.rng_state)
        self.assertEqual(simulation.manifest.rng["initial_state"], initial_rng_state)
        self.assertEqual(simulation.manifest.rng["final_state"], control.rng_state)
        for energy_index, energy in enumerate(simulation.energies):
            raw_samples = tuple(sample[energy_index] for sample in samples)
            raw_histogram = simulation.results[1.0].raw_buffers.time_delays[energy_index]
            assert raw_histogram.mean_time_delay is not None
            np.testing.assert_array_equal(
                raw_histogram.counts,
                histogram_counts(raw_samples, bins=raw_histogram.bins),
            )
            self.assertAlmostEqual(
                raw_histogram.mean_time_delay, float(np.mean(np.concatenate(raw_samples)))
            )
            weight_samples = np.concatenate(
                [
                    unfold_time_delays(
                        sample[energy_index],
                        energy=float(energy),
                        cdf=control.ensemble.spectral_density.weight_cdf,
                        dimension=control.ensemble.dimension,
                    )
                    for sample in samples
                ]
            )
            weight_histogram = simulation.results[1.0].wgt_unfolded_buffers.time_delays[
                energy_index
            ]
            assert weight_histogram.mean_time_delay is not None
            self.assertAlmostEqual(
                weight_histogram.mean_time_delay, float(np.mean(weight_samples))
            )
            for degree_index, buffers in enumerate(
                simulation.results[1.0].var_unfolded_buffers
            ):
                variate_samples = tuple(
                    (
                        unfold_time_delays(
                            sample[energy_index],
                            energy=float(energy),
                            cdf=cdfs[degree_index],
                            dimension=control.ensemble.dimension,
                        )
                        for sample, cdfs in zip(
                            samples, variate_cdfs_by_sample, strict=True
                        )
                    )
                )
                variate_histogram = buffers.time_delays[energy_index]
                assert variate_histogram.mean_time_delay is not None
                np.testing.assert_array_equal(
                    variate_histogram.counts,
                    histogram_counts(variate_samples, bins=variate_histogram.bins),
                )
                self.assertAlmostEqual(
                    variate_histogram.mean_time_delay,
                    float(np.mean(np.concatenate(variate_samples))),
                )


class DelayAccountingTests(unittest.TestCase):
    def histogram(self):
        return TimeDelayHistogram(
            support=(0.0, 2.0),
            log_base=10.0,
            num_bins=2,
            scale=1.0,
            energy=0.0,
            energy_index=0,
        )

    def test_boundaries_tail_mass_empty_and_rejected_samples(self):
        h = self.histogram()
        self.assertIsNone(h.mean_time_delay)
        h.add_histogram_contribution(
            np.array([0.0, 1.0, 9.0, 10.0, 99.0, 100.0]), rejected_count=2
        )
        h.add_histogram_contribution(np.empty(0))
        h.compute_statistics()
        np.testing.assert_array_equal(h.counts, [2, 2])
        self.assertEqual(
            (h.sample_count, h.underflow, h.overflow, h.rejected_count, h.realizs),
            (8, 1, 1, 2, 2),
        )
        self.assertAlmostEqual(float(np.sum(h.histogram * np.diff(h.bins))), 0.5)
        self.assertEqual(h.time_delay_sum, 219.0)
        self.assertEqual(h.mean_time_delay, 219.0 / 6)
        with self.assertRaises(ValueError):
            h.add_histogram_contribution(np.array([np.nan]))
        self.assertEqual(h.sample_count, 8)
        self.assertEqual(h.time_delay_sum, 219.0)
        tail = self.histogram()
        tail.add_histogram_contribution(np.array([0.0, 1000.0]))
        tail.compute_statistics()
        np.testing.assert_array_equal(tail.histogram, 0)
        h.add_data_contribution(tail)
        h._validate_accumulators()
        self.assertEqual((h.sample_count, h.underflow, h.overflow), (10, 2, 2))
        h.compute_statistics()
        self.assertAlmostEqual(float(np.sum(h.histogram * np.diff(h.bins))), 0.4)
        self.assertEqual(h.time_delay_sum, 1219.0)
        self.assertEqual(h.mean_time_delay, 1219.0 / 8)

    def test_mean_preserves_sample_filtering_and_weights_accepted_samples(self):
        first, second = self.histogram(), self.histogram()
        first.add_histogram_contribution(np.array([-2.0, 0.0]))
        self.assertEqual(first.mean_time_delay, -1.0)
        second.add_histogram_contribution(np.array([4.0, 8.0, 12.0]), rejected_count=2)
        self.assertEqual(second.mean_time_delay, 8.0)
        first.add_data_contribution(second)
        first.compute_statistics()
        first.reset_statistics()
        first._validate_accumulators()
        self.assertEqual(first.time_delay_sum, 22.0)
        self.assertEqual(first.mean_time_delay, 22.0 / 5)

        empty = self.histogram()
        empty.add_histogram_contribution(np.empty(0), rejected_count=3)
        self.assertIsNone(empty.mean_time_delay)
        with self.assertRaises(ValueError):
            attrs.evolve(empty, time_delay_sum=1.0)

    def test_closed_channels_are_accounted_for_in_unfolding(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=attrs.evolve(build_compound(), couplings=np.zeros(2)),
            energies=[0],
            realizs=2,
            coupling_multipliers=(1,),
            raw_log_delay_range=(-3, 3),
            unfolded_log_delay_range=(-3, 3),
            delay_num_bins=40,
        )
        simulation.execute()
        result = simulation.results[1]
        self.assertEqual(result.raw_buffers.time_delays[0].underflow, 4)
        self.assertEqual(result.wgt_unfolded_buffers.time_delays[0].rejected_count, 4)
        self.assertEqual(result.raw_buffers.time_delays[0].mean_time_delay, 0.0)
        self.assertIsNone(result.wgt_unfolded_buffers.time_delays[0].mean_time_delay)
        for data in simulation:
            assert isinstance(data, TimeDelayHistogram)
            self.assertEqual(data.sample_count, 4)
            data._validate_accumulators()
