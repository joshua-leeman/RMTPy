import unittest
from copy import deepcopy
from pathlib import Path
from typing import cast, override
from unittest.mock import patch

import numpy as np
from scipy.interpolate import PchipInterpolator

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations import (
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    unfold_time_delays,
)
from tests.support import (
    FloatVector,
    as_energy_argument,
    bounded_test_matrix,
    build_compound,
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
            compound=build_compound(), energies=as_energy_argument((-0.1, 0.1)), realizs=1
        )
        malformed = np.ones((2, 1))
        with (
            patch.object(
                CompoundEnsemble,
                "time_delays_stream",
                return_value=iter(((malformed, np.array([-0.5, 0.5])),)),
            ),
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
            raw_samples = tuple(
                cast(FloatVector, sample[energy_index]) for sample in samples
            )
            raw_histogram = simulation.raw_buffers.time_delays[energy_index]
            np.testing.assert_array_equal(
                raw_histogram.counts,
                histogram_counts(raw_samples, bins=raw_histogram.bins),
            )
            for degree_index, buffers in enumerate(simulation.var_unfolded_buffers):
                variate_samples = tuple(
                    (
                        unfold_time_delays(
                            cast(FloatVector, sample[energy_index]),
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
                np.testing.assert_array_equal(
                    variate_histogram.counts,
                    histogram_counts(variate_samples, bins=variate_histogram.bins),
                )
