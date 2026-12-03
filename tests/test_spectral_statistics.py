import unittest
from copy import deepcopy
from typing import override
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.ensembles import Poisson
from rmtpy.simulations import (
    SpectralStatisticsSimulation,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.form_factors import FormFactorsData
from rmtpy.simulations.histograms import Histogram
from rmtpy.simulations.statistics import (
    nearest_neighbor_spacings,
)
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    unfold_values,
)
from tests.support import (
    assert_coefficient_histograms,
    bounded_test_matrix,
    build_ensemble,
    histogram_counts,
)


def form_factor_moments(
    samples: tuple[np.ndarray[tuple[int], np.dtype[np.floating]], ...],
    *,
    times: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.complexfloating]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
]:
    first_moment = np.zeros(len(times), dtype=np.complex128)
    second_moment = np.zeros(len(times), dtype=np.float64)
    single_realiz_form_factor = np.zeros(len(times), dtype=np.float64)
    for index, sample in enumerate(samples):
        contribution = np.sum(np.exp(-1j * np.outer(sample, times)), axis=0) / len(sample)
        first_moment += contribution
        second_moment += np.abs(contribution) ** 2
        if index == 0:
            single_realiz_form_factor[:] = np.abs(contribution) ** 2
    return (first_moment, second_moment, single_realiz_form_factor)


class SpectralSamplingTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        matrix_patch = patch(
            "rmtpy.ensembles.goe.build_goe_matrix", new=bounded_test_matrix
        )
        _ = matrix_patch.start()
        self.addCleanup(matrix_patch.stop)

    def test_poisson_gse_statistics_account_for_kramers_degeneracy(self) -> None:
        ensemble = Poisson(
            num_majoranas=8,
            eigvec_ensemble_flag="GSE",
            seed=314159,
            max_spectral_polynomial_degree=1,
        )
        simulation = SpectralStatisticsSimulation(ensemble=ensemble, realizs=2)
        control = attrs.evolve(ensemble)
        eigenvalue_samples = tuple(control.eigvals_stream(simulation.realizs))
        simulation.execute()

        expected_spacings = tuple(
            np.repeat(np.diff(eigenvalues[::2]) / 2, 2)
            for eigenvalues in eigenvalue_samples
        )
        self.assertTrue(np.all(np.concatenate(expected_spacings) > 0))
        histogram = simulation.raw_buffers.nn_spacings
        np.testing.assert_array_equal(
            histogram.counts, histogram_counts(expected_spacings, bins=histogram.bins)
        )
        self.assertEqual(
            np.sum(histogram.counts),
            simulation.realizs * (simulation.ensemble.dimension - 2),
        )
        for data in simulation:
            if isinstance(data, FormFactorsData):
                self.assertEqual(data.degeneracy, 2)

        form_factors = simulation.raw_buffers.form_factors
        _, second_moment, _ = form_factor_moments(
            eigenvalue_samples, times=form_factors.times / 2
        )
        np.testing.assert_allclose(
            form_factors.form_factor, second_moment / (2 * simulation.realizs)
        )

    def test_seeded_accumulation_unfolding_and_finalization_match_control(self) -> None:
        simulation = SpectralStatisticsSimulation(
            ensemble=build_ensemble(max_degree=2, seed=314159), realizs=2
        )
        control = build_ensemble(max_degree=2, seed=314159)
        initial_rng_state = deepcopy(simulation.ensemble.rng_state)
        cdf_factory = TruncatedPolynomialCDFFactory(
            density=control.spectral_density, degrees=(1, 2)
        )
        eigenvalue_samples = tuple(control.eigvals_stream(realizs=2))
        coefficient_samples = tuple(
            control.spectral_density.compute_variate_coeffs(eigenvalues)
            for eigenvalues in eigenvalue_samples
        )
        returned = simulation.execute()
        self.assertIsNone(returned)
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        self.assertEqual(simulation.ensemble.rng_state, control.rng_state)
        self.assertEqual(simulation.manifest.rng["initial_state"], initial_rng_state)
        self.assertEqual(simulation.manifest.rng["final_state"], control.rng_state)
        assert_coefficient_histograms(
            self, simulation.coefficient_buffers, coefficient_samples
        )
        np.testing.assert_array_equal(
            simulation.raw_buffers.levels.counts,
            histogram_counts(eigenvalue_samples, bins=simulation.raw_buffers.levels.bins),
        )
        raw_spacing_samples = tuple(
            nearest_neighbor_spacings(eigenvalues) for eigenvalues in eigenvalue_samples
        )
        np.testing.assert_array_equal(
            simulation.raw_buffers.nn_spacings.counts,
            histogram_counts(
                raw_spacing_samples, bins=simulation.raw_buffers.nn_spacings.bins
            ),
        )
        weight_samples = tuple(
            unfold_values(
                eigenvalues,
                cdf=control.spectral_density.weight_cdf,
                dimension=control.dimension,
            )
            for eigenvalues in eigenvalue_samples
        )
        np.testing.assert_array_equal(
            simulation.wgt_unfolded_buffers.levels.counts,
            histogram_counts(
                weight_samples, bins=simulation.wgt_unfolded_buffers.levels.bins
            ),
        )
        _, _, expected_single_form_factor = form_factor_moments(
            weight_samples, times=simulation.wgt_unfolded_buffers.form_factors.times
        )
        np.testing.assert_allclose(
            simulation.wgt_unfolded_buffers.form_factors.single_realiz_form_factor,
            expected_single_form_factor,
        )
        variate_samples: list[list[np.ndarray[tuple[int], np.dtype[np.floating]]]] = [
            [],
            [],
        ]
        for eigenvalues, coefficients in zip(
            eigenvalue_samples, coefficient_samples, strict=True
        ):
            variate_cdfs = cdf_factory.build_interpolators_from_coeffs(coefficients)
            for index, cdf in enumerate(variate_cdfs):
                variate_samples[index].append(
                    unfold_values(eigenvalues, cdf=cdf, dimension=control.dimension)
                )
        for buffers, expected_samples in zip(
            simulation.var_unfolded_buffers, variate_samples, strict=True
        ):
            np.testing.assert_array_equal(
                buffers.levels.counts,
                histogram_counts(tuple(expected_samples), bins=buffers.levels.bins),
            )
            _, _, expected_single_form_factor = form_factor_moments(
                tuple(expected_samples), times=buffers.form_factors.times
            )
            np.testing.assert_allclose(
                buffers.form_factors.single_realiz_form_factor,
                expected_single_form_factor,
            )
        raw_form_factors = simulation.raw_buffers.form_factors
        expected_first_moment, expected_second_moment, expected_single_form_factor = (
            form_factor_moments(eigenvalue_samples, times=raw_form_factors.times)
        )
        np.testing.assert_allclose(raw_form_factors.first_moment, expected_first_moment)
        np.testing.assert_allclose(raw_form_factors.second_moment, expected_second_moment)
        np.testing.assert_allclose(
            raw_form_factors.single_realiz_form_factor, expected_single_form_factor
        )
        np.testing.assert_allclose(
            raw_form_factors.form_factor, expected_second_moment / simulation.realizs
        )
        np.testing.assert_allclose(
            raw_form_factors.connected_form_factor,
            (
                raw_form_factors.form_factor
                - np.abs(expected_first_moment / simulation.realizs) ** 2
            )
            * (simulation.realizs / (simulation.realizs - 1)),
            atol=1e-15,
        )
        for data in simulation:
            if isinstance(data, Histogram) and np.sum(data.counts):
                np.testing.assert_allclose(
                    data.histogram,
                    data.counts / (np.sum(data.counts) * np.diff(data.bins)),
                )
