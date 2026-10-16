import unittest
from copy import deepcopy
from pathlib import Path
from typing import cast, override
from unittest.mock import patch

import attrs
import numpy as np
from scipy.interpolate import PchipInterpolator

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations import (
    SpectralStatisticsSimulation,
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.base_simulation import ExecutionState
from rmtpy.simulations.histograms import Histogram
from rmtpy.simulations.partial_widths_statistics import PartialWidthsStatisticsSimulation
from rmtpy.simulations.partial_widths_statistics.partial_width_histogram import (
    PartialWidthHistogram,
)
from rmtpy.simulations.partial_widths_statistics.total_width_histogram import (
    TotalWidthHistogram,
)
from rmtpy.simulations.resonance_statistics import ResonanceStatisticsSimulation
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
)
from rmtpy.simulations.resonance_statistics.resonance_histogram import ResonanceHistogram
from rmtpy.simulations.resonance_statistics.width_histogram import WidthHistogram
from rmtpy.simulations.statistics import (
    nearest_neighbor_spacings,
    project_realization_cross_products,
)
from rmtpy.simulations.time_delay_statistics import TimeDelayStatisticsSimulation
from rmtpy.simulations.time_delay_statistics.time_delay_statistics_simulation import (
    unfold_time_delays,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsData,
)
from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
    WeisskopfEstimateData,
)
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    unfold_values,
    unfold_widths,
)
from tests.support import (
    FAMILIES,
    ComplexArray,
    FloatVector,
    bounded_test_matrix,
    build_compound,
    build_ensemble,
    build_simulation,
    histogram_counts,
    simulation_ensemble,
)

type RealCurve = np.ndarray[tuple[int], np.dtype[np.floating]]
type ComplexCurve = np.ndarray[tuple[int], np.dtype[np.complexfloating]]
type RealRealizations = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexRealizations = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
type RealChannelRealizations = np.ndarray[tuple[int, int, int], np.dtype[np.floating]]
type ComplexChannelRealizations = np.ndarray[
    tuple[int, int, int], np.dtype[np.complexfloating]
]
type SelectedWidthHistogram = PartialWidthHistogram | TotalWidthHistogram
type TransmissionData = TransmissionCoefficientsData | WeisskopfEstimateData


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
    single_realization_form_factor = np.zeros(len(times), dtype=np.float64)
    for index, sample in enumerate(samples):
        contribution = cast(
            ComplexArray,
            np.sum(np.exp(-1j * np.outer(sample, times)), axis=0) / len(sample),
        )
        first_moment += contribution
        second_moment += np.abs(contribution) ** 2
        if index == 0:
            single_realization_form_factor[:] = np.abs(contribution) ** 2
    return (first_moment, second_moment, single_realization_form_factor)


def histogram2d_counts(
    x_values: np.ndarray[tuple[int], np.dtype[np.floating]],
    y_values: np.ndarray[tuple[int], np.dtype[np.floating]],
    *,
    histogram: ComplexEnergyHistogram,
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    counts = np.zeros_like(histogram.counts)
    x_indices = np.searchsorted(histogram.x_bins, x_values, side="right") - 1
    y_indices = np.searchsorted(histogram.y_bins, y_values, side="right") - 1
    valid = (
        (x_indices >= 0)
        & (x_indices < counts.shape[0])
        & (y_indices >= 0)
        & (y_indices < counts.shape[1])
    )
    np.add.at(counts, (x_indices[valid], y_indices[valid]), 1)
    return counts


def as_energy_argument(value: object) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    return cast(np.ndarray[tuple[int], np.dtype[np.floating]], value)


def selected_width_histograms(
    simulation: PartialWidthsStatisticsSimulation,
) -> tuple[SelectedWidthHistogram, ...]:
    return cast(tuple[SelectedWidthHistogram, ...], tuple(simulation))


def scattering_matrix(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    diagonal: tuple[complex, complex],
) -> np.ndarray[tuple[int, int, int], np.dtype[np.complexfloating]]:
    matrices = np.zeros((len(energies), 2, 2), dtype=np.complex128)
    matrices[:, 0, 0] = diagonal[0]
    matrices[:, 1, 1] = diagonal[1]
    return matrices


def transmission_data(
    simulation: TransmissionCoefficientsSimulation,
) -> tuple[TransmissionData, ...]:
    return cast(tuple[TransmissionData, ...], tuple(simulation))


def accumulate_transmission(
    scattering_amplitudes: ComplexRealizations | RealRealizations,
) -> TransmissionCoefficientsData:
    transmission = TransmissionCoefficientsData.create(
        energies=np.array([-1.0, 0.0, 1.0]), channel_index=0
    )
    for amplitudes in scattering_amplitudes:
        transmission.add_scattering_diagonal(amplitudes.astype(np.complex128))
    transmission.compute_statistics()
    return transmission


def accumulate_weisskopf(
    scattering_amplitudes: ComplexChannelRealizations,
) -> WeisskopfEstimateData:
    weisskopf = WeisskopfEstimateData.create(
        energies=np.array([-1.0, 0.0, 1.0]),
        mean_level_spacings=np.array([np.nan, 1.0, 2.0]),
        num_open_channels=2,
    )
    for amplitudes in scattering_amplitudes:
        weisskopf.add_scattering_diagonal(amplitudes)
    weisskopf.compute_statistics()
    return weisskopf


class SpectralSamplingTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        matrix_patch = patch(
            "rmtpy.ensembles.goe.build_goe_matrix", new=bounded_test_matrix
        )
        _ = matrix_patch.start()
        self.addCleanup(matrix_patch.stop)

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
        for degree, histogram in enumerate(simulation.coefficient_buffers, start=1):
            expected_samples = tuple(
                coefficients[degree : degree + 1] for coefficients in coefficient_samples
            )
            expected_coefficients = np.concatenate(expected_samples)
            self.assertEqual(histogram.realizs, simulation.realizs)
            np.testing.assert_array_equal(
                histogram.counts, histogram_counts(expected_samples, bins=histogram.bins)
            )
            self.assertEqual(
                np.sum(histogram.counts) + histogram.underflow + histogram.overflow,
                simulation.realizs,
            )
            self.assertEqual(
                histogram.underflow,
                int(
                    np.count_nonzero(
                        expected_coefficients < cast(np.floating, histogram.bins[0])
                    )
                ),
            )
            self.assertEqual(
                histogram.overflow,
                int(
                    np.count_nonzero(
                        expected_coefficients >= cast(np.floating, histogram.bins[-1])
                    )
                ),
            )
            self.assertAlmostEqual(
                np.sum(histogram.histogram * np.diff(histogram.bins)),
                1.0 if np.sum(histogram.counts) else 0.0,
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
            simulation.wgt_unfolded_buffers.form_factors.single_realization_form_factor,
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
                buffers.form_factors.single_realization_form_factor,
                expected_single_form_factor,
            )
        raw_form_factors = simulation.raw_buffers.form_factors
        expected_first_moment, expected_second_moment, expected_single_form_factor = (
            form_factor_moments(eigenvalue_samples, times=raw_form_factors.times)
        )
        np.testing.assert_allclose(raw_form_factors.first_moment, expected_first_moment)
        np.testing.assert_allclose(raw_form_factors.second_moment, expected_second_moment)
        np.testing.assert_allclose(
            raw_form_factors.single_realization_form_factor, expected_single_form_factor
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


class ResonanceSamplingTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        matrix_patch = patch(
            "rmtpy.ensembles.goe.build_goe_matrix", new=bounded_test_matrix
        )
        _ = matrix_patch.start()
        self.addCleanup(matrix_patch.stop)

    def test_poles_are_accumulated_and_finalized_in_raw_and_weight_buffers(self) -> None:
        simulation = ResonanceStatisticsSimulation(compound=build_compound(), realizs=1)
        poles = np.array([-0.5 - 0.1j, 0.25 - 0.4j], dtype=np.complex128)
        resonance_centers = poles.real
        resonance_widths = -2 * poles.imag
        ensemble = simulation.compound.ensemble
        with patch.object(
            CompoundEnsemble, "resonances_stream", return_value=iter((poles,))
        ):
            returned = simulation.execute()
        self.assertIsNone(returned)
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        raw = simulation.raw_buffers
        np.testing.assert_array_equal(
            raw.resonance_centers.counts,
            histogram_counts((resonance_centers,), bins=raw.resonance_centers.bins),
        )
        np.testing.assert_array_equal(
            raw.resonance_widths.counts,
            histogram_counts(
                (resonance_widths / ensemble.spectral_radius,),
                bins=raw.resonance_widths.bins,
            ),
        )
        np.testing.assert_array_equal(
            raw.nn_spacings.counts,
            histogram_counts((np.array([0.75]),), bins=raw.nn_spacings.bins),
        )
        np.testing.assert_array_equal(
            raw.complex_energies.counts,
            histogram2d_counts(
                resonance_centers / ensemble.spectral_radius,
                resonance_widths / ensemble.spectral_radius,
                histogram=raw.complex_energies,
            ),
        )
        self.assertAlmostEqual(float(np.sum(raw.complex_energies.histogram)), 1.0)
        raw_moment = cast(
            ComplexArray,
            np.mean(
                np.exp(-1j * np.outer(resonance_centers, raw.form_factors.times)), axis=0
            ),
        )
        np.testing.assert_allclose(raw.form_factors.first_moment, raw_moment)
        np.testing.assert_allclose(raw.form_factors.form_factor, np.abs(raw_moment) ** 2)
        np.testing.assert_allclose(
            raw.form_factors.single_realization_form_factor, np.abs(raw_moment) ** 2
        )
        np.testing.assert_allclose(raw.form_factors.connected_form_factor, 0.0)
        weight_cdf = simulation.compound.resonance_density.weight_cdf
        unfolded_centers = unfold_values(
            resonance_centers, cdf=weight_cdf, dimension=ensemble.dimension
        )
        unfolded_widths = unfold_widths(
            resonance_widths,
            centers=resonance_centers,
            cdf=weight_cdf,
            dimension=ensemble.dimension,
        )
        weight = simulation.wgt_unfolded_buffers
        np.testing.assert_array_equal(
            weight.resonance_centers.counts,
            histogram_counts((unfolded_centers,), bins=weight.resonance_centers.bins),
        )
        np.testing.assert_array_equal(
            weight.resonance_widths.counts,
            histogram_counts((unfolded_widths,), bins=weight.resonance_widths.bins),
        )
        np.testing.assert_array_equal(
            weight.complex_energies.counts,
            histogram2d_counts(
                resonance_centers / ensemble.spectral_radius,
                unfolded_widths,
                histogram=weight.complex_energies,
            ),
        )
        self.assertAlmostEqual(float(np.sum(weight.complex_energies.histogram)), 1.0)
        for data in simulation:
            if isinstance(data, (ResonanceHistogram, WidthHistogram)) and np.sum(
                data.counts
            ):
                np.testing.assert_allclose(
                    data.histogram,
                    data.counts / (np.sum(data.counts) * np.diff(data.bins)),
                )

    def test_seeded_sampling_and_unfolding_match_control(self) -> None:
        simulation = ResonanceStatisticsSimulation(
            compound=build_compound(max_degree=2, seed=314159), realizs=2
        )
        control = build_compound(max_degree=2, seed=314159)
        initial_rng_state = deepcopy(simulation.compound.rng_state)
        control_factory = TruncatedPolynomialCDFFactory(
            density=control.resonance_density, degrees=(1, 2)
        )
        poles_samples = tuple(control.resonances_stream(realizs=2))
        resonance_center_samples = tuple(poles.real for poles in poles_samples)
        resonance_width_samples = tuple(-2 * poles.imag for poles in poles_samples)
        simulation.execute()
        self.assertEqual(simulation.compound.rng_state, control.rng_state)
        self.assertEqual(simulation.manifest.rng["initial_state"], initial_rng_state)
        self.assertEqual(simulation.manifest.rng["final_state"], control.rng_state)
        coefficient_samples = tuple(
            control.resonance_density.compute_variate_coeffs(resonance_centers)
            for resonance_centers in resonance_center_samples
        )
        raw_form_factors = simulation.raw_buffers.form_factors
        first_raw_moment = cast(
            ComplexArray,
            np.mean(
                np.exp(
                    -1j * np.outer(resonance_center_samples[0], raw_form_factors.times)
                ),
                axis=0,
            ),
        )
        np.testing.assert_allclose(
            raw_form_factors.single_realization_form_factor, np.abs(first_raw_moment) ** 2
        )
        weight_form_factors = simulation.wgt_unfolded_buffers.form_factors
        first_weight_centers = unfold_values(
            resonance_center_samples[0],
            cdf=control.resonance_density.weight_cdf,
            dimension=control.ensemble.dimension,
        )
        first_weight_moment = cast(
            ComplexArray,
            np.mean(
                np.exp(-1j * np.outer(first_weight_centers, weight_form_factors.times)),
                axis=0,
            ),
        )
        np.testing.assert_allclose(
            weight_form_factors.single_realization_form_factor,
            np.abs(first_weight_moment) ** 2,
        )
        first_variate_cdfs = control_factory.build_interpolators_from_coeffs(
            coefficient_samples[0]
        )
        for cdf, buffers in zip(
            first_variate_cdfs, simulation.var_unfolded_buffers, strict=True
        ):
            first_variate_centers = unfold_values(
                resonance_center_samples[0], cdf=cdf, dimension=control.ensemble.dimension
            )
            first_variate_moment = cast(
                ComplexArray,
                np.mean(
                    np.exp(
                        -1j * np.outer(first_variate_centers, buffers.form_factors.times)
                    ),
                    axis=0,
                ),
            )
            np.testing.assert_allclose(
                buffers.form_factors.single_realization_form_factor,
                np.abs(first_variate_moment) ** 2,
            )
        for degree, histogram in enumerate(simulation.coefficient_buffers, start=1):
            expected_samples = tuple(
                coefficients[degree : degree + 1] for coefficients in coefficient_samples
            )
            expected_coefficients = np.concatenate(expected_samples)
            self.assertEqual(histogram.realizs, simulation.realizs)
            np.testing.assert_array_equal(
                histogram.counts, histogram_counts(expected_samples, bins=histogram.bins)
            )
            self.assertEqual(
                np.sum(histogram.counts) + histogram.underflow + histogram.overflow,
                simulation.realizs,
            )
            self.assertEqual(
                histogram.underflow,
                int(
                    np.count_nonzero(
                        expected_coefficients < cast(np.floating, histogram.bins[0])
                    )
                ),
            )
            self.assertEqual(
                histogram.overflow,
                int(
                    np.count_nonzero(
                        expected_coefficients >= cast(np.floating, histogram.bins[-1])
                    )
                ),
            )
            self.assertAlmostEqual(
                np.sum(histogram.histogram * np.diff(histogram.bins)),
                1.0 if np.sum(histogram.counts) else 0.0,
            )
        variate_samples: list[list[np.ndarray]] = [[], []]
        for resonance_centers, resonance_widths, coefficients in zip(
            resonance_center_samples,
            resonance_width_samples,
            coefficient_samples,
            strict=True,
        ):
            variate_cdfs = control_factory.build_interpolators_from_coeffs(coefficients)
            for index, cdf in enumerate(variate_cdfs):
                variate_samples[index].append(
                    unfold_widths(
                        resonance_widths,
                        centers=resonance_centers,
                        cdf=cdf,
                        dimension=control.ensemble.dimension,
                    )
                )
        for buffers, unfolded_width_samples in zip(
            simulation.var_unfolded_buffers, variate_samples, strict=True
        ):
            np.testing.assert_array_equal(
                buffers.resonance_widths.counts,
                histogram_counts(
                    tuple(unfolded_width_samples), bins=buffers.resonance_widths.bins
                ),
            )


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


class WidthRoutingTests(unittest.TestCase):
    def test_partial_and_total_widths_are_accumulated_and_finalized(self) -> None:
        simulation = PartialWidthsStatisticsSimulation(
            compound=build_compound(),
            width_indices=((0, 0), (1, 0), (1, 1), (0,), (1,)),
            realizs=2,
        )
        initial_bins = tuple(
            histogram.bins.copy() for histogram in selected_width_histograms(simulation)
        )
        samples = (
            np.array([[2.0, 4.0], [6.0, 8.0]]),
            np.array([[4.0, 8.0], [12.0, 16.0]]),
        )
        with patch.object(
            CompoundEnsemble, "partial_widths_stream", return_value=iter(samples)
        ):
            returned = simulation.execute()
        self.assertIsNone(returned)
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        raw_values = ((2.0, 4.0), (6.0, 12.0), (8.0, 16.0), (6.0, 12.0), (14.0, 28.0))
        expected_means = (3.0, 9.0, 12.0, 9.0, 21.0)
        for histogram, bins, values, expected_mean in zip(
            selected_width_histograms(simulation),
            initial_bins,
            raw_values,
            expected_means,
            strict=True,
        ):
            expected_counts = histogram_counts(
                (np.asarray(values, dtype=np.float64),), bins=bins
            )
            np.testing.assert_array_equal(histogram.counts, expected_counts)
            np.testing.assert_allclose(histogram.bins, bins / expected_mean)
            np.testing.assert_allclose(
                histogram.histogram,
                expected_counts / (np.sum(expected_counts) * np.diff(histogram.bins)),
            )
            self.assertEqual(histogram.realizs, 2)
            self.assertEqual(histogram.average_width, expected_mean)

    def test_invalid_average_width_is_terminal_and_does_not_rescale_bins(self) -> None:
        for invalid_width in (0.0, np.nan, np.inf):
            with self.subTest(invalid_width=invalid_width):
                simulation = PartialWidthsStatisticsSimulation(
                    compound=build_compound(), width_indices=((0, 0), (0,)), realizs=1
                )
                initial_bins = tuple(
                    histogram.bins.copy()
                    for histogram in selected_width_histograms(simulation)
                )
                sample = np.full((2, 2), invalid_width)
                with (
                    patch.object(
                        CompoundEnsemble,
                        "partial_widths_stream",
                        return_value=iter((sample,)),
                    ),
                    self.assertRaises(ValueError),
                ):
                    simulation.execute()
                self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
                for histogram, bins in zip(
                    selected_width_histograms(simulation), initial_bins, strict=True
                ):
                    np.testing.assert_array_equal(histogram._raw_bins, bins)
                with self.assertRaises(RuntimeError):
                    simulation.execute()
                with self.assertRaises(RuntimeError):
                    _ = simulation.save()
                with self.assertRaises(RuntimeError):
                    simulation.plot(Path("unused"))


class TransmissionRoutingTests(unittest.TestCase):
    def test_complex_average_precedes_modulus_and_routes_selected_channels(self) -> None:
        simulation = TransmissionCoefficientsSimulation(
            compound=build_compound(), channel_indices=(1, 0), realizs=2
        )
        first = scattering_matrix(simulation.energies, (1.0, 0.5 + 0.5j))
        second = scattering_matrix(simulation.energies, (-1.0, -0.5 + 0.5j))
        with patch.object(
            CompoundEnsemble,
            "scattering_matrix_stream",
            return_value=iter(((first, np.empty(0)), (second, np.empty(0)))),
        ):
            returned = simulation.execute()
        self.assertIsNone(returned)
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        channel_one, channel_zero = tuple(simulation.transmission_coefficient_buffers)
        np.testing.assert_allclose(channel_one.average_scattering_diagonal, 0.5j)
        np.testing.assert_allclose(channel_one.transmission_coefficients, 0.75)
        np.testing.assert_allclose(channel_zero.average_scattering_diagonal, 0.0)
        np.testing.assert_allclose(channel_zero.transmission_coefficients, 1.0)
        np.testing.assert_allclose(
            simulation.weisskopf_estimate_buffer.average_scattering_diagonal,
            np.tile((0.0, 0.5j), (len(simulation.energies), 1)),
        )
        np.testing.assert_allclose(
            simulation.weisskopf_estimate_buffer.transmission_coefficients,
            np.tile((1.0, 0.75), (len(simulation.energies), 1)),
        )
        self.assertTrue(all(data.realizs == 2 for data in transmission_data(simulation)))

    def test_weisskopf_uses_all_channels_and_preserves_undefined_density(self) -> None:
        compound = build_compound()
        density = np.ones(500, dtype=np.float64)
        density[:3] = (0.0, -1.0, np.nan)
        with patch.object(
            type(compound.ensemble.spectral_density), "weight_pdf", return_value=density
        ):
            simulation = TransmissionCoefficientsSimulation(
                compound=compound, channel_indices=(0,), realizs=1
            )
            _ = simulation.weisskopf_estimate_buffer
        matrices = scattering_matrix(simulation.energies, (0.5, 0.0))
        with patch.object(
            CompoundEnsemble,
            "scattering_matrix_stream",
            return_value=iter(((matrices, np.empty(0)),)),
        ):
            simulation.execute()
        weisskopf = simulation.weisskopf_estimate_buffer
        np.testing.assert_allclose(
            weisskopf.transmission_coefficients,
            np.tile((0.75, 1.0), (len(simulation.energies), 1)),
        )
        self.assertTrue(np.all(np.isnan(weisskopf.mean_level_spacings[:3])))
        self.assertTrue(np.all(np.isnan(weisskopf.weisskopf_estimate[:3])))
        expected_spacing = 1.0 / simulation.compound.ensemble.dimension
        np.testing.assert_allclose(weisskopf.mean_level_spacings[3:], expected_spacing)
        np.testing.assert_allclose(
            weisskopf.weisskopf_estimate[3:], expected_spacing * 1.75 / 2.0
        )


class ScatteringUncertaintyTests(unittest.TestCase):
    def test_transmission_delta_uses_complex_covariance_and_detects_degeneracy(
        self,
    ) -> None:
        scattering_amplitudes = cast(
            ComplexRealizations,
            np.array([0.4 + 0.1j, 0.5 + 0.2j, 0.6 + 0.25j, 0.45 + 0.12j, 0.55 + 0.2j])[
                :, None
            ]
            * np.ones((1, 3)),
        )
        transmission = accumulate_transmission(scattering_amplitudes)
        mean_amplitude = cast(ComplexCurve, scattering_amplitudes.mean(axis=0))
        paired_influences = cast(
            RealRealizations,
            -2
            * np.real(np.conj(mean_amplitude) * (scattering_amplitudes - mean_amplitude)),
        )
        direct_error = cast(
            RealCurve, cast(RealCurve, np.std(paired_influences, axis=0, ddof=1)) / 5**0.5
        )
        np.testing.assert_allclose(
            transmission.transmission_coefficients_standard_error, direct_error
        )
        np.testing.assert_allclose(
            transmission.transmission_coefficients, 1 - np.abs(mean_amplitude) ** 2
        )
        self.assertTrue(
            np.all(np.isfinite(transmission.transmission_coefficients_standard_error))
        )
        self.assertFalse(
            np.allclose(
                direct_error,
                cast(
                    RealCurve,
                    np.std(1 - np.abs(scattering_amplitudes) ** 2, axis=0, ddof=1),
                )
                / 5**0.5,
            )
        )
        first = accumulate_transmission(scattering_amplitudes[:2])
        first.add_data_contribution(accumulate_transmission(scattering_amplitudes[2:]))
        first.compute_statistics()
        np.testing.assert_allclose(
            first.transmission_coefficients_standard_error, direct_error
        )
        for constant_amplitude in (0j, 0.5 + 0.2j):
            deterministic = accumulate_transmission(np.full((4, 3), constant_amplitude))
            np.testing.assert_array_equal(
                deterministic.transmission_coefficients_standard_error, np.zeros(3)
            )
            self.assertTrue(
                np.all(
                    np.isfinite(deterministic.transmission_coefficients_standard_error)
                )
            )
        for small_mean in (0.0, 0.001):
            degenerate = accumulate_transmission(
                (np.array([0.2, -0.2, 0.2j, -0.2j]) + small_mean)[:, None]
                * np.ones((1, 3))
            )
            self.assertTrue(
                np.all(np.isnan(degenerate.transmission_coefficients_standard_error))
            )
            self.assertFalse(
                np.any(np.isfinite(degenerate.transmission_coefficients_standard_error))
            )
        tangent_only = accumulate_transmission(
            np.array([0.5 + 0.2j, 0.5 - 0.2j])[:, None] * np.ones((1, 3))
        )
        self.assertFalse(
            np.any(np.isfinite(tangent_only.transmission_coefficients_standard_error))
        )
        clipped = accumulate_transmission(np.full((3, 3), 1.1))
        np.testing.assert_array_equal(clipped.transmission_coefficients, np.zeros(3))
        self.assertFalse(
            np.any(np.isfinite(clipped.transmission_coefficients_standard_error))
        )
        for realization_count in (0, 1, 2):
            small_sample = accumulate_transmission(
                np.full((realization_count, 3), 0.5 + 0.2j)
            )
            self.assertEqual(
                bool(
                    np.all(
                        np.isfinite(small_sample.transmission_coefficients_standard_error)
                    )
                ),
                realization_count >= 2,
            )
            self.assertEqual(
                bool(
                    np.all(
                        np.isfinite(small_sample.transmission_coefficients_standard_error)
                    )
                ),
                realization_count >= 2,
            )

    def test_weisskopf_keeps_correlations_and_undefined_spacing(self) -> None:
        amplitudes = np.array(
            [0.4 + 0.1j, 0.5 + 0.2j, 0.6 + 0.25j, 0.45 + 0.12j, 0.55 + 0.2j]
        )
        scattering_diagonals = cast(
            ComplexChannelRealizations, amplitudes[:, None, None] * np.ones((1, 3, 2))
        )
        weisskopf = accumulate_weisskopf(scattering_diagonals)
        mean_amplitudes = cast(ComplexRealizations, scattering_diagonals.mean(axis=0))
        paired_channel_influence = cast(
            RealChannelRealizations,
            -2
            * np.real(
                np.conj(mean_amplitudes) * (scattering_diagonals - mean_amplitudes)
            ),
        )
        paired_error = cast(
            RealCurve,
            cast(
                RealCurve,
                np.std(
                    cast(RealRealizations, paired_channel_influence.sum(axis=2)),
                    axis=0,
                    ddof=1,
                ),
            )
            / 5**0.5
            * np.array([np.nan, 0.5, 1.0]),
        )
        np.testing.assert_allclose(
            weisskopf.weisskopf_estimate_standard_error, paired_error
        )
        independent_channel_error = cast(
            RealCurve,
            np.sqrt(
                cast(
                    RealCurve,
                    np.sum(
                        cast(
                            RealRealizations,
                            np.var(paired_channel_influence, axis=0, ddof=1),
                        ),
                        axis=1,
                    ),
                )
                / 5
            )
            * np.array([np.nan, 0.5, 1.0]),
        )
        self.assertAlmostEqual(
            cast(
                float,
                weisskopf.weisskopf_estimate_standard_error[1]
                / independent_channel_error[1],
            ),
            2**0.5,
        )
        np.testing.assert_array_equal(
            np.isfinite(weisskopf.weisskopf_estimate_standard_error), [False, True, True]
        )
        np.testing.assert_array_equal(
            np.isfinite(weisskopf.weisskopf_estimate_standard_error), [False, True, True]
        )
        self.assertTrue(np.isnan(cast(float, weisskopf.weisskopf_estimate[0])))
        first = accumulate_weisskopf(scattering_diagonals[:1])
        first.add_data_contribution(accumulate_weisskopf(scattering_diagonals[1:]))
        first.compute_statistics()
        np.testing.assert_allclose(first.weisskopf_estimate_standard_error, paired_error)
        scattering_diagonals[:, :, 1] = np.array([0.2, -0.2, 0, 0, 0])[:, None]
        self.assertFalse(
            np.any(
                np.isfinite(
                    accumulate_weisskopf(
                        scattering_diagonals
                    ).weisskopf_estimate_standard_error
                )
            )
        )
        offsets = np.array([-0.1, 0.1, -0.1, 0.1])
        cancelling_channels = cast(
            ComplexChannelRealizations,
            np.stack((0.5 + offsets, 0.5 - offsets), axis=-1)[:, None, :]
            * np.ones((1, 3, 1)),
        ).astype(np.complex128)
        cancellation = accumulate_weisskopf(cancelling_channels)
        self.assertTrue(np.all(np.isnan(cancellation.weisskopf_estimate_standard_error)))
        self.assertFalse(
            np.any(np.isfinite(cancellation.weisskopf_estimate_standard_error))
        )

    def test_packed_channel_covariance_across_numerical_blocks(self) -> None:
        for channel_count in (3, 46):
            with self.subTest(channel_count=channel_count):
                channel_weights = np.linspace(0.5, 1.0, channel_count)
                scattering_diagonals = cast(
                    ComplexChannelRealizations,
                    0.5
                    + 0.2j
                    + np.array([-0.03, -0.01, 0.01, 0.03])[:, None, None]
                    * (1 + 0.5j)
                    * channel_weights[None, None, :]
                    * np.ones((1, 2, 1)),
                )
                data = WeisskopfEstimateData.create(
                    energies=np.array([-1.0, 1.0]),
                    mean_level_spacings=np.array([1.0, 2.0]),
                    num_open_channels=channel_count,
                )
                for diagonal in scattering_diagonals:
                    data.add_scattering_diagonal(diagonal)
                data.compute_statistics()
                mean_amplitudes = cast(
                    ComplexRealizations, scattering_diagonals.mean(axis=0)
                )
                paired_influences = cast(
                    RealRealizations,
                    np.sum(
                        -2
                        * np.real(
                            np.conj(mean_amplitudes)
                            * (scattering_diagonals - mean_amplitudes)
                        ),
                        axis=2,
                    ),
                )
                direct_error = cast(
                    RealCurve,
                    cast(RealCurve, np.std(paired_influences, axis=0, ddof=1))
                    / 2
                    * np.array([0.5, 1.0]),
                )
                np.testing.assert_allclose(
                    data.weisskopf_estimate_standard_error, direct_error, rtol=1e-13
                )

    def test_invalid_summary_shapes_and_covariance_are_rejected(self) -> None:
        data = accumulate_transmission(np.full((3, 3), 0.5 + 0.2j))
        for products in (-np.ones((3, 3)), np.zeros((2, 3)), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                _ = attrs.evolve(data, realization_centered_cross_products=products)
        with self.assertRaises(ValueError):
            _ = project_realization_cross_products(
                np.array([[1.0, 2.0, 1.0]]), np.array([[1.0, -1.0]])
            )
        np.testing.assert_array_equal(
            project_realization_cross_products(
                np.array([[1.0, 1.0 + np.finfo(float).eps, 1.0]]), np.array([[1.0, -1.0]])
            ),
            [0.0],
        )


class SimulationWorkflowTests(unittest.TestCase):
    def test_every_family_runs_with_real_goe_and_syk_sources(self) -> None:
        for family in FAMILIES:
            for source in ("GOE", "SYK"):
                with self.subTest(family=family, source=source):
                    simulation = build_simulation(family, source=source)
                    ensemble = simulation_ensemble(simulation)
                    initial_state = deepcopy(ensemble.rng_state)
                    self.assertEqual(simulation.execution_state, ExecutionState.NEW)
                    simulation.execute()
                    self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
                    self.assertEqual(
                        simulation.manifest.rng["initial_state"], initial_state
                    )
                    self.assertEqual(
                        simulation.manifest.rng["final_state"], ensemble.rng_state
                    )
                    self.assertNotEqual(initial_state, ensemble.rng_state)
                    self.assertTrue(all(data.realizs == 3 for data in simulation))
                    if isinstance(
                        simulation,
                        (
                            SpectralStatisticsSimulation,
                            ResonanceStatisticsSimulation,
                            TimeDelayStatisticsSimulation,
                        ),
                    ):
                        self.assertEqual(
                            tuple(
                                buffers.polynomial_degree
                                for buffers in simulation.var_unfolded_buffers
                            ),
                            (1, 2),
                        )
                        self.assertEqual(
                            {data.unfolding for data in simulation},
                            {"raw", "weight", "variate"},
                        )
                    with self.assertRaises(RuntimeError):
                        simulation.execute()

    def test_lifecycle_rejects_unexecuted_and_failed_workflows(self) -> None:
        for family in FAMILIES:
            with self.subTest(family=family):
                simulation = build_simulation(family, max_degree=0)
                with self.assertRaises(RuntimeError):
                    _ = simulation.save()
                with self.assertRaises(RuntimeError):
                    simulation.plot(Path("unused"))
                with (
                    patch.object(
                        type(simulation),
                        "_execute",
                        side_effect=RuntimeError("sampling failed"),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    simulation.execute()
                self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
                for action in (
                    simulation.execute,
                    simulation.save,
                    lambda current=simulation: current.plot(Path("unused")),
                ):
                    with self.assertRaises(RuntimeError):
                        _ = action()

    def test_degree_zero_and_window_fractions_control_buffers(self) -> None:
        from rmtpy.simulations.spectral_statistics.spectral_form_factors import (
            FormFactorsData,
        )

        for family in ("spectral", "resonance"):
            simulation = build_simulation(family, max_degree=0)
            assert isinstance(
                simulation, (SpectralStatisticsSimulation, ResonanceStatisticsSimulation)
            )
            simulation.execute()
            self.assertEqual(simulation.var_unfolded_buffers, ())
            self.assertEqual(simulation.coefficient_buffers, ())
            self.assertEqual({data.unfolding for data in simulation}, {"raw", "weight"})
            ensemble = simulation_ensemble(simulation)
            for data in simulation:
                if isinstance(data, FormFactorsData):
                    self.assertEqual(data.degeneracy, ensemble.eigval_degeneracy)
                    if data.gaussian_window_width is not None:
                        self.assertAlmostEqual(
                            data.gaussian_window_width, 0.2 * ensemble.dimension
                        )
            for fraction in (0.0, -0.1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    _ = attrs.evolve(simulation, gaussian_window_width_fraction=fraction)

    def test_selection_and_energy_validation_preserve_input_ownership(self) -> None:
        compound = build_compound()
        for indices in ((), ((0, 0), (0, 0)), ((0, 0, 0),), ((2,),), ((0, 2),)):
            with self.subTest(width_indices=indices), self.assertRaises(ValueError):
                _ = PartialWidthsStatisticsSimulation(
                    compound=compound, width_indices=indices, realizs=1
                )
        selected = PartialWidthsStatisticsSimulation(
            compound=compound, width_indices=([1], [0, 0]), realizs=1
        )
        self.assertEqual(selected.width_indices, ((1,), (0, 0)))
        for indices in ((), (0, 0), (-1,), (2,)):
            with self.subTest(channel_indices=indices), self.assertRaises(ValueError):
                _ = TransmissionCoefficientsSimulation(
                    compound=compound, channel_indices=indices, realizs=1
                )
        for indices in (True, 0.5, (0, 1.0)):
            with self.subTest(channel_indices=indices), self.assertRaises(TypeError):
                _ = TransmissionCoefficientsSimulation(
                    compound=compound, channel_indices=indices, realizs=1
                )
        ordered = TransmissionCoefficientsSimulation(
            compound=compound, channel_indices=np.array([1, 0]), realizs=1
        )
        self.assertEqual(ordered.channel_indices, (1, 0))
        energies = np.array([-0.25, 0.25])
        delays = TimeDelayStatisticsSimulation(
            compound=compound, energies=energies, realizs=1
        )
        energies[0] = -1.0
        np.testing.assert_array_equal(delays.energies, [-0.25, 0.25])
        for invalid in ((), ((0.0, 0.1),), (np.nan,), (np.inf,), (0.1, 0.1)):
            with self.subTest(energies=invalid), self.assertRaises(ValueError):
                _ = TimeDelayStatisticsSimulation(
                    compound=compound, energies=as_energy_argument(invalid), realizs=1
                )
        for family in FAMILIES:
            with self.subTest(family=family), self.assertRaises(ValueError):
                _ = build_simulation(family, realizs=0)

    def test_malformed_scattering_stream_fails_execution(self) -> None:
        simulation = TransmissionCoefficientsSimulation(
            compound=build_compound(), channel_indices=(0,), realizs=1
        )
        matrices = np.zeros((len(simulation.energies), 1, 1), dtype=np.complex128)
        with (
            patch.object(
                CompoundEnsemble,
                "scattering_matrix_stream",
                return_value=iter(((matrices, np.empty(0)),)),
            ),
            self.assertRaises(ValueError),
        ):
            simulation.execute()
        self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
