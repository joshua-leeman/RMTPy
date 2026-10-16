import unittest
from copy import deepcopy
from typing import cast, override
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.resonance_statistics import ResonanceStatisticsSimulation
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
)
from rmtpy.simulations.resonance_statistics.resonance_histogram import ResonanceHistogram
from rmtpy.simulations.resonance_statistics.width_histogram import WidthHistogram
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    unfold_values,
    unfold_widths,
)
from tests.support import (
    ComplexArray,
    bounded_test_matrix,
    build_compound,
    histogram_counts,
)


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
            raw.form_factors.single_realiz_form_factor, np.abs(raw_moment) ** 2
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
            raw_form_factors.single_realiz_form_factor, np.abs(first_raw_moment) ** 2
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
            weight_form_factors.single_realiz_form_factor,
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
                buffers.form_factors.single_realiz_form_factor,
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
