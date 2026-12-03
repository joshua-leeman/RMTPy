import unittest
from copy import deepcopy
from typing import override
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
)
from rmtpy.simulations.resonance_statistics.resonance_histogram import ResonanceHistogram
from rmtpy.simulations.resonance_statistics.width_histogram import WidthHistogram
from rmtpy.simulations.unfolding import (
    unfold_values,
)
from tests.support import (
    assert_coefficient_histograms,
    bounded_test_matrix,
    build_compound,
    build_resonance_simulation,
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
        simulation = build_resonance_simulation(compound=build_compound(), realizs=1)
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
                (
                    resonance_widths
                    * ensemble.dimension
                    * ensemble.spectral_density.weight_pdf(resonance_centers)
                    / simulation.raw_transmission_theory.evaluate(
                        resonance_centers, compound=simulation.compound
                    ),
                ),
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
                resonance_widths
                * ensemble.dimension
                * ensemble.spectral_density.weight_pdf(resonance_centers),
                histogram=raw.complex_energies,
            ),
        )
        self.assertAlmostEqual(float(np.sum(raw.complex_energies.histogram)), 1.0)
        data = raw.form_factors
        expected = np.mean(np.exp(-1j * resonance_centers[:, None] * data.times), axis=0)
        np.testing.assert_allclose(data.form_factor, abs(expected) ** 2)
        np.testing.assert_array_equal(data.connected_form_factor, 0)
        self.assertTrue(hasattr(simulation.wgt_unfolded_buffers, "form_factors"))
        weight_cdf = simulation.compound.resonance_density.weight_cdf
        unfolded_centers = unfold_values(
            resonance_centers, cdf=weight_cdf, dimension=ensemble.dimension
        )
        weight = simulation.wgt_unfolded_buffers
        np.testing.assert_array_equal(
            weight.resonance_centers.counts,
            histogram_counts((unfolded_centers,), bins=weight.resonance_centers.bins),
        )
        self.assertFalse(hasattr(weight, "resonance_widths"))
        self.assertFalse(hasattr(weight, "complex_energies"))
        self.assertFalse(hasattr(weight.resonance_centers, "open_spectrum"))
        self.assertFalse(hasattr(weight, "resonance_spectrum"))
        for data in simulation:
            if isinstance(data, (ResonanceHistogram, WidthHistogram)) and np.sum(
                data.counts
            ):
                np.testing.assert_allclose(
                    data.histogram,
                    data.counts
                    / (
                        (
                            data.eligible_count
                            if isinstance(data, WidthHistogram)
                            else np.sum(data.counts)
                        )
                        * np.diff(data.bins)
                    ),
                )

    def test_seeded_sampling_and_unfolding_match_control(self) -> None:
        simulation = build_resonance_simulation(
            compound=build_compound(max_degree=2, seed=314159), realizs=2
        )
        control = build_compound(max_degree=2, seed=314159)
        initial_rng_state = deepcopy(simulation.compound.rng_state)
        poles_samples = tuple(control.resonances_stream(realizs=2))
        resonance_center_samples = tuple(poles.real for poles in poles_samples)
        simulation.execute()
        self.assertEqual(simulation.compound.rng_state, control.rng_state)
        self.assertEqual(simulation.manifest.rng["initial_state"], initial_rng_state)
        self.assertEqual(simulation.manifest.rng["final_state"], control.rng_state)
        coefficient_samples = tuple(
            control.resonance_density.compute_variate_coeffs(resonance_centers)
            for resonance_centers in resonance_center_samples
        )
        self.check_form_factors(
            simulation.raw_buffers.form_factors, resonance_center_samples
        )
        weight_samples = tuple(
            unfold_values(
                centers,
                cdf=control.resonance_density.weight_cdf,
                dimension=control.ensemble.dimension,
            )
            for centers in resonance_center_samples
        )
        weight = simulation.wgt_unfolded_buffers
        self.check_form_factors(weight.form_factors, weight_samples)
        self.check_form_factors(weight.gaussian_windowed_form_factors, weight_samples)
        for index, buffers in enumerate(simulation.var_unfolded_buffers):
            samples = tuple(
                unfold_values(
                    centers,
                    cdf=simulation._cdf_factory.build_interpolators_from_coeffs(coeffs)[
                        index
                    ],
                    dimension=control.ensemble.dimension,
                )
                for centers, coeffs in zip(
                    resonance_center_samples, coefficient_samples, strict=True
                )
            )
            self.check_form_factors(buffers.form_factors, samples)
            self.check_form_factors(buffers.gaussian_windowed_form_factors, samples)
        assert_coefficient_histograms(
            self, simulation.coefficient_buffers, coefficient_samples
        )
        for buffers in simulation.var_unfolded_buffers:
            self.assertFalse(hasattr(buffers, "resonance_widths"))
            self.assertFalse(hasattr(buffers, "complex_energies"))
            self.assertFalse(hasattr(buffers.resonance_centers, "open_spectrum"))
            self.assertFalse(hasattr(buffers, "resonance_spectrum"))

    def check_form_factors(self, data, samples):
        weights = [
            np.ones(len(s))
            if data.gaussian_window_width is None
            else np.exp(-0.5 * (s / data.gaussian_window_width) ** 2)
            for s in samples
        ]
        amplitudes = np.asarray(
            [
                np.sum(
                    w[:, None] * np.exp(-1j * s[:, None] * data.times / data.degeneracy),
                    axis=0,
                )
                / (
                    (len(s) if data.gaussian_window_width is None else data.dimension)
                    * np.sqrt(data.degeneracy)
                )
                for s, w in zip(samples, weights, strict=True)
            ]
        )
        normalization = (
            1
            if data.gaussian_window_width is None
            else np.mean([np.sum(w * w) / data.dimension for w in weights])
        )
        np.testing.assert_allclose(data.first_moment, amplitudes.sum(0), atol=1e-14)
        np.testing.assert_allclose(
            data.form_factor,
            np.mean(abs(amplitudes) ** 2, axis=0) / normalization,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            data.connected_form_factor,
            np.var(amplitudes, axis=0, ddof=1) / normalization,
            atol=1e-14,
        )
