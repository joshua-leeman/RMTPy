import unittest
from typing import cast

import numpy as np

from rmtpy.simulations.spectral_statistics.spectral_form_factors import FormFactorsData
from rmtpy.universal import connected_bulk_sff
from tests.support import FloatArray, FloatVector

type RealCurve = np.ndarray[tuple[int], np.dtype[np.floating]]
type RealRealizations = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexRealizations = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
SPECTRA = np.array(
    [
        [-2.0, -0.4, 0.2, 1.1],
        [-1.7, -0.3, 0.8, 2.5],
        [-3.0, -0.9, 0.4, 1.8],
        [-1.2, -0.1, 0.6, 1.7],
    ]
)
CURVES = (
    "form_factor",
    "connected_form_factor",
    "single_realization_form_factor",
    "form_factor_standard_error",
    "connected_form_factor_standard_error",
)


def accumulate(
    samples: FloatArray,
    *,
    width: float | None = None,
    degeneracy: int = 1,
    chunk_size: int = 2,
) -> FormFactorsData:
    data = FormFactorsData(
        dimension=4,
        num_times=5,
        time_chunk_size=chunk_size,
        degeneracy=degeneracy,
        gaussian_window_width=width,
    )
    for sample in samples:
        data.compute_moment_contributions(cast(FloatVector, sample))
    return data


def accumulate_form_factors(realization_levels: RealRealizations) -> FormFactorsData:
    form_factors = FormFactorsData(
        file_name="spectral_form_factors",
        dimension=2,
        num_times=4,
        time_chunk_size=2,
        unfolding="raw",
    )
    for levels in realization_levels:
        form_factors.compute_moment_contributions(levels)
    form_factors.compute_statistics()
    return form_factors


def direct_estimates(
    samples: FloatArray, data: FormFactorsData
) -> dict[str, FloatVector]:
    realizs = len(samples)
    degeneracy = data.degeneracy
    if data.gaussian_window_width is None:
        weights = np.ones_like(samples)
        amplitude_scale = samples.shape[1]
        diagonal = np.ones(realizs)
    else:
        weights = np.exp(-(samples**2) / (2 * data.gaussian_window_width**2))
        amplitude_scale = data.dimension
        diagonal = np.sum(weights**2, axis=1) / data.dimension
    amplitudes = (
        np.sum(
            weights[:, :, None]
            * np.exp(-1j * samples[:, :, None] * (data.times / degeneracy)),
            axis=1,
        )
        / amplitude_scale
    )
    powers = np.abs(amplitudes) ** 2
    q = float(np.mean(diagonal))
    ordinary = np.mean(powers, axis=0)
    connected = np.var(amplitudes, axis=0, ddof=1)
    estimates = {
        "form_factor": ordinary / (degeneracy * q),
        "connected_form_factor": connected / (degeneracy * q),
        "single_realization_form_factor": powers[0] / (degeneracy * q),
    }
    if data.gaussian_window_width is None:
        estimates["form_factor_standard_error"] = np.std(powers, axis=0, ddof=1) / (
            np.sqrt(realizs) * degeneracy
        )
        leave_one_out = np.array(
            [
                np.var(np.delete(amplitudes, index, axis=0), axis=0, ddof=1)
                for index in range(realizs)
            ]
        )
        estimates["connected_form_factor_standard_error"] = (
            np.sqrt((realizs - 1) * np.var(leave_one_out, axis=0)) / degeneracy
        )
    else:
        features = np.stack(
            (
                amplitudes.real,
                amplitudes.imag,
                powers,
                np.broadcast_to(diagonal[:, None], powers.shape),
            ),
            axis=-1,
        )
        centered = features - np.mean(features, axis=0)
        covariance_of_mean = np.einsum("rti,rtj->tij", centered, centered) / (
            realizs * (realizs - 1)
        )
        ordinary_gradient = np.zeros((data.num_times, 4))
        ordinary_gradient[:, 2] = 1 / (degeneracy * q)
        ordinary_gradient[:, 3] = -ordinary / (degeneracy * q**2)
        factor = realizs / (realizs - 1)
        amplitude_mean = np.mean(amplitudes, axis=0)
        connected_gradient = np.column_stack(
            (
                -2 * factor * amplitude_mean.real / (degeneracy * q),
                -2 * factor * amplitude_mean.imag / (degeneracy * q),
                np.full(data.num_times, factor / (degeneracy * q)),
                -connected / (degeneracy * q**2),
            )
        )
        for name, gradient in (
            ("form_factor_standard_error", ordinary_gradient),
            ("connected_form_factor_standard_error", connected_gradient),
        ):
            variance = np.einsum("ti,tij,tj->t", gradient, covariance_of_mean, gradient)
            estimates[name] = np.sqrt(np.maximum(variance, 0))
    return estimates


class FormFactorStateTests(unittest.TestCase):
    def test_uncertainty_requires_enough_realizations_and_repeated_spectra_have_zero_error(
        self,
    ) -> None:
        realization_levels = cast(
            RealRealizations, np.array([[-0.7, 0.2], [-0.3, 0.8], [-0.9, 0.5]])
        )
        for realization_count in range(4):
            with self.subTest(realization_count=realization_count):
                form_factors = accumulate_form_factors(
                    realization_levels[:realization_count]
                )
                self.assertEqual(
                    bool(np.all(np.isfinite(form_factors.form_factor_standard_error))),
                    realization_count >= 2,
                )
                self.assertEqual(
                    bool(
                        np.all(
                            np.isfinite(form_factors.connected_form_factor_standard_error)
                        )
                    ),
                    realization_count >= 3,
                )
                if realization_count < 2:
                    self.assertTrue(
                        np.all(np.isnan(form_factors.form_factor_standard_error))
                    )
                if realization_count < 3:
                    self.assertTrue(
                        np.all(
                            np.isnan(form_factors.connected_form_factor_standard_error)
                        )
                    )
        form_factors = accumulate_form_factors(
            np.tile(cast(RealCurve, realization_levels[0]), (5, 1))
        )
        np.testing.assert_array_equal(
            form_factors.form_factor_standard_error, np.zeros(4)
        )
        np.testing.assert_array_equal(
            form_factors.connected_form_factor_standard_error, np.zeros(4)
        )

    def test_nearly_identical_amplitudes_and_shifted_merge(self) -> None:
        for perturbation_scale in (1e-06, 1e-09, 1e-12):
            with self.subTest(perturbation_scale=perturbation_scale):
                realization_levels = cast(
                    RealRealizations,
                    np.array([0.2, 0.8])[None, :]
                    + perturbation_scale * np.arange(7)[:, None] * np.array([1.0, -0.4]),
                )
                form_factors = accumulate_form_factors(realization_levels)
                amplitudes = cast(
                    ComplexRealizations,
                    np.exp(
                        -1j * realization_levels[:, :, None] * form_factors.times
                    ).mean(axis=1),
                )
                shifted_amplitudes = cast(ComplexRealizations, amplitudes - amplitudes[0])
                direct_centered_variance = cast(
                    RealCurve, np.var(shifted_amplitudes, axis=0, ddof=1)
                )
                np.testing.assert_allclose(
                    form_factors.connected_form_factor,
                    direct_centered_variance,
                    rtol=1e-12,
                    atol=0,
                )
                retained_variances = cast(
                    RealRealizations,
                    np.array(
                        [
                            cast(
                                RealCurve,
                                np.var(
                                    np.delete(shifted_amplitudes, realization, axis=0),
                                    axis=0,
                                    ddof=1,
                                ),
                            )
                            for realization in range(7)
                        ]
                    ),
                )
                direct_error = cast(
                    RealCurve,
                    np.sqrt(
                        6
                        / 7
                        * cast(
                            RealCurve,
                            np.sum(
                                (
                                    retained_variances
                                    - cast(RealCurve, retained_variances.mean(axis=0))
                                )
                                ** 2,
                                axis=0,
                            ),
                        )
                    ),
                )
                np.testing.assert_allclose(
                    form_factors.connected_form_factor_standard_error,
                    direct_error,
                    rtol=1e-12,
                    atol=0,
                )
                merged = accumulate_form_factors(realization_levels[:2])
                merged.add_data_contribution(
                    accumulate_form_factors(realization_levels[2:])
                )
                merged.compute_statistics()
                np.testing.assert_allclose(
                    merged.connected_form_factor_standard_error,
                    direct_error,
                    rtol=1e-12,
                    atol=0,
                )

    def test_updates_invalidate_results_and_keep_summary_memory_bounded(self) -> None:
        data = accumulate_form_factors(np.array([[-0.7, 0.2], [-0.3, 0.8], [-0.9, 0.5]]))
        previous = data.connected_form_factor_standard_error
        previous_copy = previous.copy()
        summary_size = data.realization_centered_cross_products.nbytes
        data.compute_moment_contributions(np.array([-0.5, 0.7]))
        self.assertIsNot(data.connected_form_factor_standard_error, previous)
        np.testing.assert_array_equal(previous, previous_copy)
        self.assertEqual(data.realization_centered_cross_products.nbytes, summary_size)

    def test_zero_time_has_deterministic_form_factors(self) -> None:
        data = FormFactorsData(dimension=2, num_times=4)
        object.__setattr__(data, "times", np.zeros(4))
        for value in (0.2, 0.4, 0.6):
            data.compute_moment_contributions(np.array([-value, value]))
        np.testing.assert_array_equal(data.form_factor, np.ones(4))
        np.testing.assert_array_equal(data.connected_form_factor, np.zeros(4))
        np.testing.assert_array_equal(data.form_factor_standard_error, np.zeros(4))
        np.testing.assert_array_equal(
            data.connected_form_factor_standard_error, np.zeros(4)
        )


class FormFactorTests(unittest.TestCase):
    def test_curves_and_errors_match_independent_batch_estimators(self) -> None:
        for width in (None, 0.8):
            for degeneracy in (1, 2):
                with self.subTest(width=width, degeneracy=degeneracy):
                    data = accumulate(SPECTRA, width=width, degeneracy=degeneracy)
                    original = SPECTRA.copy()
                    expected = direct_estimates(cast(FloatArray, SPECTRA), data)
                    for name in CURVES:
                        np.testing.assert_allclose(
                            getattr(data, name), expected[name], rtol=1e-12, atol=1e-14
                        )
                    np.testing.assert_array_equal(SPECTRA, original)
                    if width is not None:
                        weights = np.exp(-(SPECTRA**2) / (2 * width**2))
                        amplitudes = np.mean(
                            weights[:, :, None]
                            * np.exp(
                                -1j * SPECTRA[:, :, None] * (data.times / degeneracy)
                            ),
                            axis=1,
                        )
                        per_realization_normalization = (
                            np.mean(
                                abs(amplitudes) ** 2
                                / (np.sum(weights**2, axis=1)[:, None] / 4),
                                axis=0,
                            )
                            / degeneracy
                        )
                        self.assertFalse(
                            np.allclose(data.form_factor, per_realization_normalization)
                        )

    def test_chunking_and_unequal_merges_preserve_curves_and_errors(self) -> None:
        for width in (None, 0.8):
            for degeneracy in (1, 2):
                with self.subTest(width=width, degeneracy=degeneracy):
                    full = accumulate(
                        SPECTRA, width=width, degeneracy=degeneracy, chunk_size=20
                    )
                    merged = accumulate(SPECTRA[:1], width=width, degeneracy=degeneracy)
                    _ = merged.connected_form_factor_standard_error
                    merged.add_data_contribution(
                        accumulate(SPECTRA[1:], width=width, degeneracy=degeneracy)
                    )
                    merged.add_data_contribution(
                        accumulate(SPECTRA[:0], width=width, degeneracy=degeneracy)
                    )
                    expected = direct_estimates(cast(FloatArray, SPECTRA), full)
                    for name in CURVES:
                        np.testing.assert_allclose(
                            getattr(merged, name), expected[name], rtol=1e-12, atol=1e-14
                        )
                    self.assertEqual(merged.realizs, 4)
                    self.assertAlmostEqual(
                        merged.diagonal_weight_sum, full.diagonal_weight_sum
                    )

    def test_gaussian_limits_small_counts_and_invalid_windows(self) -> None:
        ordinary = accumulate(SPECTRA)
        broad = accumulate(SPECTRA, width=1000000000.0)
        np.testing.assert_allclose(broad.form_factor, ordinary.form_factor, atol=1e-14)
        np.testing.assert_allclose(
            broad.connected_form_factor, ordinary.connected_form_factor, atol=1e-14
        )
        for realizs in (0, 1, 2):
            data = accumulate(SPECTRA[:realizs], width=0.8)
            self.assertEqual(
                np.all(np.isfinite(data.form_factor_standard_error)), realizs >= 2
            )
            self.assertTrue(np.all(np.isnan(data.connected_form_factor_standard_error)))
            if realizs < 2:
                np.testing.assert_array_equal(data.connected_form_factor, np.zeros(5))
        with self.assertRaises(ValueError):
            _ = accumulate(SPECTRA, width=1e-10).form_factor
        for width in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(width=width), self.assertRaises(ValueError):
                _ = accumulate(SPECTRA, width=width)

    def test_levels_and_contributions_require_compatible_scientific_settings(
        self,
    ) -> None:
        data = accumulate(SPECTRA)
        for levels in (np.array([]), np.array([np.nan]), np.array([[0.0]])):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                data.compute_moment_contributions(levels)
        for contribution in (
            accumulate(SPECTRA, degeneracy=2),
            accumulate(SPECTRA, width=0.8),
            FormFactorsData(dimension=4, num_times=3),
        ):
            with self.assertRaises(ValueError):
                data.add_data_contribution(contribution)

    def test_universal_ramps_and_gaussian_convolution(self) -> None:
        dimension = 8
        np.testing.assert_allclose(
            connected_bulk_sff(
                2 * np.pi * np.array([0.0, 0.25, 1.0, 2.0]),
                dyson_index=2,
                dimension=dimension,
            ),
            np.array([0.0, 0.25, 1.0, 1.0]) / dimension,
        )
        np.testing.assert_allclose(
            connected_bulk_sff(
                np.array([0.0, 4 * np.pi]), dyson_index=4, dimension=dimension
            ),
            [0.0, 1 / dimension],
        )
        self.assertTrue(
            np.isnan(
                connected_bulk_sff(
                    np.array([2 * np.pi]), dyson_index=4, dimension=dimension
                )[0]
            )
        )
        width = 4.0
        values = connected_bulk_sff(
            np.array([0.0, 2 * np.pi, 100.0]),
            dyson_index=2,
            dimension=dimension,
            gaussian_window_width=width,
        )
        # Finite Hermite quadrature approximates the non-smooth ramp at zero.
        np.testing.assert_allclose(
            values[0], 1 / (2 * np.pi**1.5 * width * dimension), rtol=0.01
        )
        np.testing.assert_allclose(values[-1], 1 / dimension, atol=1e-12)
        self.assertLess(float(values[1]), 1 / dimension)
        gse = connected_bulk_sff(
            np.array([-np.pi, np.pi, 100.0]),
            dyson_index=4,
            dimension=dimension,
            gaussian_window_width=width,
        )
        self.assertTrue(np.all(np.isfinite(gse)))
        np.testing.assert_allclose(gse[0], gse[1], atol=1e-12)
