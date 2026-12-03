import math
import unittest
from typing import cast
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.special import jn_zeros

from rmtpy.universal import (
    cdo_depolarization_parameter,
    cdo_hilbert_schmidt_divergence,
    cdo_kullback_leibler_divergence,
    connected_bulk_sff,
    porter_thomas_distribution,
    time_delay_pdf,
    wigner_dyson_sff,
    wigner_surmise,
)


class CDODensityMatrixTests(unittest.TestCase):
    def test_depolarization_is_the_mixed_weight_and_vanishes_at_zero_time(self) -> None:
        k = np.array([1.0, 0.6, 0.0])
        for d in (2, 8, 128):
            for beta in (0, 1, 2, 4):
                alpha = cdo_depolarization_parameter(
                    dimension=d, dyson_index=beta, cdo_form_factor=k
                )
                expected = (
                    np.zeros_like(k)
                    if beta == 0
                    else d**2
                    * (1 - k)
                    / ((d - 1 if beta in (1, 2) else d + 1) * (d + 2 / beta))
                )
                np.testing.assert_allclose(alpha, expected)
                self.assertEqual(alpha[0], 0.0)
                for function in (
                    cdo_hilbert_schmidt_divergence,
                    cdo_kullback_leibler_divergence,
                ):
                    values = function(
                        dimension=d,
                        dyson_index=beta,
                        survival_prob=np.ones(1),
                        cdo_form_factor=np.ones(1),
                    )
                    np.testing.assert_array_equal(values, [0.0])

    def test_losses_agree_with_explicit_density_matrices(self) -> None:
        for d in (2, 5, 16):
            for p in (0.0, 0.3, 1.0):
                for alpha in (0.0, 0.01, 0.4, 1.0):
                    with self.subTest(d=d, p=p, alpha=alpha):
                        state = np.zeros(d, dtype=np.complex128)
                        state[0] = np.sqrt(p)
                        state[1] = 1j * np.sqrt(1 - p)
                        rho = np.outer(state, state.conj())
                        sigma = np.eye(d) * alpha / d
                        sigma[0, 0] += 1 - alpha
                        difference = rho - sigma
                        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
                        target_weights = np.abs(eigenvectors.conj().T @ state) ** 2
                        supported = eigenvalues > 0
                        relative_entropy = (
                            np.inf
                            if np.any(target_weights[~supported] > 0)
                            else -np.sum(
                                target_weights[supported] * np.log(eigenvalues[supported])
                            )
                        )
                        expected = (
                            cast(
                                np.complexfloating, np.trace(difference @ difference)
                            ).real,
                            relative_entropy,
                        )
                        # Isolate the loss algebra from the independently tested
                        # theoretical map K -> alpha, including sigma=I/D.
                        with patch(
                            "rmtpy.universal.cdo_depolarization_parameter",
                            return_value=np.array([alpha]),
                        ):
                            for function, direct in zip(
                                (
                                    cdo_hilbert_schmidt_divergence,
                                    cdo_kullback_leibler_divergence,
                                ),
                                expected,
                                strict=True,
                            ):
                                actual = function(
                                    dimension=d,
                                    dyson_index=2,
                                    survival_prob=np.array([p]),
                                    cdo_form_factor=np.array([0.2]),
                                )
                                np.testing.assert_allclose(
                                    actual, np.asarray([direct], dtype=float), atol=2e-14
                                )

    def test_interior_regression_and_hs_correction(self) -> None:
        p, k = np.array([0.2, 0.6, 0.9]), np.array([0.05, 0.3, 0.7])
        for beta in (1, 2, 4):
            d = 16
            f = 1 - d**2 * (1 - k) / (
                (d - 1 if beta in (1, 2) else d + 1) * (d + 2 / beta)
            )
            old_hs = 1 + f**2 - 2 * f * p + (1 + f) ** 2 / d
            old_kl = math.log(d) - p * np.log(1 + (d - 1) * f) - (1 - p) * np.log(1 - f)
            for function, expected in (
                (cdo_hilbert_schmidt_divergence, old_hs - 2 * (1 + f**2) / d),
                (cdo_kullback_leibler_divergence, old_kl),
            ):
                np.testing.assert_allclose(
                    function(
                        dimension=d, dyson_index=beta, survival_prob=p, cdo_form_factor=k
                    ),
                    expected,
                    atol=1e-14,
                )

    def test_losses_retain_small_positive_values_near_identical_states(self) -> None:
        k = np.array([np.nextafter(1.0, 0.0)])
        alpha = cdo_depolarization_parameter(
            dimension=128, dyson_index=2, cdo_form_factor=k
        )
        for function, expected in (
            (cdo_hilbert_schmidt_divergence, alpha**2 * (127 / 128)),
            (cdo_kullback_leibler_divergence, -np.log1p(-alpha * (127 / 128))),
        ):
            actual = function(
                dimension=128, dyson_index=2, survival_prob=np.ones(1), cdo_form_factor=k
            )
            self.assertGreater(float(cast(np.floating, actual[0])), 0.0)
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


class WignerDysonSFFTests(unittest.TestCase):
    def test_disconnected_terms_match_independent_pdf_quadrature(self) -> None:
        dimension = 8
        time_points = (0.0, 1e-8, -0.2, 1.5)
        times = np.array(time_points).reshape(2, 2)
        for radius in (None, 0.7, 6.0):
            half_width = dimension / 2 if radius is None else radius
            bulk_times = (
                times if radius is None else times * math.pi * radius / (2 * dimension)
            )

            def pdf(energy: float, radius: float | None = radius) -> float:
                if radius is None:
                    return 1 / dimension
                else:
                    return (
                        2
                        * math.sqrt(max(0.0, 1 - (energy / radius) ** 2))
                        / (math.pi * radius)
                    )

            for beta in (1, 2, 4):
                with self.subTest(radius=radius, beta=beta):
                    degeneracy = 2 if beta == 4 else 1
                    disconnected = np.array(
                        [
                            quad(
                                pdf,
                                -half_width,
                                half_width,
                                weight="cos",
                                wvar=time / degeneracy,
                                epsabs=1e-11,
                            )[0]
                            ** 2
                            for time in time_points
                        ]
                    ).reshape(times.shape)
                    actual = wigner_dyson_sff(
                        times,
                        dimension=dimension,
                        dyson_index=beta,
                        spectral_radius=radius,
                    )
                    expected = disconnected + degeneracy * connected_bulk_sff(
                        bulk_times, dimension=dimension, dyson_index=beta
                    )
                    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
                    self.assertEqual(actual[0, 0], 1.0)

    def test_radius_scaling_center_spacing_and_plateaus(self) -> None:
        dimension, radius = 8, 2.7
        times = np.array([0.0, 1e-12, 0.5, 2.0, 1e5])
        for beta in (1, 2, 4):
            raw = wigner_dyson_sff(
                times, dimension=dimension, dyson_index=beta, spectral_radius=radius
            )
            np.testing.assert_allclose(
                raw,
                wigner_dyson_sff(
                    times / 7,
                    dimension=dimension,
                    dyson_index=beta,
                    spectral_radius=7 * radius,
                ),
                rtol=1e-10,
            )
            np.testing.assert_allclose(
                raw,
                wigner_dyson_sff(
                    -times, dimension=dimension, dyson_index=beta, spectral_radius=radius
                ),
            )
            for values in (
                raw,
                wigner_dyson_sff(times, dimension=dimension, dyson_index=beta),
            ):
                self.assertEqual(values[0], 1.0)
                self.assertTrue(np.all(np.isfinite(values)))
                np.testing.assert_allclose(
                    float(cast(np.floating, values[-1])),
                    (2 if beta == 4 else 1) / dimension,
                    rtol=1e-7,
                )

        # At a Bessel zero, only the connected ramp remains, with raw GUE
        # Heisenberg time 4D/R.
        root = float(cast(np.floating, jn_zeros(1, 1)[0]))
        np.testing.assert_allclose(
            wigner_dyson_sff(
                np.array([root / radius]),
                dimension=dimension,
                dyson_index=2,
                spectral_radius=radius,
            ),
            [root / (4 * dimension**2)],
            atol=1e-16,
        )

    def test_invalid_parameters_are_rejected(self) -> None:
        for beta in (0, 3, 5):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                _ = wigner_dyson_sff(np.array([0.0]), dimension=8, dyson_index=beta)
        for dimension in (0, 1):
            with self.subTest(dimension=dimension), self.assertRaises(ValueError):
                _ = wigner_dyson_sff(np.array([0.0]), dimension=dimension, dyson_index=2)
        for dimension in (3, 7):
            with (
                self.subTest(dimension=dimension),
                self.assertRaisesRegex(ValueError, "even"),
            ):
                _ = wigner_dyson_sff(np.array([0.0]), dimension=dimension, dyson_index=4)
        for radius in (-1.0, 0.0, math.inf, math.nan):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                _ = wigner_dyson_sff(
                    np.array([0.0]), dimension=8, dyson_index=2, spectral_radius=radius
                )
        for time in (math.inf, math.nan):
            with self.subTest(time=time), self.assertRaises(ValueError):
                _ = wigner_dyson_sff(np.array([time]), dimension=8, dyson_index=2)

    def test_gse_singularity_and_paired_level_disconnected_term(self) -> None:
        d, radius = 8, 2.7
        for spectral_radius, singular_time in (
            (None, 2 * np.pi),
            (radius, 4 * d / radius),
        ):
            values = wigner_dyson_sff(
                np.array([singular_time]),
                dimension=d,
                dyson_index=4,
                spectral_radius=spectral_radius,
            )
            self.assertTrue(np.isnan(values[0]))
        # Explicit paired levels have Fourier amplitude mean(exp(-i E t/2)).
        for spectral_radius in (None, radius):
            times = np.array([0.0, 0.2, 0.9])
            bulk_times = (
                times if spectral_radius is None else np.pi * radius * times / (2 * d)
            )
            sff = wigner_dyson_sff(
                times, dimension=d, dyson_index=4, spectral_radius=spectral_radius
            )
            disconnected = sff - 2 * connected_bulk_sff(
                bulk_times, dimension=d, dyson_index=4
            )
            # Midpoint quantiles of the uniform PDF provide a separate finite sum.
            if spectral_radius is None:
                levels = d * ((np.arange(20000) + 0.5) / 20000 - 0.5)
                paired = np.repeat(levels, 2)
                amplitude = np.exp(-1j * paired[:, None] * times / 2).mean(axis=0)
                np.testing.assert_allclose(disconnected, abs(amplitude) ** 2, atol=1e-9)


class UniversalReferenceTests(unittest.TestCase):
    def test_universal_reference_densities_are_normalized(self) -> None:
        for beta in (0, 1, 2, 4):
            with self.subTest(beta=beta):

                def spacing_pdf(value: float, beta: int = beta) -> float:
                    return float(wigner_surmise(np.array([value]), dyson_index=beta)[0])

                mass, _ = quad(spacing_pdf, 0.0, 30.0)
                mean, _ = quad(lambda value: value * spacing_pdf(value), 0.0, 30.0)
                np.testing.assert_allclose([mass, mean], [1.0, 1.0], atol=1e-8)

                def width_pdf(value: float, beta: int = beta) -> float:
                    return float(
                        porter_thomas_distribution(
                            np.array([value]), dyson_index=beta, num_open_channels=2
                        )[0]
                    )

                mass, _ = quad(width_pdf, 0.0, 40.0)
                mean, _ = quad(lambda value: value * width_pdf(value), 0.0, 40.0)
                np.testing.assert_allclose([mass, mean], [1.0, 1.0], atol=1e-8)
        for channels in (1, 4):
            lower, upper = (
                2 * (3 - np.sqrt(8)) / channels,
                2 * (3 + np.sqrt(8)) / channels,
            )

            def delay_pdf(value: float, channels: int = channels) -> float:
                return float(
                    time_delay_pdf(
                        np.array([value]), num_open_channels=channels, heisenberg_time=2.0
                    )[0]
                )

            mass, _ = quad(delay_pdf, lower, upper)
            self.assertAlmostEqual(mass, 1.0)
        integer_values = time_delay_pdf(
            np.array([1, 2]), num_open_channels=1, heisenberg_time=1.0
        )
        self.assertTrue(np.issubdtype(integer_values.dtype, np.floating))
        self.assertTrue(np.all(integer_values > 0))

    def test_universal_ramps_and_gaussian_convolution(self) -> None:
        dimension = 8
        np.testing.assert_allclose(
            connected_bulk_sff(
                2 * math.pi * np.array([0.0, 0.25, 1.0, 2.0]),
                dyson_index=2,
                dimension=dimension,
            ),
            np.array([0.0, 0.25, 1.0, 1.0]) / dimension,
        )
        np.testing.assert_allclose(
            connected_bulk_sff(
                np.array([0.0, 4 * math.pi]), dyson_index=4, dimension=dimension
            ),
            [0.0, 1 / dimension],
        )
        self.assertTrue(
            np.all(
                np.isnan(
                    connected_bulk_sff(
                        np.array([2 * math.pi]),
                        dyson_index=4,
                        dimension=dimension,
                    )
                )
            )
        )
        width = 4.0
        values = connected_bulk_sff(
            np.array([0.0, 2 * math.pi, 100.0]),
            dyson_index=2,
            dimension=dimension,
            gaussian_window_width=width,
        )
        # Finite Hermite quadrature approximates the non-smooth ramp at zero.
        np.testing.assert_allclose(
            float(cast(np.floating, values[0])),
            1 / (2 * math.pow(math.pi, 1.5) * width * dimension),
            rtol=0.01,
        )
        np.testing.assert_allclose(
            float(cast(np.floating, values[-1])), 1 / dimension, atol=1e-12
        )
        self.assertLess(float(cast(np.floating, values[1])), 1 / dimension)
        gse = connected_bulk_sff(
            np.array([-math.pi, math.pi, 100.0]),
            dyson_index=4,
            dimension=dimension,
            gaussian_window_width=width,
        )
        self.assertTrue(np.all(np.isfinite(gse)))
        np.testing.assert_allclose(
            float(cast(np.floating, gse[0])), float(cast(np.floating, gse[1])), atol=1e-12
        )
