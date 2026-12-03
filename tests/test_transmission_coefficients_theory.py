import math
import unittest
import warnings
from typing import cast
from unittest.mock import patch

import numpy as np
from scipy.integrate import IntegrationWarning

from rmtpy.ensembles import GOE, SYK, PoissonEnsemble
from rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory import (
    RealSeries,
    theoretical_transmission_coefficients,
    weight_resolvent,
)

THEORY_MODULE = (
    "rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory"
)


class TransmissionTheoryTests(unittest.TestCase):
    def test_semicircle_resolvent_interior_edges_and_exterior(self) -> None:
        density = GOE(num_majoranas=8).spectral_density
        radius = density.support_radius
        scaled: RealSeries = np.array([-1.3, -1, -0.99, -0.6, 0, 0.35, 0.99, 1, 1.3])
        expected = 2 * scaled / radius
        outside = np.abs(scaled) > 1
        expected[outside] -= (
            2 * np.sign(scaled[outside]) * np.sqrt(scaled[outside] ** 2 - 1) / radius
        )
        np.testing.assert_allclose(
            weight_resolvent(energies=radius * scaled, density=density),
            expected,
            atol=1e-10,
            rtol=1e-8,
        )

    def test_uniform_resolvent_and_endpoint_transmission_limits(self) -> None:
        density = PoissonEnsemble(num_majoranas=8).spectral_density
        radius = density.support_radius
        scaled: RealSeries = np.array([-1.3, -1, -0.8, -0.3, 0, 0.4, 0.8, 1, 1.3])
        regular = cast(np.ndarray[tuple[int], np.dtype[np.bool_]], np.abs(scaled) != 1)
        expected = np.zeros(len(scaled))
        expected[regular] = np.log(
            np.abs((scaled[regular] + 1) / (scaled[regular] - 1))
        ) / (2 * radius)
        expected[scaled == -1] = -np.inf
        expected[scaled == 1] = np.inf
        np.testing.assert_allclose(
            weight_resolvent(energies=radius * scaled, density=density),
            expected,
            atol=1e-12,
        )
        curves = theoretical_transmission_coefficients(
            energies=radius * scaled,
            density=density,
            couplings=np.array([0.0, np.sqrt(radius)]),
        )
        np.testing.assert_array_equal(curves[0], 0)
        np.testing.assert_array_equal(curves[1, np.abs(scaled) >= 1], 0)
        self.assertTrue(np.all(curves[1, np.abs(scaled) < 1] > 0))
        self.assertTrue(np.all(np.isfinite(curves)))

    def test_prediction_matches_complex_optical_scattering_amplitude(self) -> None:
        density = GOE(num_majoranas=8).spectral_density
        radius = density.support_radius
        energies = radius * np.array([-1.2, -1, -0.8, -0.3, 0, 0.4, 0.9, 1, 1.2])
        couplings: RealSeries = math.sqrt(radius) * np.array([0.0, 0.4, 1.0, 2.5])
        weight = density.weight_pdf(energies)
        resolvent_real = 2 * energies / radius**2
        optical_k: np.ndarray[tuple[int, int], np.dtype[np.complexfloating]] = (
            couplings[:, None] ** 2
            / 2
            * (resolvent_real[None, :] - 1j * np.pi * weight[None, :])
        )
        optical_s = (1 - 1j * optical_k) / (1 + 1j * optical_k)
        expected = 1 - np.abs(optical_s) ** 2
        curves = theoretical_transmission_coefficients(
            energies=energies, density=density, couplings=couplings
        )
        np.testing.assert_allclose(curves, expected, atol=1e-10, rtol=1e-8)
        self.assertAlmostEqual(float(cast(np.floating, curves[2, 4])), 1.0)
        self.assertTrue(np.all((curves >= 0) & (curves <= 1 + 4 * np.finfo(float).eps)))

    def test_syk_weight_gives_even_bounded_transmission(self) -> None:
        density = SYK(num_majoranas=8, q=4).spectral_density
        energies = np.linspace(*density.plot_range, 21)
        curves = theoretical_transmission_coefficients(
            energies=energies,
            density=density,
            couplings=math.sqrt(density.support_radius) * np.array([0.5, 1.0]),
        )
        np.testing.assert_allclose(curves, curves[:, ::-1], atol=1e-10)
        self.assertTrue(np.all(np.isfinite(curves) & (curves >= 0) & (curves <= 1)))
        np.testing.assert_array_equal(curves[:, (0, -1)], 0)

    def test_closed_channels_and_zero_density_need_no_integration(self) -> None:
        density = GOE(num_majoranas=8).spectral_density
        with patch(
            f"{THEORY_MODULE}.weight_resolvent",
            side_effect=AssertionError("Unexpected integration"),
        ):
            for energies, couplings in (
                (np.array([-1.0, 1.0]), np.zeros(2)),
                (np.array([-20.0, 20.0]), np.ones(2)),
            ):
                np.testing.assert_array_equal(
                    theoretical_transmission_coefficients(
                        energies=energies, density=density, couplings=couplings
                    ),
                    np.zeros((2, 2)),
                )

    def test_integration_warnings_and_nonfinite_results_are_errors(self) -> None:
        density = GOE(num_majoranas=8).spectral_density

        def warn(*_args: object, **_kwargs: object) -> tuple[float, float]:
            warnings.warn("Quadrature did not converge", IntegrationWarning, stacklevel=2)
            return 0.0, 1.0

        for outcome in ("warning", "nonfinite"):
            with (
                self.subTest(outcome=outcome),
                patch(f"{THEORY_MODULE}.quad") as integrate,
            ):
                if outcome == "warning":
                    integrate.side_effect = warn
                else:
                    integrate.return_value = (np.nan, 0.0)
                with self.assertRaisesRegex(RuntimeError, "integration.*E="):
                    _ = weight_resolvent(energies=np.array([1.0]), density=density)
