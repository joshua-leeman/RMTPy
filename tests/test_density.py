import unittest
from typing import cast

import numpy as np

from rmtpy.density import (
    build_pdf_interpolator_from_histogram,
    build_sampled_cdf_interpolator,
)
from rmtpy.ensembles import GOE, SYK, PoissonEnsemble
from rmtpy.grids import validate_support
from tests.support import FloatVector


class DensityTests(unittest.TestCase):
    def test_sampled_density_and_cdf_have_unit_mass(self) -> None:
        bins = np.linspace(-2.0, 2.0, 41)
        histogram = np.exp(-(((bins[:-1] + bins[1:]) / 2) ** 2))
        pdf = build_pdf_interpolator_from_histogram(histogram, bins=bins)
        self.assertAlmostEqual(float(pdf.integrate(-2.0, 2.0)), 1.0)
        grid = np.linspace(-2.0, 2.0, 1001)
        cdf = build_sampled_cdf_interpolator(pdf, lerp_pts=grid)
        np.testing.assert_allclose(cdf(np.array([-2.0, 2.0])), [0.0, 1.0], atol=1e-12)
        self.assertTrue(np.all(np.diff(cdf(grid)) >= 0))
        with self.assertRaises(ValueError):
            _ = build_pdf_interpolator_from_histogram(np.zeros(40), bins=bins)
        for support in ((0.0, np.inf), (0.0, np.nan), (1.0, 0.0)):
            with self.subTest(support=support), self.assertRaises(ValueError):
                validate_support(support)
        density = GOE(num_majoranas=4).spectral_density
        for sample in (np.array([]), np.array([np.nan]), np.array([[0.0]])):
            with self.assertRaises(ValueError):
                _ = density.compute_variate_coeffs(sample)

    def test_projection_uses_current_orthonormal_basis(self) -> None:
        density = PoissonEnsemble(
            num_majoranas=8, max_spectral_polynomial_degree=2
        ).spectral_density
        sample = density.support_radius * np.array([-0.2, 0.1, 0.4])
        expected = np.array(
            [
                1.0,
                np.sqrt(3) * 0.1,
                np.sqrt(5)
                * np.mean((3 * (sample / density.support_radius) ** 2 - 1) / 2),
            ]
        )
        np.testing.assert_allclose(density.compute_variate_coeffs(sample), expected)
        for ensemble in (
            GOE(num_majoranas=8, max_spectral_polynomial_degree=2),
            SYK(q=4, num_majoranas=8, max_spectral_polynomial_degree=2),
        ):
            np.testing.assert_allclose(
                ensemble.spectral_density.compute_variate_coeffs(sample),
                cast(
                    FloatVector,
                    np.mean(
                        ensemble.spectral_density.evaluate_orthonormal_polynomials(
                            sample
                        ),
                        axis=1,
                    ),
                ),
            )
