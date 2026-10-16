import unittest

import numpy as np

from rmtpy.polynomials import (
    chebyshev_polynomial_2_weight,
    chebyshev_polynomials_2,
    legendre_polynomials,
    q_hermite_polynomial_weight,
    q_hermite_polynomials,
)


class PolynomialTests(unittest.TestCase):
    def test_polynomial_bases_match_closed_forms_and_weighted_norms(self) -> None:
        inputs = np.array([-0.6, 0.2, 0.8])
        expected = np.array([np.ones(3), 2 * inputs, 4 * inputs**2 - 1])
        np.testing.assert_allclose(chebyshev_polynomials_2(inputs, degree=2), expected)
        np.testing.assert_allclose(
            legendre_polynomials(inputs, degree=2),
            [np.ones(3), np.sqrt(3) * inputs, np.sqrt(5) * (3 * inputs**2 - 1) / 2],
        )
        np.testing.assert_allclose(
            q_hermite_polynomials(inputs, eta=0.0, degree=2), expected
        )
        np.testing.assert_allclose(
            q_hermite_polynomial_weight(inputs, eta=0.0, support_radius=1.0),
            chebyshev_polynomial_2_weight(inputs, support_radius=1.0),
        )
        nodes, weights = np.polynomial.legendre.leggauss(256)
        for eta in (-0.3, 0.2, 0.7):
            with self.subTest(eta=eta):
                basis = q_hermite_polynomials(nodes, eta=eta, degree=3)
                density = q_hermite_polynomial_weight(nodes, eta=eta, support_radius=1.0)
                np.testing.assert_allclose(
                    (basis * (weights * density)) @ basis.T, np.eye(4), atol=3e-6
                )
