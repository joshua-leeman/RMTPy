import unittest

import numpy as np
from scipy.integrate import cumulative_trapezoid

from rmtpy.density import (
    build_cdf_interpolator_from_pdf,
)
from rmtpy.ensembles import GOE, PoissonEnsemble
from rmtpy.grids import scale_support
from rmtpy.simulations.statistics import nearest_neighbor_spacings
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    truncated_polynomial_degree_range,
    unfold_values,
    unfold_widths,
)


class PolynomialUnfoldingTests(unittest.TestCase):
    def test_variate_truncates_independently_on_original_grid(self) -> None:
        density = PoissonEnsemble(
            num_majoranas=8, max_spectral_polynomial_degree=4
        ).spectral_density
        realization = np.array([1.0, -0.3, 0.4, -0.5, 0.6])
        factory = TruncatedPolynomialCDFFactory(density=density, degrees=(3, 1, 2))
        np.testing.assert_array_equal(
            factory.input_grid, np.linspace(*density.plot_range, density.num_lerp_pts)
        )
        for coefficients, cdfs in (
            (realization, factory.build_interpolators_from_coeffs(realization)),
        ):
            for degree, cdf in zip(factory.degrees, cdfs, strict=True):
                pdf = factory.polynomial_weight * (
                    coefficients[: degree + 1] @ factory.polynomials[: degree + 1]
                )
                expected = cumulative_trapezoid(pdf, factory.input_grid, initial=0)
                np.testing.assert_allclose(cdf(factory.input_grid), expected)
                self.assertTrue(cdf.extrapolate)

    def test_signed_density_and_outside_levels_follow_direct_formulas(self) -> None:
        inputs = np.linspace(-1.0, 1.0, 101)
        cdf = build_cdf_interpolator_from_pdf(lambda x: 0.5 + 2 * x, lerp_pts=inputs)
        levels = np.array([-1.2, -0.4, 0.0, 0.7, 1.2])
        np.testing.assert_array_equal(
            unfold_values(levels, cdf=cdf, dimension=5),
            5 * (cdf(levels) - cdf(np.array([0.0]))),
        )
        widths = np.array([0.2, 0.3, 0.1, 0.4, 0.2])
        np.testing.assert_array_equal(
            unfold_widths(widths, centers=levels, cdf=cdf, dimension=5),
            5 * (cdf(levels + widths / 2) - cdf(levels - widths / 2)),
        )
        self.assertTrue(np.any(np.diff(cdf(inputs)) < 0))


class UnfoldingBoundaryTests(unittest.TestCase):
    def test_spacings_supports_and_polynomial_degree_ranges(self) -> None:
        levels = np.array([3.0, 0.0, 1.0])
        np.testing.assert_array_equal(
            nearest_neighbor_spacings(levels), np.array([1.0, 2.0])
        )
        degenerate_levels = np.array([0.0, 0.0, 1.0, 1.0, 3.0, 3.0])
        np.testing.assert_array_equal(
            nearest_neighbor_spacings(degenerate_levels, degeneracy=2),
            np.array([0.5, 0.5, 1.0, 1.0]),
        )
        self.assertEqual(scale_support((-2.0, 3.0), scale=0.5), (-1.0, 1.5))
        self.assertEqual(tuple(truncated_polynomial_degree_range(max_degree=0)), ())
        self.assertEqual(
            tuple(truncated_polynomial_degree_range(max_degree=3)), (1, 2, 3)
        )

    def test_value_and_width_unfolding_apply_the_supplied_cdf(self) -> None:
        values = np.array([-0.5, 0.0, 0.5])
        unfolded_values = unfold_values(
            values, cdf=lambda inputs: 0.5 + inputs / 4.0, dimension=4
        )
        np.testing.assert_allclose(unfolded_values, values)
        widths = np.array([0.25, 0.5])
        centers = np.array([-0.25, 0.25])
        unfolded_widths = unfold_widths(
            widths, centers=centers, cdf=lambda inputs: inputs, dimension=4
        )
        np.testing.assert_allclose(unfolded_widths, 4.0 * widths)

    def test_truncated_polynomial_factory_validates_density_and_coefficients(
        self,
    ) -> None:
        density = GOE(num_majoranas=4, max_spectral_polynomial_degree=2).spectral_density
        empty_factory = TruncatedPolynomialCDFFactory(density=density, degrees=())
        self.assertEqual(empty_factory.build_interpolators_from_coeffs(np.empty(0)), ())
        with self.assertRaises(ValueError):
            _ = TruncatedPolynomialCDFFactory(density=density, degrees=(3,))
        factory = TruncatedPolynomialCDFFactory(density=density, degrees=(2,))
        with self.assertRaises(ValueError):
            _ = factory.build_interpolators_from_coeffs(np.array([1.0, 0.0]))


class CompleteCountTests(unittest.TestCase):
    def test_order_support_and_reversals(self):
        from rmtpy.coordinates import CountReference, map_levels

        density = PoissonEnsemble(
            num_majoranas=8, max_spectral_polynomial_degree=3
        ).spectral_density
        reference = CountReference(density)
        x = np.linspace(-0.9, 0.9, 8) * density.support_radius
        for degree in (3, 1, 2):
            mapped = map_levels(x, coordinate="fit", reference=reference, degree=degree)
            np.testing.assert_allclose(
                mapped.coefficients, density.compute_variate_coeffs(x)[: degree + 1]
            )
        x = np.linspace(-0.95, -0.55, 8) * density.support_radius
        failed = map_levels(x, coordinate="fit", reference=reference, degree=1)
        self.assertEqual(failed.reason, "negative fitted density")
        self.assertLess(failed.minimum_slope, 0)
        y = x / density.support_radius
        np.testing.assert_allclose(failed.values, 4 * y + 6 * y.mean() * y**2, atol=1e-7)
        with self.assertRaises(ValueError):
            map_levels(x[::-1], coordinate="ensemble", reference=reference)
        outside = map_levels(x * 2, coordinate="ensemble", reference=reference)
        self.assertEqual(outside.reason, "outside support")
        self.assertIsNone(outside.values)
        np.testing.assert_array_equal(map_levels(x * 2, coordinate="raw").values, x * 2)
