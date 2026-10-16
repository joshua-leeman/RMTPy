import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad

from rmtpy.compounds import CompoundEnsemble
from rmtpy.density import (
    build_cdf_interpolator_from_pdf,
    build_pdf_interpolator_from_histogram,
    build_sampled_cdf_interpolator,
)
from rmtpy.ensembles import GOE, SYK, PoissonEnsemble
from rmtpy.polynomials import (
    chebyshev_polynomial_2_weight,
    chebyshev_polynomials_2,
    legendre_polynomials,
    q_hermite_polynomial_weight,
    q_hermite_polynomials,
)
from rmtpy.simulations import TimeDelayStatisticsSimulation
from rmtpy.simulations.base_simulation import ExecutionState
from rmtpy.simulations.statistics import (
    nearest_neighbor_spacings,
    scale_support,
    truncated_polynomial_degree_range,
)
from rmtpy.simulations.time_delay_statistics.time_delay_statistics_simulation import (
    unfold_time_delays,
)
from rmtpy.simulations.unfolding import (
    TruncatedPolynomialCDFFactory,
    unfold_values,
    unfold_widths,
)
from rmtpy.universal import porter_thomas_distribution, time_delay_pdf, wigner_surmise
from rmtpy.validators import validate_support
from tests.support import FloatVector, build_compound


def as_energy_argument(value: object) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    return cast(np.ndarray[tuple[int], np.dtype[np.floating]], value)


class PolynomialUnfoldingTests(unittest.TestCase):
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


class DelayUnfoldingTests(unittest.TestCase):
    def test_reciprocal_width_unfolding_and_sample_validation(self) -> None:
        time_delays = np.array([2.0, 4.0, np.nan, np.inf, 0.0, -1.0])
        unfolded = unfold_time_delays(
            time_delays, energy=0.25, cdf=lambda values: values, dimension=2
        )
        np.testing.assert_allclose(unfolded, np.array([1.0, 2.0]))
        empty = unfold_time_delays(
            np.array([0.0, -1.0, np.nan]),
            energy=0.0,
            cdf=lambda values: values,
            dimension=2,
        )
        self.assertEqual(empty.size, 0)
        simulation = TimeDelayStatisticsSimulation(
            compound=build_compound(), energies=as_energy_argument((-0.1, 0.1)), realizs=1
        )
        malformed = np.ones((2, 1))
        with (
            patch.object(
                CompoundEnsemble,
                "time_delays_stream",
                return_value=iter(((malformed, np.array([-0.5, 0.5])),)),
            ),
            self.assertRaises(ValueError),
        ):
            simulation.execute()
        self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
        with self.assertRaises(RuntimeError):
            simulation.execute()
        with self.assertRaises(RuntimeError):
            _ = simulation.save()
        with self.assertRaises(RuntimeError):
            simulation.plot(Path("unused"))
