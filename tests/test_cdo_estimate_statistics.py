import unittest
from typing import cast

import attrs
import numpy as np

from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data import CDOFormFactor
from rmtpy.simulations.cdo_estimate.cdo_estimate_statistics import (
    CDOQuantity,
    _cdo_estimate_and_derivatives,
    cdo_difference_and_standard_error,
    cdo_estimate_and_standard_error,
    cdo_ratio_and_standard_error,
)
from tests.cdo_support import reference_curve, state_moments
from tests.support import FloatVector

QUANTITIES: tuple[CDOQuantity, ...] = (
    "hilbert_schmidt_divergence",
    "kullback_leibler_divergence",
)


def dense_loss(
    quantity: CDOQuantity, dimension: int, beta: int, survival: float, k: float
) -> float:
    coefficient = (
        0
        if beta == 0
        else dimension**2
        / ((dimension - 1 if beta in (1, 2) else dimension + 1) * (dimension + 2 / beta))
    )
    alpha = coefficient * (1 - k)
    initial = np.zeros(dimension)
    initial[1] = 1
    target = np.zeros(dimension, dtype=complex)
    target[1], target[0] = np.sqrt(survival), 1j * np.sqrt(1 - survival)
    rho = np.outer(target, target.conj())
    sigma = (1 - alpha) * np.outer(initial, initial) + alpha / dimension * np.eye(
        dimension
    )
    if quantity == "hilbert_schmidt_divergence":
        difference = rho - sigma
        return float(np.trace(difference @ difference).real)
    eigenvalues, vectors = np.linalg.eigh(sigma)
    weights = abs(vectors.conj().T @ target) ** 2
    if np.any(weights[eigenvalues <= 0] > 0):
        return np.inf
    return float(-np.dot(weights[eigenvalues > 0], np.log(eigenvalues[eigenvalues > 0])))


class CDOStatisticsTests(unittest.TestCase):
    def test_losses_and_derivatives_match_dense_matrices(self) -> None:
        for dimension in (2, 8, 64):
            for beta in (1, 2, 4):
                for quantity in QUANTITIES:
                    p, k = 0.37, 0.45
                    values, gradient, derivative_k = _cdo_estimate_and_derivatives(
                        quantity=quantity,
                        dimension=dimension,
                        dyson_index=beta,
                        survival_probability=np.array([p]),
                        cdo_form_factor=np.array([k]),
                    )
                    actual = dense_loss(quantity, dimension, beta, p, k)
                    self.assertAlmostEqual(values[0], actual, places=12)
                    step = 1e-6
                    numerical_p = (
                        dense_loss(quantity, dimension, beta, p + step, k)
                        - dense_loss(quantity, dimension, beta, p - step, k)
                    ) / (2 * step)
                    numerical_k = (
                        dense_loss(quantity, dimension, beta, p, k + step)
                        - dense_loss(quantity, dimension, beta, p, k - step)
                    ) / (2 * step)
                    np.testing.assert_allclose(gradient[0], numerical_p, atol=2e-8)
                    np.testing.assert_allclose(derivative_k[0], numerical_k, atol=2e-8)

    def test_mean_losses_and_state_errors_match_individual_dense_losses(self) -> None:
        probabilities = np.array([[0.15, 0.7], [0.4, 0.8], [0.75, 0.25], [0.3, 0.6]])
        data = state_moments(
            dimension=8,
            survival_probability=probabilities.mean(axis=0),
            survival_cross_products=(
                (probabilities - probabilities.mean(axis=0)) ** 2
            ).sum(axis=0),
            realizs=4,
        )
        for quantity in QUANTITIES:
            for beta in (1, 2, 4):
                values, errors = cdo_estimate_and_standard_error(
                    quantity=quantity,
                    dimension=data.dimension,
                    survival_probability=data.survival_probability,
                    survival_standard_error=data.survival_probability_standard_error,
                    reference=reference_curve(beta, np.full(2, 0.4), np.zeros(2)),
                )
                individual = np.array(
                    [
                        [dense_loss(quantity, 8, beta, p, 0.4) for p in row]
                        for row in probabilities
                    ]
                )
                np.testing.assert_allclose(values, individual.mean(axis=0), atol=2e-15)
                np.testing.assert_allclose(
                    errors, individual.std(axis=0, ddof=1) / 2, atol=2e-15
                )

    def test_paired_differences_ratios_and_spectral_uncertainty(self) -> None:
        probabilities = np.array([0.15, 0.4, 0.75, 0.3])
        mean = probabilities.mean()
        data = state_moments(
            dimension=8,
            survival_probability=np.array([mean]),
            survival_cross_products=np.array([np.sum((probabilities - mean) ** 2)]),
            realizs=4,
        )
        for quantity in QUANTITIES:
            candidate = reference_curve(1, np.array([0.5]), np.array([0.02]))
            baseline = reference_curve(2, np.array([0.35]), np.array([0.03]))
            first = np.array([dense_loss(quantity, 8, 1, p, 0.5) for p in probabilities])
            second = np.array(
                [dense_loss(quantity, 8, 2, p, 0.35) for p in probabilities]
            )
            step = 1e-6
            derivatives = []
            for beta, k in ((1, 0.5), (2, 0.35)):
                derivatives.append(
                    (
                        dense_loss(quantity, 8, beta, mean, k + step)
                        - dense_loss(quantity, 8, beta, mean, k - step)
                    )
                    / (2 * step)
                )
            difference, difference_error = cdo_difference_and_standard_error(
                quantity=quantity,
                dimension=data.dimension,
                survival_probability=data.survival_probability,
                survival_standard_error=data.survival_probability_standard_error,
                reference=candidate,
                baseline=baseline,
            )
            expected_variance = (
                (first - second).var(ddof=1) / 4
                + (derivatives[0] * 0.02) ** 2
                + (derivatives[1] * 0.03) ** 2
            )
            np.testing.assert_allclose(
                difference, [first.mean() - second.mean()], atol=1e-14
            )
            np.testing.assert_allclose(
                difference_error**2, [expected_variance], rtol=2e-8
            )
            ratio, ratio_error = cdo_ratio_and_standard_error(
                quantity=quantity,
                dimension=data.dimension,
                survival_probability=data.survival_probability,
                survival_standard_error=data.survival_probability_standard_error,
                reference=candidate,
                baseline=baseline,
            )
            expected_ratio = first.mean() / second.mean()
            ratio_variance = (first - expected_ratio * second).var(ddof=1) / (
                4 * second.mean() ** 2
            )
            ratio_variance += (derivatives[0] * 0.02 / second.mean()) ** 2 + (
                expected_ratio * derivatives[1] * 0.03 / second.mean()
            ) ** 2
            np.testing.assert_allclose(ratio, [expected_ratio], atol=1e-14)
            np.testing.assert_allclose(ratio_error**2, [ratio_variance], rtol=2e-8)
            for function, expected in (
                (cdo_difference_and_standard_error, 0),
                (cdo_ratio_and_standard_error, 1),
            ):
                values, errors = function(
                    quantity=quantity,
                    dimension=data.dimension,
                    survival_probability=data.survival_probability,
                    survival_standard_error=data.survival_probability_standard_error,
                    reference=baseline,
                    baseline=baseline,
                    same_spectral_reference=True,
                )
                np.testing.assert_array_equal(values, [expected])
                np.testing.assert_array_equal(errors, [0])

    def test_shared_spectral_error_is_propagated_once(self) -> None:
        data = state_moments(
            dimension=8,
            survival_probability=np.array([0.4]),
            survival_cross_products=np.zeros(1),
            realizs=3,
        )
        for quantity in QUANTITIES:
            first = reference_curve(1, np.array([0.5]), np.array([0.02]))
            second = reference_curve(2, np.array([0.5]), np.array([0.02]))
            _, _, dk_first = _cdo_estimate_and_derivatives(
                quantity=quantity,
                dimension=8,
                dyson_index=1,
                survival_probability=data.survival_probability,
                cdo_form_factor=first.form_factor,
            )
            _, _, dk_second = _cdo_estimate_and_derivatives(
                quantity=quantity,
                dimension=8,
                dyson_index=2,
                survival_probability=data.survival_probability,
                cdo_form_factor=second.form_factor,
            )
            _, errors = cdo_difference_and_standard_error(
                quantity=quantity,
                dimension=data.dimension,
                survival_probability=data.survival_probability,
                survival_standard_error=data.survival_probability_standard_error,
                reference=first,
                baseline=second,
                same_spectral_reference=True,
            )
            np.testing.assert_allclose(errors, abs(dk_first - dk_second) * 0.02)

    def test_singular_endpoints_gse_gaps_and_unavailable_errors(self) -> None:
        for realizs in (1, 2):
            data = state_moments(
                dimension=4,
                survival_probability=np.ones(1),
                survival_cross_products=np.zeros(1),
                realizs=realizs,
            )
            for quantity in QUANTITIES:
                values, errors = cdo_estimate_and_standard_error(
                    quantity=quantity,
                    dimension=data.dimension,
                    survival_probability=data.survival_probability,
                    survival_standard_error=data.survival_probability_standard_error,
                    reference=reference_curve(1, np.ones(1), np.zeros(1)),
                )
                np.testing.assert_array_equal(values, [0])
                if realizs == 2:
                    np.testing.assert_array_equal(errors, [0])
                else:
                    self.assertTrue(np.isnan(errors[0]))
                ratios, ratio_errors = cdo_ratio_and_standard_error(
                    quantity=quantity,
                    dimension=data.dimension,
                    survival_probability=data.survival_probability,
                    survival_standard_error=data.survival_probability_standard_error,
                    reference=reference_curve(1, np.ones(1), np.zeros(1)),
                    baseline=reference_curve(1, np.ones(1), np.zeros(1)),
                    same_spectral_reference=True,
                )
                self.assertTrue(np.isnan(ratios[0]) and np.isnan(ratio_errors[0]))
        data = state_moments(
            dimension=4,
            survival_probability=np.full(3, 0.4),
            survival_cross_products=np.full(3, 0.2),
            realizs=4,
        )
        values, errors = cdo_estimate_and_standard_error(
            quantity="kullback_leibler_divergence",
            dimension=data.dimension,
            survival_probability=data.survival_probability,
            survival_standard_error=data.survival_probability_standard_error,
            reference=reference_curve(0, np.full(3, 0.2), np.zeros(3)),
        )
        self.assertTrue(np.isposinf(values).all())
        self.assertTrue(np.isnan(errors).all())
        for quantity in QUANTITIES:
            values, errors = cdo_estimate_and_standard_error(
                quantity=quantity,
                dimension=data.dimension,
                survival_probability=data.survival_probability,
                survival_standard_error=data.survival_probability_standard_error,
                reference=reference_curve(4, np.array([np.nan, 1.4, 0.4]), np.zeros(3)),
            )
            self.assertTrue(np.isnan(values[:2]).all() and np.isnan(errors[:2]).all())
            self.assertTrue(np.isfinite(values[2]) and np.isfinite(errors[2]))

    def test_scaled_plateau_differences_and_small_loss_precision(self) -> None:
        for d in (8, 64, 512):
            data = state_moments(
                dimension=d,
                survival_probability=np.array([2 / (d + 1)]),
                survival_cross_products=np.zeros(1),
                realizs=3,
            )
            first, second = (
                reference_curve(1, np.array([1 / d]), np.zeros(1)),
                reference_curve(2, np.array([1 / d]), np.zeros(1)),
            )
            hs, _ = cdo_difference_and_standard_error(
                quantity="hilbert_schmidt_divergence",
                dimension=data.dimension,
                survival_probability=data.survival_probability,
                survival_standard_error=data.survival_probability_standard_error,
                reference=first,
                baseline=second,
            )
            kl, _ = cdo_difference_and_standard_error(
                quantity="kullback_leibler_divergence",
                dimension=data.dimension,
                survival_probability=data.survival_probability,
                survival_standard_error=data.survival_probability_standard_error,
                reference=first,
                baseline=second,
            )
            np.testing.assert_allclose(
                hs, [d * (d - 1) / ((d + 1) ** 2 * (d + 2) ** 2)], rtol=1e-11
            )
            np.testing.assert_allclose(
                kl, [np.log1p(1 / (d + 1)) - 2 * np.log(1.5) / (d + 1)], rtol=1e-11
            )

    def test_absolute_difference_and_ratio_errors_match_paired_linearized_samples(
        self,
    ) -> None:
        p: FloatVector = np.array([0.15, 0.4, 0.75, 0.3])
        k: FloatVector = np.array([0.3, 0.42, 0.65, 0.35])
        mean_p, mean_k = float(np.mean(p)), float(np.mean(k))
        p_error, k_error = float(np.std(p, ddof=1) / 2), float(np.std(k, ddof=1) / 2)
        covariance = float(cast(np.floating, np.cov(p, k, ddof=1)[0, 1]) / 4)
        measured = CDOFormFactor(
            role="ensemble",
            label="paired",
            dyson_index=2,
            form_factor=np.array([mean_k]),
            standard_error=np.array([k_error]),
            survival_covariance=np.array([covariance]),
        )
        analytic = CDOFormFactor(
            role="GOE",
            label="analytic",
            dyson_index=1,
            form_factor=np.array([0.5]),
            standard_error=np.zeros(1),
        )
        for quantity in QUANTITIES:
            for mode in (
                "absolute",
                "difference",
                "ratio",
                "shared_difference",
                "shared_ratio",
            ):
                with self.subTest(quantity=quantity, mode=mode):

                    def value(
                        probability: float,
                        factor: float,
                        quantity: CDOQuantity = quantity,
                        mode: str = mode,
                    ) -> float:
                        baseline = dense_loss(quantity, 8, 2, probability, factor)
                        candidate = dense_loss(
                            quantity,
                            8,
                            1,
                            probability,
                            factor if mode.startswith("shared") else 0.5,
                        )
                        return (
                            baseline
                            if mode == "absolute"
                            else candidate - baseline
                            if mode.endswith("difference")
                            else candidate / baseline
                        )

                    if mode == "absolute":
                        actual, error = cdo_estimate_and_standard_error(
                            quantity=quantity,
                            dimension=8,
                            survival_probability=np.array([mean_p]),
                            survival_standard_error=np.array([p_error]),
                            reference=measured,
                        )
                    else:
                        function = (
                            cdo_difference_and_standard_error
                            if mode.endswith("difference")
                            else cdo_ratio_and_standard_error
                        )
                        actual, error = function(
                            quantity=quantity,
                            dimension=8,
                            survival_probability=np.array([mean_p]),
                            survival_standard_error=np.array([p_error]),
                            reference=attrs.evolve(measured, dyson_index=1)
                            if mode.startswith("shared")
                            else analytic,
                            baseline=measured,
                            same_spectral_reference=mode.startswith("shared"),
                        )
                    step = 1e-6
                    dp = (value(mean_p + step, mean_k) - value(mean_p - step, mean_k)) / (
                        2 * step
                    )
                    dk = (value(mean_p, mean_k + step) - value(mean_p, mean_k - step)) / (
                        2 * step
                    )
                    residual = dp * (p - mean_p) + dk * (k - mean_k)
                    np.testing.assert_allclose(
                        actual, [value(mean_p, mean_k)], atol=1e-13
                    )
                    np.testing.assert_allclose(
                        error, [residual.std(ddof=1) / 2], rtol=2e-8
                    )
            for function, expected in (
                (cdo_difference_and_standard_error, 0),
                (cdo_ratio_and_standard_error, 1),
            ):
                values, errors = function(
                    quantity=quantity,
                    dimension=8,
                    survival_probability=np.array([mean_p]),
                    survival_standard_error=np.array([p_error]),
                    reference=measured,
                    baseline=measured,
                    same_spectral_reference=True,
                )
                np.testing.assert_array_equal(values, [expected])
                np.testing.assert_array_equal(errors, [0])
