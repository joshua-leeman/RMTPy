from typing import Literal, cast

import numpy as np

from ...universal import (
    cdo_depolarization_coefficient,
    cdo_depolarization_parameter,
    cdo_hilbert_schmidt_divergence,
    cdo_kullback_leibler_divergence,
)
from ...validators import validate_aligned_series, validate_array
from .cdo_estimate.cdo_estimate_data import CDOFormFactor, RealSeries

type CDOQuantity = Literal["hilbert_schmidt_divergence", "kullback_leibler_divergence"]

CDO_FUNCTIONS = {
    "hilbert_schmidt_divergence": cdo_hilbert_schmidt_divergence,
    "kullback_leibler_divergence": cdo_kullback_leibler_divergence,
}


def _cdo_estimate_and_derivatives(
    *,
    quantity: CDOQuantity,
    dimension: int,
    dyson_index: int,
    survival_probability: RealSeries,
    cdo_form_factor: RealSeries,
) -> tuple[RealSeries, RealSeries, RealSeries]:
    valid = (
        np.isfinite(cdo_form_factor) & (cdo_form_factor >= 0) & (cdo_form_factor <= 1)
        if dyson_index == 4
        else np.ones(len(cdo_form_factor), dtype=bool)
    )
    cdo_form_factor = np.where(valid, cdo_form_factor, 1.0)
    estimate = CDO_FUNCTIONS[quantity](
        dimension=dimension,
        dyson_index=dyson_index,
        survival_prob=survival_probability,
        cdo_form_factor=cdo_form_factor,
    )
    alpha = cdo_depolarization_parameter(
        dimension=dimension, dyson_index=dyson_index, cdo_form_factor=cdo_form_factor
    )
    if quantity == "hilbert_schmidt_divergence":
        derivative_p = -2 * (1 - alpha)
        derivative_alpha = -2 * (1 - survival_probability) + 2 * alpha * (
            1 - 1 / dimension
        )
    else:
        derivative_p = np.log(alpha / dimension) - np.log1p(-alpha * (1 - 1 / dimension))
        derivative_alpha = (dimension - 1) * survival_probability / (
            dimension - (dimension - 1) * alpha
        ) - (1 - survival_probability) / alpha

    derivative_k = (
        np.zeros_like(alpha)
        if dyson_index == 0
        else -derivative_alpha
        * cdo_depolarization_coefficient(dimension=dimension, dyson_index=dyson_index)
    )
    estimate[~valid] = np.nan
    derivative_p[~valid] = np.nan
    derivative_k[~valid] = np.nan

    return estimate, derivative_p, derivative_k


def _joint_variance(
    derivative_p: RealSeries,
    survival_standard_error: RealSeries,
    *spectral_terms: tuple[RealSeries, CDOFormFactor],
) -> RealSeries:
    variance = np.zeros_like(derivative_p)
    for derivative, error in (
        (derivative_p, survival_standard_error),
        *((derivative, curve.standard_error) for derivative, curve in spectral_terms),
    ):
        contribution = np.zeros_like(derivative)
        nonzero = cast(
            np.ndarray[tuple[int], np.dtype[np.bool_]], (derivative != 0) & (error != 0)
        )
        _ = np.multiply(derivative, error, out=contribution, where=nonzero)
        variance += contribution**2
    for derivative_k, curve in spectral_terms:
        covariance = curve.survival_covariance
        contribution = np.zeros_like(derivative_p)
        nonzero = cast(
            np.ndarray[tuple[int], np.dtype[np.bool_]],
            (derivative_p != 0) & (derivative_k != 0) & (covariance != 0),
        )
        _ = np.multiply(derivative_p, derivative_k, out=contribution, where=nonzero)
        _ = np.multiply(contribution, 2 * covariance, out=contribution, where=nonzero)
        variance += contribution
    return variance


def _validate_inputs(
    survival_probability: RealSeries,
    survival_standard_error: RealSeries,
    reference: CDOFormFactor,
    *comparisons: CDOFormFactor,
) -> None:
    validate_array(
        survival_probability, shape=(len(survival_probability),), dtype=np.floating
    )
    validate_aligned_series(survival_probability, survival_standard_error)
    if np.any(survival_standard_error < 0):
        raise ValueError("Survival standard errors must be nonnegative.")
    for curve in (reference, *comparisons):
        validate_aligned_series(survival_probability, curve.form_factor)
        validate_aligned_series(curve.form_factor, curve.standard_error)
        validate_array(
            curve.survival_covariance,
            shape=survival_probability.shape,
            dtype=np.floating,
            allow_nan=True,
        )
        bound = survival_standard_error * curve.standard_error
        tolerance = 128 * np.finfo(float).eps * np.maximum(bound, np.finfo(float).tiny)
        if np.any(np.abs(curve.survival_covariance) > bound + tolerance):
            raise ValueError("Survival-spectral covariance exceeds its variance bound.")


def cdo_estimate_and_standard_error(
    *,
    quantity: CDOQuantity,
    dimension: int,
    survival_probability: RealSeries,
    survival_standard_error: RealSeries,
    reference: CDOFormFactor,
) -> tuple[RealSeries, RealSeries]:
    _validate_inputs(survival_probability, survival_standard_error, reference)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        estimate, derivative_p, derivative_k = _cdo_estimate_and_derivatives(
            quantity=quantity,
            dimension=dimension,
            dyson_index=reference.dyson_index,
            survival_probability=survival_probability,
            cdo_form_factor=reference.form_factor,
        )
        variance = _joint_variance(
            derivative_p, survival_standard_error, (derivative_k, reference)
        )
        errors = np.sqrt(np.maximum(variance, 0.0))
    errors[~np.isfinite(estimate) | ~np.isfinite(errors)] = np.nan
    return estimate, errors


def _cdo_loss_difference(
    *,
    quantity: CDOQuantity,
    dimension: int,
    survival_probability: RealSeries,
    alpha: RealSeries,
    baseline_alpha: RealSeries,
    fallback: RealSeries,
) -> RealSeries:
    delta_alpha = alpha - baseline_alpha
    if quantity == "hilbert_schmidt_divergence":
        return delta_alpha * (
            2 * (survival_probability - 1 / dimension)
            + (alpha + baseline_alpha - 2) * (1 - 1 / dimension)
        )
    return_probability = 1 - alpha + alpha / dimension
    baseline_return_probability = 1 - baseline_alpha + baseline_alpha / dimension
    regular = (
        (alpha > 0)
        & (baseline_alpha > 0)
        & (return_probability > 0)
        & (baseline_return_probability > 0)
    )
    values = fallback.copy()
    values[regular] = -survival_probability[regular] * np.log1p(
        -delta_alpha[regular] * (1 - 1 / dimension) / baseline_return_probability[regular]
    ) - (1 - survival_probability[regular]) * np.log1p(
        delta_alpha[regular] / baseline_alpha[regular]
    )
    return values


def cdo_difference_and_standard_error(
    *,
    quantity: CDOQuantity,
    dimension: int,
    survival_probability: RealSeries,
    survival_standard_error: RealSeries,
    reference: CDOFormFactor,
    baseline: CDOFormFactor,
    same_spectral_reference: bool = False,
) -> tuple[RealSeries, RealSeries]:
    _validate_inputs(survival_probability, survival_standard_error, reference, baseline)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        candidate, candidate_p, candidate_k = _cdo_estimate_and_derivatives(
            quantity=quantity,
            dimension=dimension,
            dyson_index=reference.dyson_index,
            survival_probability=survival_probability,
            cdo_form_factor=reference.form_factor,
        )
        baseline_value, baseline_p, baseline_k = _cdo_estimate_and_derivatives(
            quantity=quantity,
            dimension=dimension,
            dyson_index=baseline.dyson_index,
            survival_probability=survival_probability,
            cdo_form_factor=baseline.form_factor,
        )
        valid = np.isfinite(candidate) & np.isfinite(baseline_value)
        if (
            same_spectral_reference and reference.dyson_index == baseline.dyson_index
        ) or reference.dyson_index == baseline.dyson_index == 0:
            zeros = np.where(valid, 0.0, np.nan)
            return zeros, zeros.copy()
        difference = _cdo_loss_difference(
            quantity=quantity,
            dimension=dimension,
            survival_probability=survival_probability,
            alpha=cdo_depolarization_parameter(
                dimension=dimension,
                dyson_index=reference.dyson_index,
                cdo_form_factor=reference.form_factor,
            ),
            baseline_alpha=cdo_depolarization_parameter(
                dimension=dimension,
                dyson_index=baseline.dyson_index,
                cdo_form_factor=baseline.form_factor,
            ),
            fallback=candidate - baseline_value,
        )
        spectral_terms = (
            ((candidate_k - baseline_k, reference),)
            if same_spectral_reference
            else ((candidate_k, reference), (-baseline_k, baseline))
        )
        variance = _joint_variance(
            candidate_p - baseline_p, survival_standard_error, *spectral_terms
        )
        errors = np.sqrt(np.maximum(variance, 0.0))
    difference[~valid | ~np.isfinite(difference)] = np.nan
    errors[~np.isfinite(difference) | ~np.isfinite(errors)] = np.nan
    return difference, errors


def cdo_ratio_and_standard_error(
    *,
    quantity: CDOQuantity,
    dimension: int,
    survival_probability: RealSeries,
    survival_standard_error: RealSeries,
    reference: CDOFormFactor,
    baseline: CDOFormFactor,
    same_spectral_reference: bool = False,
) -> tuple[RealSeries, RealSeries]:
    _validate_inputs(survival_probability, survival_standard_error, reference, baseline)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        numerator, numerator_p, numerator_k = _cdo_estimate_and_derivatives(
            quantity=quantity,
            dimension=dimension,
            dyson_index=reference.dyson_index,
            survival_probability=survival_probability,
            cdo_form_factor=reference.form_factor,
        )
        denominator, denominator_p, denominator_k = _cdo_estimate_and_derivatives(
            quantity=quantity,
            dimension=dimension,
            dyson_index=baseline.dyson_index,
            survival_probability=survival_probability,
            cdo_form_factor=baseline.form_factor,
        )
        valid = cast(
            np.ndarray[tuple[int], np.dtype[np.bool_]],
            np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0),
        )
        if (
            same_spectral_reference and reference.dyson_index == baseline.dyson_index
        ) or reference.dyson_index == baseline.dyson_index == 0:
            return np.where(valid, 1.0, np.nan), np.where(valid, 0.0, np.nan)
        ratio = numerator / denominator

        derivative_p = (numerator_p - ratio * denominator_p) / denominator
        derivative_numerator_k = numerator_k / denominator
        derivative_denominator_k = -ratio * denominator_k / denominator
        spectral_terms = (
            ((derivative_numerator_k + derivative_denominator_k, reference),)
            if same_spectral_reference
            else (
                (derivative_numerator_k, reference),
                (derivative_denominator_k, baseline),
            )
        )
        variance = _joint_variance(derivative_p, survival_standard_error, *spectral_terms)
        errors = np.sqrt(np.maximum(variance, 0.0))
    ratio[~valid | ~np.isfinite(ratio)] = np.nan
    errors[~np.isfinite(ratio) | ~np.isfinite(errors)] = np.nan
    return ratio, errors
