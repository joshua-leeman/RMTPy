from typing import cast

import numpy as np
from scipy.special import gamma, xlogy

from .validators import validate_aligned_series


def eigval_degeneracy(*, dyson_index: int) -> int:
    return 2 if dyson_index == 4 else 1


def universality_class(*, dyson_index: int) -> str | None:
    return {0: "Poisson", 1: "GOE", 2: "GUE", 4: "GSE"}.get(dyson_index)


def wigner_surmise(
    spacings: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    dyson_index: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if dyson_index == 0:
        return np.exp(-spacings)

    beta = dyson_index
    a = 2 * gamma((beta + 2) / 2) ** (beta + 1) / gamma((beta + 1) / 2) ** (beta + 2)
    b = ((gamma((beta + 2) / 2)) / gamma((beta + 1) / 2)) ** 2

    return a * spacings**beta * np.exp(-b * spacings**2)


def porter_thomas_distribution(
    widths: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    dyson_index: int,
    num_open_channels: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    real_dof = num_open_channels if dyson_index == 1 else 2 * num_open_channels
    coeff = cast(int, (real_dof / 2) ** (real_dof / 2) / gamma(real_dof / 2))
    return coeff * widths ** (real_dof / 2 - 1) * np.exp(-real_dof * widths / 2)


def cdo_depolarization_coefficient(*, dimension: int, dyson_index: int) -> float:
    if dimension <= 1 or dyson_index not in (1, 2):
        raise ValueError("Scalar comparison requires GOE or GUE and D > 1")
    return dimension**2 / (dimension - 1) / (dimension + 2 / dyson_index)


def _validate_probabilities(values):
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")


def cdo_depolarization_parameter(
    *,
    dimension: int,
    dyson_index: int,
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    _validate_probabilities(cdo_form_factor)

    universal_factor = cdo_depolarization_coefficient(
        dimension=dimension, dyson_index=dyson_index
    )
    return universal_factor * (1.0 - cdo_form_factor)


def cdo_trace_distance(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)
    _validate_probabilities(survival_prob)

    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )
    radicand = alpha**2 + 4 * (1 - alpha) * (1 - survival_prob)
    return alpha * (0.5 - 1 / dimension) + np.sqrt(radicand) / 2


def cdo_hilbert_schmidt_divergence(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)
    _validate_probabilities(survival_prob)

    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )

    return 2 * (1 - alpha) * (1 - survival_prob) + alpha**2 * (1 - 1 / dimension)


def cdo_kullback_leibler_divergence(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)
    _validate_probabilities(survival_prob)

    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )

    regular_term = -survival_prob * np.log1p(-alpha * (1 - 1 / dimension))
    singular_term = -xlogy(1 - survival_prob, alpha / dimension)
    return regular_term + singular_term
