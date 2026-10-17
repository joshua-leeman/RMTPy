import math
from typing import cast

import numpy as np
from scipy.special import gamma

from .polynomials import gaussian_hermite_quadrature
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

    idx = dyson_index
    a = 2 * gamma((idx + 2) / 2) ** (idx + 1) / gamma((idx + 1) / 2) ** (idx + 2)
    b = ((gamma((idx + 2) / 2)) / gamma((idx + 1) / 2)) ** 2

    return a * spacings**idx * np.exp(-b * spacings**2)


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


def connected_bulk_sff(
    times: np.ndarray[tuple[int, ...], np.dtype[np.floating]],
    /,
    *,
    dyson_index: int,
    dimension: int,
    gaussian_window_width: float | None = None,
) -> np.ndarray[tuple[int, ...], np.dtype[np.floating]]:
    if gaussian_window_width is not None:
        nodes, weights = gaussian_hermite_quadrature()
        return cast(
            np.ndarray[tuple[int, ...], np.dtype[np.floating]],
            np.vecmat(
                weights / math.sqrt(math.pi),
                connected_bulk_sff(
                    times[None, :] - nodes[:, None] / gaussian_window_width,
                    dyson_index=dyson_index,
                    dimension=dimension,
                ),
            ),
        )

    tau = np.abs(times) / (2 * np.pi)

    if dyson_index == 1:
        csff = np.empty_like(tau)

        mask = tau <= 1
        csff[mask] = tau[mask] * (2 - np.log(2 * tau[mask] + 1)) / dimension
        csff[~mask] = (
            2 - tau[~mask] * np.log((2 * tau[~mask] + 1) / (2 * tau[~mask] - 1))
        ) / dimension

        return csff

    if dyson_index == 2:
        return np.where(tau <= 1, tau / dimension, 1 / dimension)

    if dyson_index == 4:
        csff = np.full_like(tau, 1 / dimension)
        csff[tau == 1] = np.nan

        mask = cast(
            np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
            (tau < 2.0) & (tau != 1),
        )
        csff[mask] = tau[mask] * (2 - np.log(np.abs(tau[mask] - 1))) / (4 * dimension)

        return csff

    return np.full_like(tau, 1 / dimension)


def time_delay_pdf(
    times: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    num_open_channels: int,
    heisenberg_time: float,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    taus = times / heisenberg_time
    tau_plus = (3 + math.sqrt(8)) / num_open_channels
    tau_minus = (3 - math.sqrt(8)) / num_open_channels

    pdf = np.zeros_like(times, dtype=np.result_type(times.dtype, np.float64))

    support = (tau_minus < taus) & (taus < tau_plus)
    radicand = (tau_plus - taus[support]) * (taus[support] - tau_minus)
    pdf[support] = np.sqrt(radicand) / (2 * np.pi * taus[support] ** 2 * heisenberg_time)

    return pdf


def cdo_depolarization_parameter(
    *,
    dimension: int,
    dyson_index: int,
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    universal_factor = dimension**2 / (dimension + 1) / (dimension + 2 / dyson_index)
    return 1.0 - universal_factor * (1 - cdo_form_factor)


def cdo_trace_distance(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)

    depolarization = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )

    leading_contribution = 1.0 + depolarization**2 - 2 * depolarization * survival_prob
    subleading_contribution = (1.0 + depolarization) ** 2 / dimension

    return leading_contribution + subleading_contribution


def cdo_hilbert_schmidt_divergence(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)

    depolarization = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )

    radicand = (1.0 + depolarization) ** 2 - 4 * depolarization * survival_prob
    leading_contribution = (1.0 - depolarization + np.sqrt(radicand)) / 2
    subleading_contribution = -(1.0 - depolarization) / dimension

    return leading_contribution + subleading_contribution


def cdo_kullback_leibler_divergence(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)

    depolarization = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )

    regular_term = -survival_prob * np.log(1.0 + (dimension - 1) * depolarization)
    singular_term = -(1.0 - survival_prob) * np.log(1.0 - depolarization)

    return math.log(dimension) + regular_term + singular_term
