import math
import warnings
from typing import cast

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import gamma, j1, xlogy

from .validators import validate_aligned_series

WINDOW_CONVOLUTION_ATOL = 1e-11
WINDOW_CONVOLUTION_RTOL = 1e-9
WINDOW_GAUSSIAN_CUTOFF = 12.0


def _windowed_connected_bulk_sff(
    times: np.ndarray, *, dyson_index: int, dimension: int, width: float
) -> np.ndarray:
    """Convolve D K(t) in u with exp(-u²)/sqrt(pi), using t - g u/w.

    Breakpoints include the GSE logarithmic singularities. Computing their
    offsets before subtracting the integration variable avoids cancellation
    close to t=2*pi. The Gaussian cutoff leaves less than 1e-63 weight.
    """
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Gaussian window width must be positive and finite.")
    values = np.asarray(times, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Form-factor times must be finite.")
    if dimension <= 0:
        raise ValueError("Form-factor dimension must be positive.")
    if dyson_index not in (1, 2, 4):
        return np.full(values.shape, 1 / dimension)
    step = eigval_degeneracy(dyson_index=dyson_index) / width / (2 * math.pi)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Gaussian window width is outside the resolvable range.")
    result = np.empty(values.size)
    cutoff = WINDOW_GAUSSIAN_CUTOFF
    for index, time in enumerate(values.ravel()):
        tau = abs(float(time)) / (2 * math.pi)
        boundaries = (0.0, -1.0, 1.0, -2.0, 2.0)
        points = sorted(
            {-cutoff, cutoff}
            | {
                u
                for boundary in boundaries
                if -cutoff < (u := (tau - boundary) / step) < cutoff
            }
        )

        def integrand(u: float, tau: float = tau) -> float:
            signed = tau - step * u
            x = abs(signed)
            if dyson_index == 1:
                bulk = (
                    x * (2 - math.log1p(2 * x))
                    if x <= 1
                    else 2 - x * math.log1p(2 / (2 * x - 1))
                )
            elif dyson_index == 2:
                bulk = min(x, 1.0)
            elif x >= 2:
                bulk = 1.0
            else:
                offset = (tau - 1) - step * u if signed >= 0 else (tau + 1) - step * u
                if offset == 0:
                    raise RuntimeError(
                        "Gaussian convolution cannot resolve the GSE singularity."
                    )
                bulk = x * (2 - math.log(abs(offset))) / 4
            return math.exp(-u * u) * bulk / math.sqrt(math.pi)

        total, error = 0.0, 0.0
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", IntegrationWarning)
                for left, right in zip(points, points[1:], strict=False):
                    part, estimate = quad(
                        integrand,
                        left,
                        right,
                        epsabs=WINDOW_CONVOLUTION_ATOL / (len(points) - 1),
                        epsrel=WINDOW_CONVOLUTION_RTOL,
                        limit=200,
                    )
                    total += part
                    error += estimate
        except (IntegrationWarning, OverflowError, ValueError) as exc:
            raise RuntimeError(
                f"Gaussian form-factor convolution failed at t={time}, w={width}."
            ) from exc
        if (
            not math.isfinite(total)
            or not math.isfinite(error)
            or error > (WINDOW_CONVOLUTION_ATOL + WINDOW_CONVOLUTION_RTOL * abs(total))
        ):
            raise RuntimeError(
                f"Gaussian form-factor convolution did not converge at t={time}, w={width}."
            )
        result[index] = total / dimension
    return result.reshape(values.shape)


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


def connected_bulk_sff(
    times: np.ndarray[tuple[int, ...], np.dtype[np.floating]],
    /,
    *,
    dyson_index: int,
    dimension: int,
    gaussian_window_width: float | None = None,
) -> np.ndarray[tuple[int, ...], np.dtype[np.floating]]:
    if gaussian_window_width is not None:
        return _windowed_connected_bulk_sff(
            times,
            dyson_index=dyson_index,
            dimension=dimension,
            width=float(gaussian_window_width),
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


def wigner_dyson_sff(
    times: np.ndarray[tuple[int, ...], np.dtype[np.floating]],
    /,
    *,
    dyson_index: int,
    dimension: int,
    spectral_radius: float | None = None,
) -> np.ndarray[tuple[int, ...], np.dtype[np.floating]]:
    if dyson_index not in (1, 2, 4):
        raise ValueError("The analytic Wigner-Dyson SFF supports GOE, GUE, and GSE.")
    if dimension <= 1:
        raise ValueError("The SFF dimension must exceed one.")
    if dyson_index == 4 and dimension % 2:
        raise ValueError("The GSE Hilbert-space dimension must be even.")

    times = np.asarray(times, dtype=np.float64)
    if not np.all(np.isfinite(times)):
        raise ValueError("SFF times must be finite.")

    degeneracy = eigval_degeneracy(dyson_index=dyson_index)
    if spectral_radius is None:
        amplitude = np.sinc(dimension * times / (2 * np.pi * degeneracy))
        bulk_times = times
    else:
        if not math.isfinite(spectral_radius) or spectral_radius <= 0:
            raise ValueError("The spectral radius must be positive and finite.")
        argument = spectral_radius * times
        bulk_times = np.pi * argument / (2 * dimension)
        argument = argument / degeneracy
        bessel_values = cast(
            np.ndarray[tuple[int, ...], np.dtype[np.floating]], j1(argument)
        )
        amplitude = np.divide(
            2 * bessel_values, argument, out=np.ones_like(argument), where=argument != 0
        )

    return amplitude**2 + degeneracy * connected_bulk_sff(
        bulk_times, dyson_index=dyson_index, dimension=dimension
    )


def time_delay_pdf(
    times: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    num_open_channels: int,
    heisenberg_time: float,
    transmission: float = 1.0,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if not np.isfinite(transmission) or not 0.0 < transmission <= 1.0:
        raise ValueError("Transmission must be finite and in (0, 1].")
    if transmission != 1.0:
        g = np.longdouble(2) / transmission - 1
        s = np.asarray(times, dtype=np.float64) * num_open_channels / heisenberg_time
        x = s.astype(np.longdouble)

        discriminant = (
            -(x**4)
            + 6 * g * x**3
            + (11 - 12 * g**2) * x**2
            + 8 * g * (g**2 - 1) * x
            + 1
            - g**2
        )
        pdf = np.zeros_like(s)
        inside = np.flatnonzero(np.isfinite(s) & (s > 0) & (discriminant > 0))
        for index in inside:
            roots = np.roots([1.0, float(2 * g - x[index]), 1.0, s[index]])
            pdf[index] = (
                float(np.max(roots.imag))
                / (np.pi * s[index] ** 2)
                * num_open_channels
                / heisenberg_time
            )
        return pdf

    taus = times / heisenberg_time
    tau_plus = (3 + math.sqrt(8)) / num_open_channels
    tau_minus = (3 - math.sqrt(8)) / num_open_channels

    pdf = np.zeros_like(times, dtype=np.result_type(times.dtype, np.float64))

    support = (tau_minus < taus) & (taus < tau_plus)
    radicand = (tau_plus - taus[support]) * (taus[support] - tau_minus)
    pdf[support] = np.sqrt(radicand) / (2 * np.pi * taus[support] ** 2 * heisenberg_time)

    return pdf


def cdo_depolarization_coefficient(*, dimension: int, dyson_index: int) -> float:
    if dyson_index == 0:
        return 0.0

    first_factor = dimension - 1 if dyson_index in (1, 2) else dimension + 1
    return dimension**2 / first_factor / (dimension + 2 / dyson_index)


def cdo_depolarization_parameter(
    *,
    dimension: int,
    dyson_index: int,
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if dyson_index == 0:
        return np.zeros_like(cdo_form_factor)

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

    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )
    tolerance = 128 * np.finfo(float).eps
    if np.any(survival_prob < -tolerance) or np.any(survival_prob > 1 + tolerance):
        raise ValueError("Survival probabilities must lie between zero and one.")
    probability = np.clip(survival_prob, 0, 1)
    radicand = alpha**2 + 4 * (1 - alpha) * (1 - probability)
    return alpha * (0.5 - 1 / dimension) + np.sqrt(radicand) / 2


def cdo_hilbert_schmidt_divergence(
    *,
    dimension: int,
    dyson_index: int,
    survival_prob: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdo_form_factor: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_aligned_series(cdo_form_factor, survival_prob)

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

    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=cdo_form_factor,
    )

    regular_term = -survival_prob * np.log1p(-alpha * (1 - 1 / dimension))
    singular_term = -xlogy(1 - survival_prob, alpha / dimension)
    return regular_term + singular_term
