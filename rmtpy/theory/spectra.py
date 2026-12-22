import math
import warnings
from math import factorial

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import IntegrationWarning, quad
from scipy.special import j1


def _sinc_deficit(argument, phi):
    near_origin = np.abs(argument) <= 0.5
    squared = argument[near_origin] ** 2
    coefficients = [(-1) ** (k + 1) / factorial(2 * k + 1) for k in range(1, 8)]
    deficit = np.array(1 - phi)
    deficit[near_origin] = squared * np.polynomial.polynomial.polyval(
        squared, coefficients
    )
    return deficit


def poisson_power(
    times: NDArray[np.float64],
    *,
    dimension: int,
    multiplicity: int,
    radius: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if multiplicity not in (1, 2) or dimension < 1 or dimension % multiplicity:
        raise ValueError("Uniform blocks must cover every state.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a finite positive radius.")

    blocks = dimension // multiplicity
    with np.errstate(over="ignore", invalid="ignore"):
        argument = radius * np.asarray(times, dtype=np.float64)
    if argument.ndim != 1 or not np.isfinite(argument).all():
        raise ValueError("Expected a vector of finite radius × time values.")

    phi = np.ones_like(argument)
    np.divide(np.sin(argument), argument, out=phi, where=argument != 0)
    ordinary = 1 / blocks + (1 - 1 / blocks) * phi**2
    connected = _sinc_deficit(argument, phi) * (1 + phi) / blocks
    return ordinary, connected


def poisson_calibration(times, *, dimension, multiplicity, radius):
    ordinary, connected = poisson_power(
        times, dimension=dimension, multiplicity=multiplicity, radius=radius
    )
    blocks = dimension // multiplicity
    return ordinary, (blocks - 1) * connected


def unit_plateau(tau, *, dyson_index: int) -> np.ndarray:
    x = np.abs(np.asarray(tau, dtype=float))
    if dyson_index == 1:
        values = np.empty_like(x)
        ramp = x <= 1
        values[ramp] = x[ramp] * (2 - np.log1p(2 * x[ramp]))
        y = x[~ramp]
        values[~ramp] = 2 - y * np.log1p(1 / (y - 0.5))
        return values
    if dyson_index == 2:
        return np.minimum(x, 1.0)
    if dyson_index == 4:
        values = np.ones_like(x)
        values[x == 1] = np.nan
        ramp = (x < 2) & (x != 1)
        y = x[ramp]
        values[ramp] = y * (2 - np.log(np.abs(1 - y))) / 4
        return values
    if dyson_index == 0:
        return np.ones_like(x)
    raise ValueError("Unknown Dyson index")


WINDOW_CONVOLUTION_ATOL = 1e-11
WINDOW_CONVOLUTION_RTOL = 1e-9
WINDOW_GAUSSIAN_CUTOFF = 12.0


def gaussian_bulk(
    times: np.ndarray, *, dyson_index: int, dimension: int, width: float
) -> np.ndarray:
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Gaussian window width must be positive and finite.")
    values = np.asarray(times, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Form-factor times must be finite.")
    if dimension <= 0:
        raise ValueError("Form-factor dimension must be positive.")
    if dyson_index not in (1, 2, 4):
        return np.full(values.shape, 1 / dimension)
    step = (2 if dyson_index == 4 else 1) / width / (2 * math.pi)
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


def bulk_connected(
    times, *, symmetry: str, dimension: int, coordinate: str, radius: float | None = None
):
    beta = {"GOE": 1, "GUE": 2, "GSE": 4}.get(symmetry)
    if beta is None or type(dimension) is not int or dimension <= 1:
        raise ValueError("Require a supported Wigner-Dyson symmetry and D > 1")
    g = 2 if beta == 4 else 1
    if dimension % g:
        raise ValueError("GSE dimension must be even")
    times = np.asarray(times, dtype=float)
    if coordinate == "raw":
        if radius is None or not math.isfinite(radius) or radius <= 0:
            raise ValueError("Require a finite positive radius")
        tau = times * radius / (4 * dimension / g)
    elif coordinate == "ensemble":
        tau = times / (2 * np.pi / g)
    else:
        raise ValueError("No bulk prediction for this coordinate")
    if not np.isfinite(tau).all():
        raise ValueError("Require finite scaled times")
    return g * unit_plateau(tau, dyson_index=beta) / dimension


def bulk_calibration(
    times, *, symmetry: str, dimension: int, coordinate: str, radius: float | None = None
):
    connected = bulk_connected(
        times,
        symmetry=symmetry,
        dimension=dimension,
        coordinate=coordinate,
        radius=radius,
    )
    times = np.asarray(times, dtype=float)
    if coordinate == "ensemble":
        argument = times * dimension / 2
        amplitude = np.sinc(argument / np.pi)
        deficit = _sinc_deficit(argument, amplitude)
    else:
        argument = radius * times
        amplitude = np.divide(
            2 * j1(argument), argument, out=np.ones_like(argument), where=argument != 0
        )
        deficit = np.array(1 - amplitude)
        near_origin = np.abs(argument) <= 0.5
        squared = (argument[near_origin] / 2) ** 2
        coefficients = [
            (-1) ** (k + 1) / (factorial(k) * factorial(k + 1)) for k in range(1, 8)
        ]
        deficit[near_origin] = squared * np.polynomial.polynomial.polyval(
            squared, coefficients
        )
    ordinary = amplitude**2 + connected
    return ordinary, deficit * (1 + amplitude) - connected


def full_power(
    times, *, symmetry: str, dimension: int, coordinate: str, radius: float | None = None
):
    ordinary, _ = bulk_calibration(
        times,
        symmetry=symmetry,
        dimension=dimension,
        coordinate=coordinate,
        radius=radius,
    )
    return ordinary


def uniform_window(times, *, dimension, multiplicity, radius, window):
    u = np.asarray(times, dtype=float) / multiplicity
    if window["kind"] == "hard":
        left = max(-radius, window["left"])
        right = min(radius, window["right"])
        if right <= left:
            raise ValueError("Window has zero support")
        fraction = (right - left) / (2 * radius)
        _, variance = poisson_power(
            u, dimension=1, multiplicity=1, radius=(right - left) / 2
        )
        complement = (1 - fraction) + fraction * variance
        coherence = fraction * (1 - variance)
    else:
        center, width = window["center"], window["width"]
        if abs(center) > radius:
            raise ValueError("No Gaussian prediction outside the band")
        left = max(-12.0, (-radius - center) / width)
        right = min(12.0, (radius - center) / width)
        second = quad(lambda y: math.exp(-y * y), left, right)[0]

        def transform(omega):
            return sum(
                phase
                * quad(
                    lambda y: math.exp(-y * y / 2), left, right, weight=weight, wvar=omega
                )[0]
                for phase, weight in ((1, "cos"), (-1j, "sin"))
            )

        coherence = (
            np.array([abs(transform(omega)) ** 2 for omega in u * width])
            * width
            / (2 * radius * second)
        )
        complement = 1 - coherence
        for i in np.flatnonzero(complement < np.sqrt(np.finfo(float).eps)):

            def deviation(x, argument=u[i]):
                return np.expm1(-0.5 * ((x - center) / width) ** 2 - 1j * x * argument)

            mean = quad(deviation, -radius, radius, complex_func=True)[0] / (2 * radius)
            scatter = quad(
                lambda x, mean=mean: abs(deviation(x) - mean) ** 2, -radius, radius
            )[0]
            complement[i] = scatter / (width * second)
            coherence[i] = 1 - complement[i]
    connected = complement / dimension
    return connected + coherence / multiplicity, connected
