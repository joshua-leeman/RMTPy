import math
import operator
import warnings
from collections.abc import Iterable

import attrs
import numpy as np
from scipy.integrate import quad

from .spectra import unit_plateau

type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type RealSeries = np.ndarray[tuple[int], np.dtype[np.floating]]


def positive_tolerance(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Quadrature tolerances must be real numbers.")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Quadrature tolerances must be positive and finite.")
    return value


@attrs.frozen(kw_only=True, eq=False)
class EnhancementReference:
    value: RealArray
    absolute_error: RealArray
    messages: tuple[str, ...]


def _bulk_form_factor(tau: float, beta: int) -> float:
    return float(unit_plateau(tau, dyson_index=beta))


def _cluster_form_factor(tau: float, beta: int) -> float:
    if beta == 1 and tau > 5:
        x = 0.5 / tau
        return sum(x ** (2 * p) / (2 * p + 1) for p in range(1, 12))
    return 1 - _bulk_form_factor(tau, beta)


def _transform(t: float, beta: int, atol: float, rtol: float) -> tuple[float, float, str]:
    if t < 1:
        edges = [0.0, 1.0, math.inf if beta == 1 else 2.0]

        def integrand(tau: float) -> float:
            return math.exp(-t * tau) * _cluster_form_factor(tau, beta)

        factor = -t
        offset = 1 + 2 / beta
    else:
        edges = [0.0, 1.0]
        while edges[-1] < t:
            edges.append(min(2 * edges[-1], t))
        if beta == 4:
            edges.append(2 * t if t <= np.finfo(float).max / 2 else math.inf)
        if math.isfinite(edges[-1]):
            edges.append(math.inf)

        def integrand(u: float) -> float:
            damping = math.exp(-u)
            if damping == 0:
                return 0.0
            return damping * _bulk_form_factor(u / t, beta)

        factor = 1.0
        offset = 2 / beta

    total, error = 0.0, 0.0
    messages = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        result = quad(
            integrand,
            lower,
            upper,
            epsabs=atol / (len(edges) - 1),
            epsrel=rtol,
            full_output=1,
            limit=200,
        )
        total += result[0]
        error += result[1]
        if len(result) > 3:
            messages.append(str(result[3]))
    message = "\n".join(dict.fromkeys(messages))
    if message:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return offset + factor * total, abs(factor) * error, message


def elastic_enhancement_reference(
    total_transmission: Iterable[float] | RealArray,
    *,
    dyson_index: int,
    atol: float = 1e-9,
    rtol: float = 1e-8,
) -> EnhancementReference:
    if isinstance(dyson_index, (bool, np.bool_)):
        raise TypeError("The Dyson index must be an integer.")
    beta = operator.index(dyson_index)
    if beta not in (1, 2, 4):
        raise ValueError("Enhancement references support Dyson indices 1, 2, and 4.")
    atol, rtol = positive_tolerance(atol), positive_tolerance(rtol)
    grid = np.asarray(tuple(total_transmission), dtype=np.float64)
    if (
        grid.ndim != 1
        or not grid.size
        or not np.all(np.isfinite(grid))
        or np.any(grid < 0)
    ):
        raise ValueError("Reference transmissions must be a finite nonnegative series.")
    values, errors = np.empty_like(grid), np.zeros_like(grid)
    messages = []
    for i, t in enumerate(grid):
        message = ""
        if t == 0:
            values[i] = 1 + 2 / beta
        elif beta == 2:
            values[i] = 1 - np.expm1(-t) / t
        else:
            values[i], errors[i], message = _transform(float(t), beta, atol, rtol)
        messages.append(message)
    return EnhancementReference(
        value=values, absolute_error=errors, messages=tuple(messages)
    )
