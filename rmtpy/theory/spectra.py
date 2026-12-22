from math import factorial

import numpy as np
from numpy.typing import NDArray


def poisson_power(
    times: NDArray[np.float64],
    *,
    dimension: int,
    multiplicity: int,
    radius: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if multiplicity != 2 or dimension < 2 or dimension % multiplicity:
        raise ValueError("The paired uniform law requires complete doublets.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a finite positive radius.")

    pairs = dimension // multiplicity
    with np.errstate(over="ignore", invalid="ignore"):
        argument = radius * np.asarray(times, dtype=np.float64)
    if argument.ndim != 1 or not np.isfinite(argument).all():
        raise ValueError("Expected a vector of finite radius × time values.")

    phi = np.ones_like(argument)
    np.divide(np.sin(argument), argument, out=phi, where=argument != 0)
    one_minus_phi = 1 - phi
    near_origin = np.abs(argument) <= 0.5
    squared = argument[near_origin] ** 2
    coefficients = [(-1) ** (k + 1) / factorial(2 * k + 1) for k in range(1, 8)]
    one_minus_phi[near_origin] = squared * np.polynomial.polynomial.polyval(
        squared, coefficients
    )

    ordinary = 1 / pairs + (1 - 1 / pairs) * phi**2
    connected = one_minus_phi * (1 + phi) / pairs
    return ordinary, connected
