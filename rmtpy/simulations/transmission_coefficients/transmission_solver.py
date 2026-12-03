import math
import warnings
from collections.abc import Callable

import numpy as np

from .transmission_covariance import ComplexArray

RESIDUAL_TOLERANCE: float = 1e-9
ABSOLUTE_TOLERANCE: float = 1e-8
RELATIVE_TOLERANCE: float = 1e-6
ENERGY_SEED_CACHE_BYTES = 8 * 1024**2


def _solve_from_energy_seed(
    residual: Callable[[ComplexArray], ComplexArray],
    initial: ComplexArray,
    seed: ComplexArray | None,
    solve: Callable[[ComplexArray], tuple[ComplexArray, float]],
) -> tuple[ComplexArray, float]:
    if seed is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                seed_error = float(np.max(np.abs(residual(seed))))
                initial_error = float(np.max(np.abs(residual(initial))))
            better = math.isfinite(seed_error) and seed_error < initial_error
        except ValueError, RuntimeWarning, np.linalg.LinAlgError, ArithmeticError:
            better = False
        if better:
            try:
                return solve(seed.copy())
            except RuntimeError:
                pass
    return solve(initial)
