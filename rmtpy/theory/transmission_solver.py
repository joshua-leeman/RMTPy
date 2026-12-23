import math
import warnings
from collections.abc import Callable

import numpy as np

from ..compounds import CompoundEnsemble
from ..families.resonances import coordinates
from ..grids import to_increasing_energy_grid
from .covariance import ComplexArray

RESIDUAL_TOLERANCE: float = 1e-9
ABSOLUTE_TOLERANCE: float = 1e-8
RELATIVE_TOLERANCE: float = 1e-6
ENERGY_SEED_CACHE_BYTES = 8 * 1024**2


def prediction_arguments(
    energies: np.ndarray,
    compound: CompoundEnsemble,
    channel_indices: tuple[int, ...] | None,
) -> tuple[np.ndarray, tuple[int, ...]]:
    values = np.asarray(coordinates(energies), dtype=float)
    energies = (
        values.copy()
        if values.shape == (1,) and np.isfinite(values).all()
        else to_increasing_energy_grid(values)
    )
    indices = (
        tuple(range(compound.num_open_channels))
        if channel_indices is None
        else tuple(channel_indices)
    )
    if (
        not indices
        or any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < compound.num_open_channels
            for i in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Selected channel indices must be distinct valid integers.")
    return energies, indices


def scaled_energies(energies: np.ndarray, radius: float) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        scaled = energies / radius
    if not np.all(np.isfinite(scaled)) or np.any((energies != 0) & (scaled == 0)):
        raise ValueError("Unrepresentable energy in radius units")
    return scaled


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
