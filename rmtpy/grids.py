import math
import operator
from collections.abc import Iterable, Sequence
from typing import SupportsIndex, cast

import numpy as np

type Support = tuple[float, float]


def to_increasing_energy_grid(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    energies_array = np.array(energies, dtype=np.float64, copy=True, order="C")
    if energies_array.ndim != 1 or energies_array.size < 2:
        raise ValueError("`energies` must be a 1D array with at least two entries.")
    if not np.all(np.isfinite(energies_array)):
        raise ValueError("`energies` must contain finite values.")
    if np.any(np.diff(energies_array) <= 0.0):
        raise ValueError("`energies` must be strictly increasing.")

    energies_array.flags.writeable = False
    return energies_array


def refine_energy_grid_near_zero(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    half_width: float = 0.5,
    scale: float = 0.005,
    num_points: SupportsIndex = 101,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    original = to_increasing_energy_grid(energies)
    if not original[0] <= 0.0 <= original[-1]:
        raise ValueError("`energies` must span zero.")
    for name, value in (("half_width", half_width), ("scale", scale)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"`{name}` must be finite and positive.")
    if isinstance(num_points, (bool, np.bool_)):
        raise ValueError("`num_points` must be an odd integer of at least three.")
    try:
        count = operator.index(num_points)
    except TypeError as error:
        raise ValueError(
            "`num_points` must be an odd integer of at least three."
        ) from error
    if count < 3 or count % 2 == 0:
        raise ValueError("`num_points` must be an odd integer of at least three.")

    ratio = float(half_width) / float(scale)
    if ratio > np.finfo(np.float64).max / 2:
        stretch = math.log(half_width) - math.log(scale) + math.log(2.0)
        unit = np.linspace(0.0, 1.0, (count + 1) // 2)
        positive = half_width * np.exp((unit - 1.0) * stretch)
        positive *= -np.expm1(-2.0 * unit * stretch)
    elif ratio == 0.0:
        positive = half_width * np.linspace(0.0, 1.0, (count + 1) // 2)
    else:
        positive = scale * np.sinh(np.linspace(0.0, np.arcsinh(ratio), (count + 1) // 2))
    positive[0], positive[-1] = 0.0, half_width
    central = np.concatenate((-positive[:0:-1], positive))
    central = central[(central >= original[0]) & (central <= original[-1])]
    refined = np.unique(np.concatenate((original, central)))
    refined[refined == 0.0] = 0.0
    return to_increasing_energy_grid(refined)


def to_support_pair(support: Iterable[float], /) -> tuple[float, float]:
    values = tuple(support)
    if len(values) != 2:
        raise ValueError("`support` must have length 2.")

    first, second = values
    return (float(first), float(second))


def validate_support(support: Sequence[float]) -> None:
    if len(support) != 2:
        raise ValueError("`support` must have length 2.")
    if not all(math.isfinite(endpoint) for endpoint in support):
        raise ValueError("`support` endpoints must be finite.")
    if support[0] >= support[1]:
        raise ValueError("`support` must be strictly increasing.")


def is_support(_inst: object, _attr: object, support: Sequence[float]) -> None:
    validate_support(support)


def array_of_floats(
    *,
    support: Support,
    num_pts: int,
    log_base: float | None = None,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_support(support)
    if log_base is None:
        return np.linspace(*support, num_pts)
    else:
        return np.logspace(*support, num_pts, base=log_base)


def compute_bin_centers(
    bins: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if bins.ndim != 1:
        raise ValueError("`bins` must be one-dimensional.")
    if len(bins) < 2:
        raise ValueError("At least two histogram bin edges are required.")
    if np.any(np.diff(bins) <= 0):
        raise ValueError("`bins` must be strictly increasing.")

    if np.all(bins > 0.0):
        neighbor_ratio = cast(np.floating, bins[1] / bins[0])
        if np.allclose(bins[1:] / bins[:-1], neighbor_ratio):
            return np.sqrt(bins[:-1] * bins[1:])

    return (bins[:-1] + bins[1:]) / 2


def scale_support(
    support: tuple[float, float],
    /,
    *,
    scale: float,
) -> tuple[float, float]:
    return (scale * support[0], scale * support[1])
