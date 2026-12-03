import math
import operator
from collections.abc import Iterable

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...conversion import SourceDict
from ...scattering import RealSeries
from ..coupling_sweep import normalize_coupling_multipliers

type ChannelPairs = tuple[tuple[int, int], ...]

DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS = tuple(
    float(value) for value in np.geomspace(0.1, 10.0, 25)
)


def to_channel_pairs(values: Iterable[tuple[int, int]]) -> ChannelPairs:
    pairs = []
    for row in values:
        items = tuple(row)
        if len(items) != 2 or any(isinstance(i, (bool, np.bool_)) for i in items):
            raise ValueError("Channel pairs require two integer channel indices.")
        a, b = (operator.index(i) for i in items)
        if min(a, b) < 0 or a == b:
            raise ValueError("Channel pairs must be nonnegative and off-diagonal.")
        pairs.append((a, b))
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("Channel pairs must be nonempty and unique.")
    return tuple(pairs)


def to_inner_order(value: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Theory inner order must be an integer.")
    return operator.index(value)


def to_coupling_multipliers(value: object) -> RealSeries:
    coordinates = np.array(normalize_coupling_multipliers(value), dtype=np.float64)
    coordinates.flags.writeable = False
    return coordinates


def to_coupling_alphas(value: object) -> RealSeries:
    coordinates = np.array(value, dtype=np.float64, copy=True)
    if coordinates.ndim != 1 or not np.all(np.isfinite(coordinates)):
        raise ValueError("Coupling alphas must be a finite one-dimensional array.")
    coordinates[np.abs(coordinates) <= 1e-12] = 0.0
    coordinates.flags.writeable = False
    return coordinates


def theory_coupling_grid(
    values: object, *, sampled: RealSeries, baseline_alpha: float
) -> RealSeries:
    lower, upper = float(np.min(sampled)), float(np.max(sampled))
    if values is None:
        grid = np.geomspace(lower, upper, 121) if lower < upper else np.array([lower])
    else:
        grid = to_coupling_multipliers(values)
        if np.any(np.diff(grid) <= 0):
            raise ValueError("Theory coupling multipliers must be increasing.")
        if grid[0] > lower or grid[-1] < upper:
            raise ValueError("Theory coupling multipliers must cover the sampled range.")
    boundary = 10.0 ** (-baseline_alpha / 2)
    boundary_points = [boundary] if grid[0] <= boundary <= grid[-1] else []
    return to_coupling_multipliers(np.unique(np.r_[grid, sampled, boundary_points]))


def normalize_compound_profile(source: SourceDict | CompoundEnsemble) -> CompoundEnsemble:
    compound = CompoundEnsemble.create(source)
    maximum = float(np.max(compound.couplings, initial=0.0))
    if maximum == 0:
        raise ValueError("An all-zero coupling profile cannot be mean-normalized.")
    shape = compound.couplings / maximum
    target = math.sqrt(compound.ensemble.spectral_radius)
    target_maximum = target / float(np.mean(shape))
    if math.isclose(maximum, target_maximum, rel_tol=8 * np.finfo(float).eps):
        couplings = compound.couplings.copy()
    else:
        couplings = shape * target_maximum
    normalized = attrs.evolve(compound, couplings=couplings)
    normalized.couplings.flags.writeable = False
    return normalized
