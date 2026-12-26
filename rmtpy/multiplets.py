from fractions import Fraction

import numpy as np

from .draws import SYKGeneration


def requires_centers(generation):
    return generation.multiplicity == 2 and generation.law != "Poisson"


def self_dual(matrix, generation, *, complement=False):
    dimension = len(matrix)
    if dimension % 2:
        return False
    if isinstance(generation, SYKGeneration):
        if generation.model.dyson_index != 4:
            return False
        basis = generation.model.majorana_fermion_basis
        charge = basis.charge_conjugation_unitary[basis.parity_block_slice].tocsr()
        if np.any(np.diff(charge.indptr) != 1):
            return False
        partners, phase = charge.indices, charge.data
    else:
        half = dimension // 2
        partners = np.roll(np.arange(dimension), half)
        phase = np.repeat([-1, 1], half)
    if complement:
        weights = matrix.diagonal()
        return (
            np.count_nonzero(matrix) == np.count_nonzero(weights)
            and np.all((weights != 0) != (weights[partners] != 0))
            and np.all(weights + weights[partners] == weights.max())
        )
    for start in range(0, dimension, 64):
        tile = slice(start, start + 64)
        dual = matrix[partners[tile, None], partners].conj()
        dual *= phase[tile, None] * phase.conj()
        if not np.array_equal(dual, matrix[tile]):
            return False
    return True


def levels(row, generation):
    if not requires_centers(generation):
        return row.energies
    evidence = row.evidence
    if evidence is None or not np.isfinite(evidence).all():
        return None
    return np.repeat(evidence[: generation.dimension // 2], 2)


def validate(row, generation):
    evidence = row.evidence
    if not requires_centers(generation):
        if evidence is not None:
            raise ValueError("Unexpected closed center evidence")
        return
    n = generation.dimension
    if evidence is None or evidence.shape != (n,) or evidence.dtype != np.float64:
        raise ValueError("Missing closed center evidence")
    if np.isnan(evidence).all():
        return
    centers, low = np.split(evidence, 2)
    error = 64 * n * n * np.finfo(generation.precision).eps * row.scale
    if (
        not row.valid
        or not np.isfinite(evidence).all()
        or np.any(np.diff(centers) <= 0)
        or np.any(abs(low) > abs(np.spacing(centers)))
        or np.any(abs(centers.repeat(2) - row.energies) > error)
    ):
        raise ValueError("Invalid closed center evidence")


def _integers(values):
    ratios = [float(a).as_integer_ratio() for a in values.flat]
    scale = max(b for _, b in ratios)
    entries = [a * (scale // b) for a, b in ratios]
    return np.array(entries, dtype=object).reshape(values.shape), scale


def _rayleigh(matrix, vectors):
    h, scale = _integers(np.stack((matrix.real, matrix.imag)))
    a, b = h
    high, low = [], []
    for vector in vectors.T[::2]:
        (x, y), _ = _integers(np.stack((vector.real, vector.imag)))
        norm = x @ x + y @ y
        energy = Fraction(x @ (a @ x - b @ y) + y @ (a @ y + b @ x), scale * norm)
        high.append(float(energy))
        low.append(float(energy - Fraction(high[-1])))
    return np.array(high + low)


def separated(values):
    error = 32 * len(values) * np.finfo(float).eps * max(abs(values))
    gaps = np.diff(values)
    return (
        np.isfinite(values).all()
        and not np.any(gaps[::2] > error)
        and not np.any(gaps[1::2] <= 2 * error)
    )


def centers(matrix, generation):
    n = len(matrix)
    unresolved = np.full(n, np.nan)
    if not self_dual(matrix, generation):
        return unresolved
    for start in range(0, n, 64):
        tile = slice(start, start + 64)
        if not np.array_equal(matrix[tile], matrix[:, tile].conj().T):
            return unresolved
    if np.count_nonzero(matrix) == np.count_nonzero(matrix.diagonal()):
        roots = np.sort(matrix.diagonal().real.astype(float))[::2]
        if np.any(np.diff(roots) <= 0):
            return unresolved
        return np.r_[roots, np.zeros_like(roots)]
    try:
        if n <= 8:
            values, vectors = np.linalg.eigh(matrix.astype(complex, copy=False))
        else:
            values = np.linalg.eigvalsh(matrix.astype(complex, copy=False))
    except np.linalg.LinAlgError:
        return unresolved
    if not separated(values):
        return unresolved
    if n <= 8:
        return _rayleigh(matrix, vectors)
    return np.r_[values.reshape(-1, 2).mean(axis=1), np.zeros(n // 2)]


def boundary_levels(row, generation, window):
    values = levels(row, generation)
    if values is None or not requires_centers(generation):
        return values
    high, low = np.split(row.evidence, 2)
    return resolve_boundary(high, low, window)


def resolve_boundary(high, low, window):
    n = 2 * len(high)
    error = 32 * n * np.finfo(float).eps * max(abs(high))
    adjusted = high.copy()
    for edge in (window["left"], window["right"]):
        if n > 8 and np.any(abs(high - edge) <= error):
            return None
        tied = (high == edge) & (low != 0)
        if not tied.any():
            continue
        gap = min(np.diff(high))
        if np.any(abs(low[tied]) <= error * (error / gap)):
            return None
        adjusted[tied] = np.nextafter(edge, np.copysign(np.inf, low[tied]))
        other = window["right"] if edge == window["left"] else window["left"]
        if not window["closed"] and np.any(adjusted[tied] == other):
            return None
    return adjusted.repeat(2)
