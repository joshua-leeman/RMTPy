import numpy as np


def _precision(native, evolution):
    if evolution == "native":
        return np.dtype(native)
    if evolution == "mixed":
        return np.dtype("float32" if np.dtype(native) == np.float64 else "float64")
    raise ValueError("Use native or mixed evolution")


def phase_diagnostics(rows, *, times, generation, levels=None):
    raw = levels is None
    if raw:
        rows = tuple(rows)
        levels = (row.energies for row in rows)
    maximum = split = 0.0
    paired = generation.multiplicity == 2
    for x in levels:
        maximum = max(maximum, float(abs(x).max()))
        if paired:
            split = max(split, float(np.max(x[1::2] - x[::2])))
    residual = (
        max((row.residual for row in rows if row.residual is not None), default=None)
        if raw
        else None
    )
    return phase_bounds(maximum, split, residual, times=times, generation=generation)


def phase_bounds(maximum, split, residual, *, times, generation):
    epsilon = float(np.finfo(generation.precision).eps)
    argument = np.abs(np.asarray(times, dtype=float))
    sensitivity = argument * (maximum * epsilon)
    evidence = dict(phase_per_relative_epsilon=sensitivity)
    half_precision = np.sqrt(epsilon)
    unresolved = sensitivity >= half_precision
    if residual is not None:
        evidence["residual_times_time"] = argument * residual
        if generation.law != "Poisson":
            unresolved |= evidence["residual_times_time"] >= half_precision
    if generation.multiplicity == 2:
        evidence["max_split_phase"] = argument * split
        unresolved |= evidence["max_split_phase"] >= half_precision
    evidence["phase_unresolved"] = unresolved
    return evidence


def amplitudes(levels, vectors, *, initial_index, times, tile, evolution="native"):
    dimension = len(levels)
    if (
        not 0 <= initial_index < dimension
        or type(initial_index) is not int
        or type(tile) is not int
        or tile < 1
        or vectors.shape != (dimension, dimension)
        or vectors.dtype.char not in "fdFD"
        or not np.isfinite(vectors).all()
        or levels.shape != (dimension,)
        or levels.dtype.kind not in "iuf"
    ):
        raise ValueError("Invalid basis seed, eigensystem or tile size")
    times = np.asarray(times)
    if times.ndim != 1 or times.size == 0 or times.dtype.kind not in "iuf":
        raise ValueError("Supply a nonempty vector of physical times")
    energies = levels.astype(float)
    center = 0.5 * energies.min() + 0.5 * energies.max()
    offsets = energies - center
    radius = abs(offsets).max()
    precision = _precision(vectors.real.dtype, evolution)
    dtype = np.dtype(precision.char.upper())
    V = np.asarray(
        vectors, dtype=dtype if np.iscomplexobj(vectors) else precision, order="F"
    )
    initial = V[initial_index].conj().copy()
    seed_weights = abs(initial) ** 2
    roundoff = max(np.finfo(vectors.real.dtype).eps, np.finfo(precision).eps)
    if abs(np.vdot(initial, initial) - 1) > 64 * dimension * roundoff:
        raise FloatingPointError("evolution")
    shape = dimension, min(tile, len(times))
    phases = np.empty(shape, dtype=np.complex128, order="F")
    weights = np.empty(shape, dtype=dtype, order="F")
    psi = np.empty_like(weights)
    for start in range(0, len(times), tile):
        interval = slice(start, min(start + tile, len(times)))
        t = times[interval].astype(float)
        phase = phases[:, : len(t)]
        phase.real.fill(0)
        with np.errstate(invalid="ignore", over="ignore"):
            np.multiply(-energies[:, None], t, out=phase.imag)
            near_identity = radius * abs(t) <= 1
        if not np.isfinite(phase).all():
            raise FloatingPointError("nonfinite_phase")
        phase.imag[:, near_identity] = -offsets[:, None] * t[near_identity]
        np.expm1(phase, out=phase, where=near_identity)
        np.exp(phase, out=phase, where=~near_identity)
        weighted = weights[:, : len(t)]
        np.multiply(phase, initial[:, None], out=weighted)
        state = psi[:, : len(t)]
        if np.iscomplexobj(V):
            np.matmul(V, weighted, out=state)
        else:
            np.matmul(V, weighted.real, out=state.real)
            np.matmul(V, weighted.imag, out=state.imag)
        result = state.astype(np.complex128)
        if near_identity.any():
            increments = phase[:, near_identity].astype(dtype, copy=False)
            result[initial_index, near_identity] = 1 + (seed_weights @ increments).astype(
                np.complex128
            )
            result[:, near_identity] *= np.exp(-1j * center * t[near_identity])
        yield interval, result
