from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Power:
    ordinary: NDArray[np.float64]
    connected: NDArray[np.float64]
    ordinary_se: NDArray[np.float64]
    connected_se: NDArray[np.float64]
    plugin: NDArray[np.float64]
    ordinary_spread: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Window:
    weights: np.ndarray
    log_scale: float
    pivot: float | Fraction | None = None
    center: float = 0.0
    width: float = 1.0
    weight_change: float = 0.0
    scatter: float = 0.0
    core: int = 0
    total_offset: float = 0.0
    power_offset: float = 0.0


def window_spec(window):
    if window is None:
        return None
    if not isinstance(window, dict):
        raise ValueError("Supply a hard or Gaussian window")
    kind = window.get("kind")
    if kind == "hard":
        if (
            set(window) != {"kind", "left", "right", "closed"}
            or type(window["closed"]) is not bool
        ):
            raise ValueError("Specify left, right and closed for both endpoints")
        left, right = float(window["left"]), float(window["right"])
        if not np.isfinite([left, right]).all() or left >= right:
            raise ValueError("Require finite increasing boundaries")
        return dict(kind=kind, left=left, right=right, closed=window["closed"])
    if kind == "gaussian" and set(window) == {"kind", "center", "width"}:
        center, width = float(window["center"]), float(window["width"])
        if not np.isfinite([center, width]).all() or width <= 0:
            raise ValueError(
                "Require finite center and positive finite Gaussian standard deviation"
            )
        return dict(kind=kind, center=center, width=width)
    raise ValueError("Unknown spectral window")


def _nearest(x, center):
    with np.errstate(over="ignore"):
        distances = abs(x - center)
    i = distances.argmin()
    possible = x[distances == distances[i]]
    lo, hi = float(possible.min()), float(possible.max())
    if lo == hi or center <= lo:
        return lo
    if center >= hi:
        return hi
    lo = float(possible[possible <= center].max())
    hi = float(possible[possible >= center].min())
    return lo if Fraction(lo) + Fraction(hi) >= 2 * Fraction(center) else hi


def _relative_logs(x, pivot, center, width):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        separation = x - pivot
        left = center - pivot
        right = center - x
        midpoint = 0.5 * left + 0.5 * right
        logs = (separation / width) * (midpoint / width)
        uncertain = (
            ~np.isfinite(logs)
            | (abs(midpoint) < 0.01 * np.maximum(abs(left), abs(right)))
            | (abs(midpoint) < np.finfo(float).tiny)
            | (logs == 0)
        )
    for i in np.flatnonzero(uncertain & (x != pivot)):
        a, b, c = Fraction(float(x[i])), Fraction(pivot), Fraction(center)
        difference = (a - b) * (2 * c - a - b) / (2 * Fraction(width) ** 2)
        logs[i] = float(difference) if difference > -750 else -np.inf
    logs[x == pivot] = 0
    return logs


def _resolved_logs(levels, center, width):
    distance = [abs(x - Fraction(center)) for x in levels]
    i = distance.index(min(distance))
    peak = distance[i] ** 2
    norm = 2 * Fraction(width) ** 2
    logs = [(peak - x * x) / norm for x in distance]
    relative = np.array([float(x) if x > -750 else -np.inf for x in logs])
    return relative, levels[i]


def level_weights(levels, *, window, correction=None) -> Window:
    x = np.asarray(levels, dtype=float)
    if window["kind"] == "hard":
        left, right = window["left"], window["right"]
        inside = (
            (x >= left) & (x <= right) if window["closed"] else (x > left) & (x < right)
        )
        return Window(inside.astype(float), 0.0, core=int(inside.sum()))
    center, width = float(window["center"]), float(window["width"])
    if correction is not None and np.any(correction):
        resolved = [Fraction(a) + Fraction(b) for a, b in zip(x, correction, strict=True)]
        logs, pivot = _resolved_logs(resolved, center, width)
    else:
        pivot = _nearest(x, center)
        logs = _relative_logs(x, pivot, center, width)
    if isinstance(pivot, Fraction):
        exponent = (pivot - Fraction(center)) ** 2 / (2 * Fraction(width) ** 2)
        offset = -float(exponent) if exponent <= np.finfo(float).max else -np.inf
    else:
        with np.errstate(over="ignore"):
            distance = np.float64(pivot) - center
            scaled = (
                distance / width
                if np.isfinite(distance)
                else pivot / width - center / width
            )
            offset = -0.5 * scaled * scaled
    delta = np.expm1(logs)
    total = float(delta.sum())
    centered = delta - total / len(x)
    scatter = float(centered @ centered)
    weights = np.exp(logs)
    tail = weights < 0.5
    core = len(x) - int(tail.sum())
    if core == len(x):
        change = total
        excess = -core * scatter
    else:
        changes = np.where(tail, weights, delta)
        change = float(changes.sum())
        excess = 2 * core * weights[tail].sum() + change**2 - core * (changes @ changes)
    return Window(
        weights,
        float(offset),
        pivot,
        center,
        width,
        total,
        scatter,
        core,
        change,
        float(excess),
    )


def _check_blocks(dimension: int, multiplicity: int) -> None:
    if multiplicity not in (1, 2) or dimension < 1 or dimension % multiplicity:
        raise ValueError("Expected a complete set of singlets or doublets.")


def _arguments(x, times, multiplicity, window):
    levels = np.asarray(x, dtype=float)
    times = np.asarray(times, dtype=float)
    if levels.ndim != 1 or times.ndim != 1:
        raise ValueError("Expected levels and times as vectors.")
    _check_blocks(levels.size, multiplicity)
    argument = times if window is None else times / multiplicity
    with np.errstate(over="ignore", invalid="ignore"):
        phases = np.outer(argument, levels)
    if not np.isfinite(phases).all():
        raise ValueError("Level × argument must be finite.")
    return phases


def complete_power(levels, *, times, multiplicity):
    """Return the complete trace, ordinary power and its deficit on one level vector.

    Include all D levels, including both members of each doublet. The Fourier
    phase is −x t. Raw E uses physical t in 1/E. Mapped x uses its own conjugate
    coordinate. multiplicity checks divisibility of D without rescaling time.

    The power is |Z/D|². Near unity the centered phase deviations retain the small
    deficit. Invalid block sizes and nonfinite phase products raise ValueError.
    """
    phases = _arguments(levels, times, multiplicity, None)
    trace = np.exp(-1j * phases).sum(axis=1)
    ordinary = np.abs(trace / phases.shape[1]) ** 2
    deficit = 1 - ordinary
    coherent = ordinary > 0.5
    if coherent.any():
        energies = np.asarray(levels, dtype=float)
        center = 0.5 * energies.min() + 0.5 * energies.max()
        angles = np.outer(np.asarray(times, dtype=float)[coherent], energies - center)
        deviations = np.expm1(-1j * angles)
        deviations -= deviations.mean(axis=1, keepdims=True)
        deficit[coherent] = (np.abs(deviations) ** 2).mean(axis=1)
        ordinary[coherent] = 1 - deficit[coherent]
    return trace, ordinary, deficit


def trace_amplitude(
    x, *, times, window: Window | None, multiplicity: int, widths: None
) -> np.ndarray:
    if widths is not None:
        raise ValueError("Expected levels without widths.")
    terms = np.exp(-1j * _arguments(x, times, multiplicity, window))
    if window is not None:
        if window.weights.shape != np.shape(x) or not np.isfinite(window.weights).all():
            raise ValueError("Require one finite weight per level")
        terms *= window.weights
    return terms.sum(axis=1)


def trace_increment(x, *, arguments, origin, window):
    terms = np.expm1(-1j * np.outer(arguments, x - origin))
    if window is None:
        return terms.sum(axis=1), None
    increment = (terms * window.weights).sum(axis=1)
    total = window.weights.sum()
    if total:
        terms -= (increment / total)[:, None]
    deficit = total * (abs(terms) ** 2 * window.weights).sum(axis=1)
    return increment, deficit


def _scale_logs(windows):
    if windows[0].pivot is None:
        offsets = np.array([w.log_scale for w in windows])
        return offsets - offsets.max()
    center, width = windows[0].center, windows[0].width
    if any(isinstance(w.pivot, Fraction) for w in windows):
        logs, _ = _resolved_logs([Fraction(w.pivot) for w in windows], center, width)
        return logs
    pivots = np.array([w.pivot for w in windows])
    return _relative_logs(pivots, _nearest(pivots, center), center, width)


def common_weights(windows):
    if not windows:
        return np.empty(0), np.empty(0), None
    factors = np.exp(_scale_logs(windows))
    diagonal = np.array([w.weights @ w.weights for w in windows]) * factors**2
    return factors, diagonal, max(w.log_scale for w in windows)


def phase_origin(levels):
    lo = min(x.min() for x in levels)
    hi = max(x.max() for x in levels)
    if lo > 0 and all(x.min() == lo for x in levels):
        return lo
    if hi < 0 and all(x.max() == hi for x in levels):
        return hi
    return 0.5 * lo + 0.5 * hi if lo > 0 or hi < 0 else 0.0


def _weight_changes(windows, factors, totals):
    if not windows or windows[0].pivot is None:
        return None
    d = len(windows[0].weights)
    core = windows[0].core
    if core and all(w.core == core for w in windows) and factors.min() > 0.5:
        offsets = np.array([w.total_offset for w in windows])
        return core * np.expm1(_scale_logs(windows)) + factors * offsets
    if totals.min() <= 0.5 * d:
        return None
    loss = np.array([w.weight_change for w in windows])
    return d * np.expm1(_scale_logs(windows)) + factors * loss


def _fluctuations(amplitudes, increments, totals, factors, weight_changes):
    if increments is None:
        return _center(amplitudes)
    shape = (len(totals),) + (1,) * (amplitudes.ndim - 1)
    scale = factors.reshape(shape)
    shifted = totals - totals[0] if weight_changes is None else weight_changes
    deviations = increments * scale + shifted.reshape(shape)
    small = np.max(abs(increments * scale), axis=0) < totals.max()
    return _center(np.where(small, deviations, amplitudes))


def _center(traces):
    shifted = traces - traces[0]
    return np.abs(shifted - shifted.mean(axis=0)) ** 2


def estimate_power(
    amplitudes,
    *,
    dimension: int,
    window: list[Window] | None,
    multiplicity: int,
    uncertainty: str,
    complete_rows: tuple[np.ndarray, np.ndarray] | None = None,
    increments=None,
    window_deficits=None,
    changes=None,
) -> Power:
    _check_blocks(dimension, multiplicity)
    if uncertainty != "delete_draw":
        raise ValueError("Power requires whole-draw deletion.")
    rows = np.asarray(amplitudes, dtype=np.complex128)
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise ValueError("Expected finite trace amplitudes indexed by draw and time.")
    n, size = rows.shape
    if window is not None and len(window) != n:
        raise ValueError("Require one window per complete row")
    missing = np.full(size, np.nan)
    if n == 0:
        return Power(*(missing.copy() for _ in range(6)))
    deficits = window_deficits
    if complete_rows is not None:
        powers, deficits = complete_rows
        if (
            window is not None
            or powers.shape != rows.shape
            or deficits.shape != rows.shape
        ):
            raise ValueError("Require power and deficit for every complete trace")
        deficits = deficits * dimension**2
        if increments is None:
            increments = rows - dimension
            near = rows.real > dimension / 2
            increments.real[near] = -(deficits[near] + rows.imag[near] ** 2) / (
                dimension + rows.real[near]
            )
    if window is not None and not any(w.weights.any() for w in window):
        return Power(*(missing.copy() for _ in range(6)))
    summary = _statistics(
        rows[:, None],
        increments=None if increments is None else increments[:, None],
        deficits=None if deficits is None else deficits[:, None],
        contrast=None,
        dimension=dimension,
        multiplicity=multiplicity,
        windows=window,
        deletions=True,
        single=None,
        coordinates=changes,
    )
    if changes is not None:
        for name in ("ordinary", "connected"):
            changes[name] = summary.changes[name][:, 0]
    values = summary.values
    return Power(
        ordinary=values["ordinary"][0],
        connected=values["connected"][0],
        plugin=values["plugin"][0],
        ordinary_se=values["ordinary_se"][0],
        connected_se=values["connected_se"][0],
        ordinary_spread=values["ordinary_spread"][0],
    )


@dataclass(frozen=True)
class TracePair:
    amplitude: np.ndarray
    increment: np.ndarray
    deficit: np.ndarray
    contrast: np.ndarray


def trace_pair(levels, *, widths, arguments, window: Window | None, origin=0.0):
    x = np.asarray(levels, dtype=float)
    u = np.asarray(arguments, dtype=float)
    gamma = np.asarray(widths, dtype=float)
    if (
        gamma.shape != x.shape
        or not np.isfinite(gamma).all()
        or np.any(gamma < 0)
        or np.any(u < 0)
    ):
        raise ValueError("Require nonnegative arguments and one finite width per pole")
    phases = _arguments(x, u, 1, None)
    weights = np.ones_like(x) if window is None else window.weights
    if weights.shape != x.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Require one nonnegative finite weight per pole")
    with np.errstate(over="ignore"):
        decay = np.outer(u, gamma) * -0.5
    phase_terms = -1j * phases
    relative = -1j * np.outer(u, x - origin) if origin else phase_terms
    damped_terms = relative + decay
    centers = np.exp(phase_terms) * weights
    damped = centers * np.exp(decay)
    z = np.stack((centers.sum(axis=1), damped.sum(axis=1)))
    difference = (centers * np.expm1(decay)).sum(axis=1)
    contrast = ((z[1] + z[0]).conj() * difference).real
    increments = np.stack(
        [(np.expm1(terms) * weights).sum(axis=1) for terms in (relative, damped_terms)]
    )
    total = weights.sum()
    deficit = total**2 - abs(z) ** 2
    origin = 0.5 * x.min() + 0.5 * x.max()
    for mode in range(2):
        coherent = abs(z[mode]) ** 2 > 0.5 * total**2
        if not coherent.any():
            continue
        exponent = -1j * np.outer(u[coherent], x - origin)
        if mode:
            exponent += decay[coherent]
        deviations = np.expm1(exponent)
        deviations -= ((deviations * weights).sum(axis=1) / total)[:, None]
        variance = (abs(deviations) ** 2 * weights).sum(axis=1)
        if mode:
            variance -= (np.expm1(2 * decay[coherent]) * weights).sum(axis=1)
        deficit[mode, coherent] = total * variance
    return TracePair(z, increments, deficit, contrast)


def deletion_error(changes):
    n = len(changes)
    if n < 2:
        return np.full(changes.shape[1:], np.nan)
    shifted = changes - changes[0]
    centered = shifted - shifted.mean(axis=0)
    return np.sqrt((n - 1) / n) * np.hypot.reduce(centered, axis=0)


@dataclass(frozen=True)
class PairedPower:
    values: dict[str, np.ndarray]
    changes: dict[str, np.ndarray]


def paired_power(
    rows: list[TracePair],
    *,
    dimension,
    windows,
    multiplicity,
    deletions=True,
    single=None,
):
    n = len(rows)
    if (
        not n
        or dimension < 1
        or (
            windows is not None
            and (
                len(windows) != n
                or multiplicity <= 0
                or dimension % multiplicity
                or any(w.weights.shape != (dimension,) for w in windows)
            )
        )
    ):
        raise ValueError("Require compatible complete rows and one window per draw")
    return _statistics(
        np.stack([r.amplitude for r in rows]),
        increments=np.stack([r.increment for r in rows]),
        deficits=np.stack([r.deficit for r in rows]),
        contrast=np.stack([r.contrast for r in rows]),
        dimension=dimension,
        multiplicity=multiplicity,
        windows=windows,
        deletions=deletions,
        single=single,
    )


def _cross_products(amplitudes, dominant):
    others = amplitudes.sum(axis=0) - amplitudes
    others[dominant] = amplitudes[:dominant].sum(axis=0) + amplitudes[dominant + 1 :].sum(
        axis=0
    )
    return (amplitudes.conj() * others).real


def _statistics(
    rows,
    *,
    increments,
    deficits,
    contrast,
    dimension,
    multiplicity,
    windows,
    deletions,
    single,
    coordinates=None,
):
    """Reduce aligned trace amplitudes with a shared normalization across draws.

    Complete powers use D². A window uses phase −x t/g and denominator D g times
    the retained mean of Σ w², with D counted before windowing. For a Gaussian, w =
    exp(−(x−center)²/(2 width²)) in the chosen coordinate. Pool both sums before
    dividing.

    Ordinary power uses the mean squared modulus. Connected power uses the complex
    sample variance with divisor n−1 where supported. Return PairedPower with
    values and any requested deletion changes. Zero pooled weight is invalid. A
    deletion may lose support even when the full estimate exists.
    """
    n = len(rows)
    if windows is None:
        factors = np.ones(n)
        normalizers = np.full(n, float(dimension**2))
        totals = np.full(n, float(dimension))
    else:
        factors, diagonal, _ = common_weights(windows)
        normalizers = dimension * multiplicity * diagonal
        totals = factors * np.array([w.weights.sum() for w in windows])
    # Sum squared weights over the cohort before dividing, including in deletions.
    denominator = normalizers.sum()
    if not denominator > 0:
        raise ValueError("Require positive pooled squared weight")
    amplitudes = rows * factors[:, None, None]
    powers = abs(amplitudes) ** 2
    ordinary = powers.sum(axis=0) / denominator
    variation = spread = powers
    weight_changes = _weight_changes(windows, factors, totals)
    values = dict(ordinary=ordinary)
    residual = None
    observations = {}
    if deficits is not None:
        scaled = deficits * factors[:, None, None] ** 2
        coherent = powers.sum(axis=0) > 0.5 * (totals @ totals)
        if windows is None:
            values["deficit"] = scaled.sum(axis=0) / denominator
            ordinary[coherent] = 1 - values["deficit"][coherent]
        else:
            core = windows[0].core
            if core and all(w.core == core for w in windows):
                offset = np.array([w.power_offset for w in windows])
                residual = offset[:, None, None] - deficits
            elif weight_changes is not None:
                core = dimension
                scatter = np.array([w.scatter for w in windows])
                residual = -dimension * scatter[:, None, None] - deficits
            if residual is not None:
                variation = np.where(
                    coherent, residual * factors[:, None, None] ** 2, powers
                )
                if coordinates is not None:
                    coordinates["plateau"] = np.where(
                        coherent, core / (dimension * multiplicity), 0.0
                    )
                    coordinates["offset"] = variation.sum(axis=0) / denominator
            if coordinates is not None:
                observations["dephasing"] = scaled
        if weight_changes is not None:
            offset = weight_changes * (2 * core + weight_changes)
            spread = np.where(coherent, offset[:, None, None] - scaled, powers)
        elif np.all(totals == totals[0]) and np.all(normalizers == normalizers[0]):
            spread = np.where(coherent, -scaled, powers)
            if residual is None:
                variation = spread
    observations["ordinary"] = variation
    if contrast is not None:
        observations["contrast"] = contrast * factors[:, None] ** 2
        values["contrast"] = observations["contrast"].sum(axis=0) / denominator
    fluctuations = _fluctuations(amplitudes, increments, totals, factors, weight_changes)
    plugin = fluctuations.sum(axis=0) / denominator
    values["plugin"] = plugin
    values["connected"] = plugin * n / (n - 1) if n > 1 else np.full_like(plugin, np.nan)
    if single is not None:
        values["single"] = powers[single] * n / denominator
    if not deletions:
        return PairedPower(values, {})

    changes = {k: np.full_like(v, np.nan) for k, v in observations.items()}
    changes["connected"] = np.full_like(powers, np.nan)
    values["ordinary_spread"] = np.full_like(plugin, np.nan)
    if n > 1:
        shifted = spread - spread[0]
        values["ordinary_spread"] = (
            np.hypot.reduce(shifted - shifted.mean(axis=0), axis=0)
            * n
            / (np.sqrt(n - 1) * denominator)
        )
        remaining = denominator - normalizers
        rebuild = set()
        if windows is not None:
            dominant = int(normalizers.argmax())
            if normalizers[dominant] > denominator / 2 and (
                weight_changes is None or normalizers[dominant] > 0.75 * denominator
            ):
                rebuild.add(dominant)
            if weight_changes is None and np.count_nonzero(factors == 1) == 1:
                rebuild.add(int(factors.argmax()))
            for i in rebuild:
                remaining[i] = 1.0
        sparse = bool(
            rebuild
            and windows[0].pivot is not None
            and normalizers[dominant] > 0.75 * denominator
        )
        for name, data in observations.items():
            shape = (n,) + (1,) * (data.ndim - 1)
            ratio = data.sum(axis=0) / denominator
            changes[name] = (
                normalizers.reshape(shape) * ratio - data
            ) / remaining.reshape(shape)
        if sparse and n > 2:
            products = _cross_products(amplitudes, dominant)
            cross = products.sum(axis=0) / denominator
            changes["connected"] = changes["ordinary"] - (
                normalizers[:, None, None] * cross - 2 * products
            ) / ((n - 2) * remaining[:, None, None])
        elif n > 2:
            changes["connected"] = (
                (n - 1) * normalizers[:, None, None] * plugin - n * fluctuations
            ) / ((n - 2) * remaining[:, None, None])
        for i in rebuild:
            retained = windows[:i] + windows[i + 1 :]
            if not any(w.weights.any() for w in retained):
                for delta in changes.values():
                    delta[i] = np.nan
                continue
            keep = np.arange(n) != i
            reduced = _statistics(
                rows[keep],
                increments=None if increments is None else increments[keep],
                deficits=None if deficits is None else deficits[keep],
                contrast=None if contrast is None else contrast[keep],
                dimension=dimension,
                multiplicity=multiplicity,
                windows=retained,
                deletions=False,
                single=None,
            ).values
            scales, weights, _ = common_weights(retained)
            norm = dimension * multiplicity * weights.sum()
            squared = scales[:, None, None] ** 2
            changes["ordinary"][i] = reduced["ordinary"] - ordinary
            if residual is not None:
                refit = (squared * residual[keep]).sum(axis=0) / norm
                changes["ordinary"][i, coherent] = (
                    refit - variation.sum(axis=0) / denominator
                )[coherent]
            if "dephasing" in observations:
                changes["dephasing"][i] = (squared * deficits[keep]).sum(
                    axis=0
                ) / norm - scaled.sum(axis=0) / denominator
            if contrast is not None:
                changes["contrast"][i] = reduced["contrast"] - values["contrast"]
            if n > 2:
                if sparse:
                    pairs = _cross_products(
                        rows[keep] * scales[:, None, None], int(weights.argmax())
                    )
                    changes["connected"][i] = changes["ordinary"][i] - (
                        pairs.sum(axis=0) / norm - cross
                    ) / (n - 2)
                else:
                    changes["connected"][i] = reduced["connected"] - plugin * (n - 1) / (
                        n - 2
                    )
    if "dephasing" in changes:
        coordinates["phase_changes"] = changes.pop("dephasing")[:, 0]
    for name, delta in changes.items():
        values[name + "_se"] = deletion_error(delta)
    if windows is None and deficits is not None:
        values["deficit_se"] = values["ordinary_se"].copy()
    return PairedPower(values, changes)
