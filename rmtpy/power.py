from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Power:
    ordinary: NDArray[np.float64]
    connected: NDArray[np.float64]
    ordinary_se: NDArray[np.float64]
    connected_se: NDArray[np.float64]
    plugin: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Window:
    weights: np.ndarray
    log_scale: float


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


def level_weights(levels, *, window) -> Window:
    x = np.asarray(levels, dtype=float)
    if window["kind"] == "hard":
        left, right = window["left"], window["right"]
        inside = (
            (x >= left) & (x <= right) if window["closed"] else (x > left) & (x < right)
        )
        return Window(inside.astype(float), 0.0)
    with np.errstate(over="ignore"):
        logs = -0.5 * ((x - window["center"]) / window["width"]) ** 2
    offset = float(logs.max())
    if not np.isfinite(offset):
        return Window(np.zeros_like(x), float("-inf"))
    return Window(np.exp(logs - offset), offset)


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


def common_weights(windows):
    offsets = np.array([w.log_scale for w in windows])
    shift = float(offsets.max(initial=-np.inf))
    if not np.isfinite(offsets).all():
        return np.zeros(len(windows)), np.zeros(len(windows)), None
    factors = np.exp(offsets - shift)
    diagonal = np.array([w.weights @ w.weights for w in windows]) * factors**2
    return factors, diagonal, shift


def _spread(values):
    shifted = values - values[0]
    return np.sqrt(np.sum((shifted - shifted.mean(axis=0)) ** 2, axis=0))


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
        return Power(*(missing.copy() for _ in range(5)))
    if window is None:
        traces = rows
        denominator = dimension**2
    else:
        factors, diagonal, _ = common_weights(window)
        traces = rows * factors[:, None]
        denominator = dimension * multiplicity * diagonal.mean()
        if denominator == 0:
            return Power(*(missing.copy() for _ in range(5)))

    if complete_rows is not None:
        powers, deficits = complete_rows
        if (
            window is not None
            or powers.shape != rows.shape
            or deficits.shape != rows.shape
        ):
            raise ValueError("Require power and deficit for every complete trace")
        ordinary = powers.mean(axis=0)
        coherent = ordinary > 0.5
        ordinary[coherent] = 1 - deficits[:, coherent].mean(axis=0)
        variation = np.where(coherent, deficits, powers)
    else:
        powers = np.abs(traces) ** 2
        ordinary = powers.mean(axis=0) / denominator
        if window is None:
            variation = powers / denominator
    fluctuations = _center(traces)
    plugin = fluctuations.mean(axis=0) / denominator
    if n == 1:
        return Power(ordinary, missing, missing.copy(), missing.copy(), plugin)
    connected = fluctuations.sum(axis=0) / ((n - 1) * denominator)
    factor = np.sqrt((n - 1) / n)
    connected_se = missing
    if window is None:
        ordinary_se = _spread(variation) / np.sqrt(n * (n - 1))
        if n >= 3:
            connected_se = (
                factor * _spread(fluctuations) * n / ((n - 1) * (n - 2) * denominator)
            )
        return Power(ordinary, connected, ordinary_se, connected_se, plugin)

    dominant = int(diagonal.argmax())
    retained_windows = window[:dominant] + window[dominant + 1 :]
    factors, remaining, _ = common_weights(retained_windows)
    if remaining.sum() == 0:
        return Power(ordinary, connected, missing, missing.copy(), plugin)
    retained = np.delete(rows, dominant, axis=0) * factors[:, None]
    totals = diagonal.sum() - diagonal
    totals[dominant] = remaining.sum()
    deleted_norm = dimension * multiplicity * totals[:, None] / (n - 1)
    deleted_power = powers.sum(axis=0) - powers
    deleted_power[dominant] = np.sum(np.abs(retained) ** 2, axis=0)
    ordinary_se = factor * _spread(deleted_power / ((n - 1) * deleted_norm))
    if n >= 3:
        deleted_scatter = fluctuations.sum(axis=0) - n / (n - 1) * fluctuations
        deleted_scatter[dominant] = _center(retained).sum(axis=0)
        connected_se = factor * _spread(deleted_scatter / ((n - 2) * deleted_norm))
    return Power(ordinary, connected, ordinary_se, connected_se, plugin)


@dataclass(frozen=True)
class TracePair:
    amplitude: np.ndarray
    increment: np.ndarray
    deficit: np.ndarray
    contrast: np.ndarray


def trace_pair(levels, *, widths, arguments, window: Window | None):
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
    damped_terms = phase_terms + decay
    centers = np.exp(phase_terms) * weights
    damped = centers * np.exp(decay)
    z = np.stack((centers.sum(axis=1), damped.sum(axis=1)))
    difference = (centers * np.expm1(decay)).sum(axis=1)
    contrast = ((z[1] + z[0]).conj() * difference).real
    increments = np.stack(
        [(np.expm1(terms) * weights).sum(axis=1) for terms in (phase_terms, damped_terms)]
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
    if windows is None:
        factors = np.ones(n)
        normalizers = np.full(n, float(dimension**2))
        totals = np.full(n, float(dimension))
    else:
        factors, diagonal, _ = common_weights(windows)
        normalizers = dimension * multiplicity * diagonal
        totals = factors * np.array([w.weights.sum() for w in windows])
    denominator = normalizers.sum()
    if not denominator > 0:
        raise ValueError("Require positive pooled squared weight")
    amplitudes = np.stack([r.amplitude for r in rows]) * factors[:, None, None]
    powers = abs(amplitudes) ** 2
    contrast = np.stack([r.contrast for r in rows]) * factors[:, None] ** 2
    deficits = np.stack([r.deficit for r in rows]) * factors[:, None, None] ** 2
    coherent = powers.sum(axis=0) > 0.5 * (totals @ totals)
    if np.all(totals == totals[0]):
        increments = np.stack([r.increment for r in rows]) * factors[:, None, None]
        traces = np.where(coherent, increments, amplitudes)
        variation = (
            np.where(coherent, -deficits, powers)
            if np.all(normalizers == normalizers[0])
            else powers
        )
    else:
        traces = amplitudes
        variation = powers
    fluctuations = _center(traces)
    plugin = fluctuations.sum(axis=0) / denominator
    values = dict(
        ordinary=powers.sum(axis=0) / denominator,
        contrast=contrast.sum(axis=0) / denominator,
        plugin=plugin,
        connected=plugin * n / (n - 1) if n > 1 else np.full_like(plugin, np.nan),
    )
    if windows is None:
        values["deficit"] = deficits.sum(axis=0) / denominator
        values["ordinary"][coherent] = 1 - values["deficit"][coherent]
    if single is not None:
        values["single"] = powers[single] * n / denominator
    if not deletions:
        return PairedPower(values, {})

    changes = dict(
        ordinary=np.full_like(powers, np.nan),
        connected=np.full_like(powers, np.nan),
        contrast=np.full_like(contrast, np.nan),
    )
    if n > 1:
        shifted = variation - variation[0]
        values["ordinary_spread"] = (
            np.hypot.reduce(shifted - shifted.mean(axis=0), axis=0)
            * n
            / (np.sqrt(n - 1) * denominator)
        )
        dominant = int(normalizers.argmax())
        remaining = denominator - normalizers
        recompute = windows is not None and normalizers[dominant] > denominator / 2
        if recompute:
            remaining[dominant] = 1.0
        for name, observations in (("ordinary", variation), ("contrast", contrast)):
            scale = (n,) + (1,) * (observations.ndim - 1)
            ratio = observations.sum(axis=0) / denominator
            changes[name] = (
                normalizers.reshape(scale) * ratio - observations
            ) / remaining.reshape(scale)
        if n > 2:
            changes["connected"] = (
                (n - 1) * normalizers[:, None, None] * plugin - n * fluctuations
            ) / ((n - 2) * remaining[:, None, None])
        if recompute:
            retained = windows[:dominant] + windows[dominant + 1 :]
            if any(w.weights.any() for w in retained):
                reduced = paired_power(
                    rows[:dominant] + rows[dominant + 1 :],
                    dimension=dimension,
                    windows=retained,
                    multiplicity=multiplicity,
                    deletions=False,
                ).values
                changes["ordinary"][dominant] = reduced["ordinary"] - values["ordinary"]
                changes["contrast"][dominant] = reduced["contrast"] - values["contrast"]
                if n > 2:
                    changes["connected"][dominant] = reduced["connected"] - plugin * (
                        n - 1
                    ) / (n - 2)
            else:
                for delta in changes.values():
                    delta[dominant] = np.nan
    else:
        values["ordinary_spread"] = np.full_like(plugin, np.nan)
    for name, delta in changes.items():
        values[name + "_se"] = deletion_error(delta)
    if windows is None:
        values["deficit_se"] = values["ordinary_se"].copy()
    return PairedPower(values, changes)
