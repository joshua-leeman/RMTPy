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
