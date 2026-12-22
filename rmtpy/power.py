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


def _require_complete(dimension: int, multiplicity: int, window: None) -> None:
    if window is not None:
        raise ValueError("Only complete spectra are supported.")
    if multiplicity not in (1, 2) or dimension < 1 or dimension % multiplicity:
        raise ValueError("Expected a complete set of singlets or doublets.")


def trace_amplitude(
    x: NDArray[np.float64],
    *,
    times: NDArray[np.float64],
    window: None,
    multiplicity: int,
    widths: None,
) -> NDArray[np.complex128]:
    energies = np.asarray(x, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if widths is not None or energies.ndim != 1 or times.ndim != 1:
        raise ValueError("Expected raw energies and times as vectors, without widths.")
    _require_complete(energies.size, multiplicity, window)

    with np.errstate(over="ignore", invalid="ignore"):
        phases = np.outer(times, energies)
    if not np.isfinite(phases).all():
        raise ValueError("Energy × time must be finite.")
    return np.exp(-1j * phases).sum(axis=1)


def estimate_power(
    amplitudes: NDArray[np.complex128],
    *,
    dimension: int,
    window: None,
    multiplicity: int,
    uncertainty: str,
) -> Power:
    _require_complete(dimension, multiplicity, window)
    if uncertainty != "delete_draw":
        raise ValueError("Power requires whole-draw deletion.")
    traces = np.asarray(amplitudes, dtype=np.complex128)
    if traces.ndim != 2 or not np.isfinite(traces).all():
        raise ValueError("Expected finite trace amplitudes indexed by draw and time.")

    n, num_times = traces.shape
    unavailable = np.full(num_times, np.nan)
    if not n:
        return Power(*(unavailable.copy() for _ in range(5)))

    normalization = dimension**2
    powers = np.abs(traces) ** 2 / normalization
    ordinary = powers.mean(axis=0)

    shifted = traces - traces[0]
    centered = shifted - shifted.mean(axis=0)
    fluctuations = np.abs(centered) ** 2 / normalization
    plugin = fluctuations.mean(axis=0)
    if n == 1:
        return Power(
            ordinary, unavailable, unavailable.copy(), unavailable.copy(), plugin
        )

    connected = fluctuations.sum(axis=0) / (n - 1)
    ordinary_se = powers.std(axis=0, ddof=1) / np.sqrt(n)
    connected_se = unavailable
    if n >= 3:
        deletion_deviations = n * (plugin - fluctuations) / ((n - 1) * (n - 2))
        connected_se = np.sqrt((n - 1) / n * np.sum(deletion_deviations**2, axis=0))

    return Power(ordinary, connected, ordinary_se, connected_se, plugin)
