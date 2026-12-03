import numpy as np


def nonnegative_widths(
    widths: np.ndarray[tuple[int], np.dtype[np.floating]], *, scale: float
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    source = np.asarray(widths)
    epsilon = (
        float(np.finfo(source.dtype).eps)
        if np.issubdtype(source.dtype, np.floating)
        else np.finfo(float).eps
    )
    values = np.asarray(widths, dtype=float)
    tolerance = 64 * epsilon * max(1.0, scale)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("Pole widths must be a finite vector.")
    if np.any(values < -tolerance):
        raise ValueError("Pole widths must not be negative.")
    return np.maximum(values, 0.0)
