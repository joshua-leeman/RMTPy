import numpy as np


def populations(
    power,
    *,
    dimension: int,
    initial_index: int,
    frame: str,
    partner: int | None,
    deficit=None,
    scalar=False,
):
    if type(dimension) is not int or dimension < 2:
        raise ValueError("Require at least two basis states")
    if type(initial_index) is not int or not 0 <= initial_index < dimension:
        raise ValueError("Invalid initial basis index")
    if frame not in ("GOE", "GUE", "GSE"):
        raise ValueError("No invariant frame prediction for this law")
    if frame == "GSE":
        if (
            dimension % 2
            or type(partner) is not int
            or not 0 <= partner < dimension
            or partner == initial_index
        ):
            raise ValueError("Identify the distinct time-reversed basis partner")
    elif partner is not None:
        raise ValueError("No protected partner for this frame")

    F = np.asarray(power)
    if F.ndim != 1 or F.dtype.kind not in "iuf":
        raise ValueError("Use ordinary raw power on a physical time grid")
    F = F.astype(np.float64)
    delta = 1 - F if deficit is None else np.asarray(deficit, dtype=float)
    if delta.shape != F.shape:
        raise ValueError("Require matching power and deficit grids")
    valid = (F >= 0) & (F <= 1) & (delta >= 0) & (delta <= 1)
    valid &= abs(F + delta - 1) <= 16 * np.finfo(float).eps
    q = np.zeros((dimension, len(F)))
    allowed = dimension - 1 - int(partner is not None)
    if allowed:
        shape = dimension / 2 if frame == "GOE" else dimension
        q[:] = (shape / (1 + shape)) * delta / (dimension - 1 if scalar else allowed)
        q[initial_index] = (1 + shape * F) / (1 + shape)
        if partner is not None and not scalar:
            q[partner] = 0
    else:
        q[initial_index] = 1
        valid &= (F == 1) & (delta == 0)
    q[:, ~valid] = np.nan
    return q
