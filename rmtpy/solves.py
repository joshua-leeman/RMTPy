from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import zheev


@dataclass(frozen=True)
class Eigensystem:
    energies: np.ndarray
    vectors: np.ndarray | None
    status: int
    reason: str


def eigensystem(matrix: np.ndarray, *, vectors: bool) -> Eigensystem:
    dimension = len(matrix)
    if (
        matrix.shape != (dimension, dimension)
        or dimension == 0
        or matrix.dtype != np.complex128
        or not matrix.flags.owndata
        or not matrix.flags.writeable
    ):
        raise ValueError("Require an owned writable complex128 square matrix")
    if type(vectors) is not bool:
        raise TypeError("Request vectors with a boolean")
    if not all(np.isfinite(column).all() for column in matrix.T):
        raise ValueError("Nonfinite matrix")

    energies, columns, status = zheev(
        matrix, lower=1, compute_v=int(vectors), overwrite_a=True
    )
    if type(status) is not int:
        raise ValueError("Missing LAPACK status")
    if status != 0:
        reason = "solver_status"
    elif not np.isfinite(energies).all() or (vectors and not np.isfinite(columns).all()):
        reason = "nonfinite"
    elif np.any(energies[:-1] > energies[1:]):
        reason = "unsorted"
    else:
        return Eigensystem(energies, columns if vectors else None, status, "ok")
    return Eigensystem(np.full(dimension, np.nan), None, status, reason)
