from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import cheev, dsyev, ssyev, zheev


class SolveError(RuntimeError):
    def __init__(self, index: int, reason: str, status: int | None):
        self.index = index
        self.reason = reason
        self.status = status
        super().__init__(index, reason, status)


@dataclass(frozen=True)
class Eigensystem:
    energies: np.ndarray
    vectors: np.ndarray | None
    status: int
    reason: str


def eigensystem(matrix: np.ndarray, *, vectors: bool) -> Eigensystem:
    dimension = len(matrix)
    solve = {"f": ssyev, "d": dsyev, "F": cheev, "D": zheev}.get(matrix.dtype.char)
    if (
        matrix.shape != (dimension, dimension)
        or dimension == 0
        or solve is None
        or not matrix.dtype.isnative
        or not matrix.flags.owndata
        or not matrix.flags.writeable
    ):
        raise ValueError("Require an owned writable native precision square matrix")
    if type(vectors) is not bool:
        raise TypeError("Request vectors with a boolean")
    if not all(np.isfinite(column).all() for column in matrix.T):
        raise ValueError("Nonfinite matrix")

    energies, columns, status = solve(
        matrix, lower=1, compute_v=int(vectors), overwrite_a=True
    )
    if type(status) is not int:
        raise ValueError("Missing LAPACK status")
    if status != 0:
        reason = "solver_status"
    elif energies.shape != (dimension,) or (vectors and columns.shape != matrix.shape):
        reason = "shape"
    elif energies.dtype != matrix.real.dtype or (
        vectors and columns.dtype != matrix.dtype
    ):
        reason = "precision"
    elif not np.isfinite(energies).all() or (
        vectors and not all(np.isfinite(column).all() for column in columns.T)
    ):
        reason = "nonfinite"
    elif np.any(energies[:-1] > energies[1:]):
        reason = "unsorted"
    else:
        return Eigensystem(energies, columns if vectors else None, status, "ok")
    return Eigensystem(
        np.full(dimension, np.nan, dtype=matrix.real.dtype), None, status, reason
    )
