import math
from typing import ClassVar, override

import attrs
import numba
import numpy as np

from .many_body_ensemble import ComplexHermitianMatrix, RealSymmetricMatrix
from .wigner_dyson_ensemble import WignerDysonEnsemble

GOE_INITIALISM: str = "GOE"

GOE_DYSON_INDEX: int = 1


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def build_goe_matrix(
    matrix: RealSymmetricMatrix | ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    size = matrix.shape[0]
    for i in range(size):
        matrix[i, i] = math.sqrt(2) * std_dev * rng.standard_normal(None, real_dtype)
        matrix[i + 1 :, i] = std_dev * rng.standard_normal(size - i - 1, real_dtype)
        matrix[i, i + 1 :] = matrix[i + 1 :, i]


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class GaussianOrthogonalEnsemble(WignerDysonEnsemble):
    initialism: ClassVar[str] = GOE_INITIALISM

    @property
    @override
    def dyson_index(self) -> int:
        return GOE_DYSON_INDEX
