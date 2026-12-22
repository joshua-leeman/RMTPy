from typing import ClassVar, override

import attrs
import numba
import numpy as np

from .many_body_ensemble import ComplexHermitianMatrix
from .wigner_dyson_ensemble import WignerDysonEnsemble

BDGD_INITIALISM: str = "BdGD"

BDGD_DYSON_INDEX: int = 2

BDGD_LATEX_NAME: str = "\\mathrm{BdG(D)}"

BDGD_TOKEN_NAME: str = "BdG_D"


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def build_bdgd_matrix(
    matrix: ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    size = matrix.shape[0]
    for i in range(size):
        matrix[i, i] = 0.0
        matrix[i + 1 :, i] = std_dev * 1j * rng.standard_normal(size - i - 1, real_dtype)
        matrix[i, i + 1 :] = np.conj(matrix[i + 1 :, i])


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class BogoliubovDeGennesDEnsemble(WignerDysonEnsemble):
    initialism: ClassVar[str] = BDGD_INITIALISM

    @property
    @override
    def dyson_index(self) -> int:
        return BDGD_DYSON_INDEX

    @property
    @override
    def latex_name(self) -> str:
        return rf"{BDGD_LATEX_NAME}({self.num_majoranas})"

    @property
    @override
    def token_name(self) -> str:
        return BDGD_TOKEN_NAME
