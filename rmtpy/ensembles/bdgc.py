import math
from collections.abc import Iterator
from functools import cached_property
from typing import ClassVar, override

import attrs
import numba
import numpy as np

from .gue import build_gue_matrix
from .many_body_ensemble import ComplexHermitianMatrix
from .wigner_dyson_ensemble import WignerDysonEnsemble

BDGC_INITIALISM: str = "BdGC"

BDGC_DYSON_INDEX: int = 2

BDGC_LATEX_NAME: str = "\\text{{BdG(C)}}"

BDGC_TOKEN_NAME: str = "BdG_C"


def build_bdgc_matrix(
    matrix: ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    halfway_index = matrix.shape[0] // 2
    top_left_block = matrix[:halfway_index, :halfway_index]
    top_right_block = matrix[:halfway_index, halfway_index:]
    bottom_left_block = matrix[halfway_index:, :halfway_index]
    bottom_right_block = matrix[halfway_index:, halfway_index:]

    build_gue_matrix(top_left_block, real_dtype, std_dev, rng)
    _ = np.negative(top_left_block, out=bottom_right_block)
    _ = np.conjugate(bottom_right_block, out=bottom_right_block)

    build_symmetric_matrix(top_right_block, real_dtype, std_dev, rng)
    _ = np.conjugate(top_right_block, out=bottom_left_block)


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def build_symmetric_matrix(
    matrix: ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    size = matrix.shape[0]
    for i in range(size):
        matrix[i, i] = (math.sqrt(2) * std_dev) * (
            rng.standard_normal(None, real_dtype)
            + 1j * rng.standard_normal(None, real_dtype)
        )
        matrix[i + 1 :, i] = std_dev * (
            rng.standard_normal(size - 1 - i, real_dtype)
            + 1j * rng.standard_normal(size - 1 - i, real_dtype)
        )
        matrix[i, i + 1 :] = matrix[i + 1 :, i]


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class BogoliubovDeGennesCEnsemble(WignerDysonEnsemble):
    initialism: ClassVar[str] = BDGC_INITIALISM

    @cached_property
    def std_dev(self) -> float:
        return self.spectral_radius / 2 / math.sqrt(2 * self.dimension)

    @property
    @override
    def dyson_index(self) -> int:
        return BDGC_DYSON_INDEX

    @property
    @override
    def latex_name(self) -> str:
        return rf"{{{BDGC_LATEX_NAME}}}({{{self.num_majoranas}}})"

    @property
    @override
    def token_name(self) -> str:
        return BDGC_TOKEN_NAME

    @override
    def generate_matrix(
        self,
        *,
        use_complex_dtype: bool = False,
    ) -> ComplexHermitianMatrix:
        matrix = self._allocate_empty_complex_hermitian_memory_for_matrix()
        build_bdgc_matrix(matrix, self.real_dtype.type, self.std_dev, self.rng)
        return matrix

    @override
    def matrix_stream(
        self,
        realizs: int,
        *,
        use_complex_dtype: bool = False,
    ) -> Iterator[ComplexHermitianMatrix]:
        matrix = self._allocate_empty_complex_hermitian_memory_for_matrix()
        for _ in range(realizs):
            build_bdgc_matrix(matrix, self.real_dtype.type, self.std_dev, self.rng)
            yield matrix
