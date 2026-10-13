from collections.abc import Iterator
from functools import cached_property
from typing import ClassVar, cast, override

import attrs
import numba
import numpy as np

from .gue import build_gue_matrix
from .many_body_ensemble import ComplexHermitianMatrix
from .wigner_dyson_ensemble import WignerDysonEnsemble

GSE_INITIALISM: str = "GSE"

GSE_DYSON_INDEX: int = 4


def build_gse_matrix(
    matrix: ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    halfway = matrix.shape[0] // 2
    top_left_block = matrix[:halfway, :halfway]
    top_right_block = matrix[:halfway, halfway:]
    bottom_left_block = matrix[halfway:, :halfway]
    bottom_right_block = matrix[halfway:, halfway:]

    build_gue_matrix(top_left_block, real_dtype, std_dev, rng)
    _ = np.conjugate(top_left_block, out=bottom_right_block)

    build_skew_symmetric_matrix(top_right_block, real_dtype, std_dev, rng)
    _ = np.negative(top_right_block, out=bottom_left_block)
    _ = np.conjugate(bottom_left_block, out=bottom_left_block)


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def build_skew_symmetric_matrix(
    matrix: ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    size = matrix.shape[0]
    for i in range(size):
        matrix[i, i] = 0.0
        matrix[i + 1 :, i] = std_dev * (
            rng.standard_normal(size - 1 - i, real_dtype)
            + 1j * rng.standard_normal(size - 1 - i, real_dtype)
        )
        matrix[i, i + 1 :] = -matrix[i + 1 :, i]


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class GaussianSymplecticEnsemble(WignerDysonEnsemble):
    initialism: ClassVar[str] = GSE_INITIALISM

    @cached_property
    def std_dev(self) -> float:
        return self.spectral_radius / 2 / cast(float, np.sqrt(2 * self.dimension))

    @property
    @override
    def dyson_index(self) -> int:
        return GSE_DYSON_INDEX

    @override
    def generate_matrix(
        self,
        *,
        use_complex_dtype: bool = False,
    ) -> ComplexHermitianMatrix:
        matrix = self._allocate_empty_complex_hermitian_memory_for_matrix()
        build_gse_matrix(matrix, self.real_dtype.type, self.std_dev, self.rng)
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
            build_gse_matrix(matrix, self.real_dtype.type, self.std_dev, self.rng)
            yield matrix
