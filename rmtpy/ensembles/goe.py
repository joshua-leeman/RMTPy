import math
from collections.abc import Iterator
from functools import cached_property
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

    @cached_property
    def std_dev(self) -> float:
        return self.spectral_radius / 2 / math.sqrt(self.dimension)

    @property
    @override
    def dyson_index(self) -> int:
        return GOE_DYSON_INDEX

    @override
    def generate_matrix(
        self,
        *,
        use_complex_dtype: bool = False,
    ) -> RealSymmetricMatrix | ComplexHermitianMatrix:
        matrix = self._allocate_empty_memory_for_matrix(use_complex_dtype)
        build_goe_matrix(matrix, self.real_dtype.type, self.std_dev, self.rng)
        return matrix

    @override
    def matrix_stream(
        self,
        realizs: int,
        *,
        use_complex_dtype: bool = False,
    ) -> Iterator[RealSymmetricMatrix | ComplexHermitianMatrix]:
        matrix = self._allocate_empty_memory_for_matrix(use_complex_dtype)
        for _ in range(realizs):
            build_goe_matrix(matrix, self.real_dtype.type, self.std_dev, self.rng)
            yield matrix
