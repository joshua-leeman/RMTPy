from collections.abc import Callable, Iterator
from functools import cached_property, partial
from typing import ClassVar, cast, override

import attrs
import numba
import numpy as np

from ..conversion import RMT_CONVERTER, SourceDict
from ..polynomials import (
    FloatFunction,
    OrthonormalPolynomials,
    legendre_polynomial_weight,
    legendre_polynomials,
)
from ..universal import porter_thomas_distribution
from .base_ensemble import RandomMatrixEnsemble
from .many_body_ensemble import (
    ComplexHermitianMatrix,
    ManyBodyEnsemble,
    OrthogonalMatrix,
    RealEigenvalues,
    RealSymmetricMatrix,
    UnitaryMatrix,
)
from .wigner_dyson_ensemble import (
    WIGNER_DYSON_ENSEMBLE_INITIALISMS_BY_NAME,
    WIGNER_DYSON_ENSEMBLE_NAMES_BY_INITIALISM,
    WignerDysonEnsemble,
)

POISSON_INITIALISM: str = "Poisson"

POISSON_DYSON_INDEX: int = 0

EIGVEC_ENSEMBLE_FLAG: str = "GUE"
EIGVEC_ENSEMBLE_FLAG_METADATA: dict[str, str] = {"dir_name": "eigvec_ens"}


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def symmetrize_upper_complex_triangle_to_lower(
    matrix: np.ndarray[tuple[int, int], np.dtype[np.complexfloating]],
) -> None:
    size = matrix.shape[0]
    for i in range(size):
        matrix[i + 1 :, i] = matrix[i, i + 1 :].conj()


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def symmetrize_upper_real_triangle_to_lower(
    matrix: np.ndarray[tuple[int, int], np.dtype[np.floating]],
) -> None:
    size = matrix.shape[0]
    for i in range(size):
        matrix[i + 1 :, i] = matrix[i, i + 1 :]


def _cast_eigvec_ensemble_flag(flag: str) -> str:
    return WIGNER_DYSON_ENSEMBLE_INITIALISMS_BY_NAME.get(flag, flag)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class PoissonEnsemble(ManyBodyEnsemble):
    initialism: ClassVar[str] = POISSON_INITIALISM

    eigvec_ensemble_flag: str = attrs.field(
        default=EIGVEC_ENSEMBLE_FLAG,
        converter=(str.lower, _cast_eigvec_ensemble_flag),
        validator=attrs.validators.in_(WIGNER_DYSON_ENSEMBLE_NAMES_BY_INITIALISM),
        metadata=EIGVEC_ENSEMBLE_FLAG_METADATA,
    )

    @classmethod
    @override
    def create(
        cls,
        src: SourceDict | RandomMatrixEnsemble,
    ) -> PoissonEnsemble:
        return RMT_CONVERTER.structure(src, cls)

    @cached_property
    def eigvec_ensemble(self) -> WignerDysonEnsemble:
        ensemble_dict = cast(SourceDict, RMT_CONVERTER.unstructure(self))
        flag = self.eigvec_ensemble_flag
        ensemble_dict["type"] = WIGNER_DYSON_ENSEMBLE_NAMES_BY_INITIALISM[flag]
        ensemble_parameters = cast(dict[str, object], ensemble_dict["parameters"])
        ensemble_parameters["seed"] = self.rng
        del ensemble_parameters["eigvec_ensemble_flag"]
        return RMT_CONVERTER.structure(ensemble_dict, WignerDysonEnsemble)

    @cached_property
    def std_dev(self) -> float:
        return 2 * self.spectral_radius

    @property
    @override
    def orthonormal_polynomials(self) -> OrthonormalPolynomials:
        return legendre_polynomials

    @property
    @override
    def polynomial_weight(self) -> FloatFunction:
        return partial(legendre_polynomial_weight, support_radius=self.spectral_radius)

    @property
    @override
    def dyson_index(self) -> int:
        return POISSON_DYSON_INDEX

    def generate_eigenvalues(self) -> RealEigenvalues:
        eigvals = self.rng.random(self.dimension, self.real_dtype.type)
        eigvals -= 0.5
        eigvals *= self.std_dev
        return np.sort(eigvals)

    @override
    def generate_matrix(
        self,
        *,
        use_complex_dtype: bool = False,
    ) -> RealSymmetricMatrix | ComplexHermitianMatrix:
        symmetrizer = self._pick_symmetrizer(use_complex_dtype=use_complex_dtype)

        lapack_heev = self._pick_lapack_heev(use_complex_dtype=use_complex_dtype)

        _, eigvecs, _ = cast(
            tuple[object, OrthogonalMatrix | UnitaryMatrix, object],
            lapack_heev(
                self.eigvec_ensemble.generate_matrix(
                    use_complex_dtype=use_complex_dtype,
                ),
                compute_v=1,
                overwrite_a=True,
            ),
        )
        eigvals = self.generate_eigenvalues()

        matrix = self.eigvec_ensemble._allocate_empty_memory_for_matrix(use_complex_dtype)
        matrix.fill(0.0)

        blas_her = self._pick_blas_her(use_complex_dtype=use_complex_dtype)
        for mu in range(self.dimension):
            blas_her(cast(float, eigvals[mu]), x=eigvecs[:, mu], a=matrix, overwrite_a=1)

        symmetrizer(matrix)

        return matrix

    @override
    def matrix_stream(
        self,
        realizs: int,
        *,
        use_complex_dtype: bool = False,
    ) -> Iterator[RealSymmetricMatrix | ComplexHermitianMatrix]:
        symmetrizer = self._pick_symmetrizer(use_complex_dtype=use_complex_dtype)

        matrix = self.eigvec_ensemble._allocate_empty_memory_for_matrix(use_complex_dtype)
        matrix.fill(0.0)

        blas_her = self._pick_blas_her(use_complex_dtype=use_complex_dtype)
        for eigvals, eigvecs in self.eigsys_stream(
            realizs,
            use_complex_dtype=use_complex_dtype,
        ):
            matrix.fill(0.0)
            for mu in range(self.dimension):
                blas_her(
                    cast(float, eigvals[mu]), x=eigvecs[:, mu], a=matrix, overwrite_a=1
                )

            symmetrizer(matrix)

            yield matrix

    @override
    def eigsys_stream(
        self,
        realizs: int,
        *,
        use_complex_dtype: bool = False,
    ) -> Iterator[tuple[RealEigenvalues, OrthogonalMatrix | UnitaryMatrix]]:
        for _, eigvecs in self.eigvec_ensemble.eigsys_stream(
            realizs, use_complex_dtype=use_complex_dtype
        ):
            yield self.generate_eigenvalues(), eigvecs

    @override
    def eigvals_stream(
        self,
        realizs: int,
        *,
        use_complex_dtype: bool = False,
    ) -> Iterator[RealEigenvalues]:
        for _ in range(realizs):
            yield self.generate_eigenvalues()

    @override
    def porter_thomas_distribution(
        self,
        widths: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        num_open_channels: int = 1,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        return porter_thomas_distribution(
            widths,
            dyson_index=self.eigvec_ensemble.dyson_index,
            num_open_channels=num_open_channels,
        )

    @override
    def _pick_blas_gemm(self, *, use_complex_dtype: bool = False):
        return self.eigvec_ensemble._pick_blas_gemm(use_complex_dtype=use_complex_dtype)

    @override
    def _pick_blas_her(self, *, use_complex_dtype: bool = False):
        return self.eigvec_ensemble._pick_blas_her(use_complex_dtype=use_complex_dtype)

    @override
    def _pick_lapack_geev(self, *, use_complex_dtype: bool = False):
        return self.eigvec_ensemble._pick_lapack_geev(use_complex_dtype=use_complex_dtype)

    @override
    def _pick_lapack_heev(self, *, use_complex_dtype: bool = False):
        return self.eigvec_ensemble._pick_lapack_heev(use_complex_dtype=use_complex_dtype)

    def _pick_symmetrizer(
        self,
        *,
        use_complex_dtype: bool = False,
    ) -> Callable[..., None]:
        if use_complex_dtype or self.eigvec_ensemble.dyson_index != 1:
            return symmetrize_upper_complex_triangle_to_lower
        else:
            return symmetrize_upper_real_triangle_to_lower
