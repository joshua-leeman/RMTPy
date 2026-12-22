from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from functools import cached_property
from typing import cast, override

import attrs
import numpy as np
import scipy.linalg

from .. import draws, solves
from ..conversion import RMT_CONVERTER, SourceDict
from ..density import MAX_POLYNOMIAL_DEGREE, DensityModel
from ..grids import Support
from ..plans import generation_for
from ..polynomials import FloatFunction, OrthonormalPolynomials
from ..universal import (
    connected_bulk_sff,
    eigval_degeneracy,
    porter_thomas_distribution,
    universality_class,
    wigner_surmise,
)
from ..validators import is_even_number
from .base_ensemble import RandomMatrixEnsemble

type Observer = Callable[[draws.Draw], None]
type RealSymmetricMatrix = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexHermitianMatrix = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
type RealEigenvalues = np.ndarray[tuple[int], np.dtype[np.floating]]
type OrthogonalMatrix = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type UnitaryMatrix = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]

NUMBER_OF_MAJORANAS_MIN: int = 4
NUMBER_OF_MAJORANAS_MAX: int = 32
NUMBER_OF_MAJORANAS_METADATA: dict[str, str] = {"dir_name": "Nm"}

DEFAULT_INTERACTION_STRENGTH: float = 1.0
INTERACTION_STRENGTH_METADATA: dict[str, str] = {"dir_name": "J"}

MAX_POLYNOMIAL_DEGREE_METADATA: dict[str, str] = {"dir_name": "max_polydeg"}


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ManyBodyEnsemble(RandomMatrixEnsemble, ABC):
    num_majoranas: int = attrs.field(
        validator=(
            attrs.validators.instance_of(int),
            attrs.validators.ge(NUMBER_OF_MAJORANAS_MIN),
            attrs.validators.le(NUMBER_OF_MAJORANAS_MAX),
            is_even_number,
        ),
        metadata=NUMBER_OF_MAJORANAS_METADATA,
    )
    interaction_strength: float = attrs.field(
        default=DEFAULT_INTERACTION_STRENGTH,
        converter=float,
        validator=attrs.validators.gt(0.0),
        metadata=INTERACTION_STRENGTH_METADATA,
    )
    max_spectral_polynomial_degree: int = attrs.field(
        default=MAX_POLYNOMIAL_DEGREE,
        converter=int,
        validator=attrs.validators.ge(0),
        metadata=MAX_POLYNOMIAL_DEGREE_METADATA,
    )

    @classmethod
    @override
    def create(cls, src: SourceDict | RandomMatrixEnsemble) -> ManyBodyEnsemble:
        return RMT_CONVERTER.structure(src, cls)

    @cached_property
    def spectral_density(self) -> DensityModel:
        return DensityModel(
            dimension=self.dimension,
            support=self.spectral_support,
            max_polynomial_degree=self.max_spectral_polynomial_degree,
            orthonormal_polynomials=self.orthonormal_polynomials,
            polynomial_weight=self.polynomial_weight,
        )

    @property
    def dimension(self) -> int:
        return cast(int, 2 ** (self.num_majoranas // 2 - 1))

    @property
    def spectral_radius(self) -> float:
        return self.num_majoranas * self.interaction_strength

    @property
    def spectral_support(self) -> Support:
        return -self.spectral_radius, self.spectral_radius

    @property
    def orthonormal_polynomials(self) -> OrthonormalPolynomials:
        raise NotImplementedError()

    @property
    def polynomial_weight(self) -> FloatFunction:
        raise NotImplementedError()

    @property
    def eigval_degeneracy(self) -> int:
        return eigval_degeneracy(dyson_index=self.dyson_index)

    @property
    @abstractmethod
    def dyson_index(self) -> int:
        raise NotImplementedError()

    @property
    def universality_class(self) -> str | None:
        return universality_class(dyson_index=self.dyson_index)

    @property
    @override
    def latex_name(self) -> str:
        return rf"{super().latex_name}({self.num_majoranas})"

    @cached_property
    def sequence(self) -> draws.Sequence:
        if self.seed is None:
            raise ValueError("An explicit master seed is required before sampling")
        return draws.Sequence(
            self.seed, stream=self.stream, generation=generation_for(self)
        )

    def _draw_stream(
        self,
        indices: Iterable[int],
        *,
        vectors: bool,
        use_complex_dtype: bool,
        observe: Observer | None,
    ) -> Iterator[draws.Draw]:
        request = tuple(draws.draw_index(index) for index in indices)
        if len(set(request)) != len(request):
            raise ValueError("Duplicate draw index")
        sequence = self.sequence
        frame = vectors and sequence.generation.law == "Poisson"
        native = promoted = None
        for index in request:
            try:
                item = draws.draw(sequence, index=index, frame=frame, out=native)
            except (ValueError, FloatingPointError) as error:
                raise draws.DrawError(index, str(error)) from error
            native = item.matrix
            if observe is not None:
                observe(item)
            if use_complex_dtype and native is not None and np.isrealobj(native):
                if promoted is None:
                    promoted = self._allocate_empty_complex_hermitian_memory_for_matrix()
                promoted[:] = native
                item = replace(item, matrix=promoted)
            yield item

    def matrix_stream(
        self,
        indices: Iterable[int],
        *,
        use_complex_dtype: bool = False,
        observe: Observer | None = None,
    ) -> Iterator[RealSymmetricMatrix | ComplexHermitianMatrix]:
        for item in self._draw_stream(
            indices, vectors=False, use_complex_dtype=use_complex_dtype, observe=observe
        ):
            yield item.matrix

    def generate_matrix(
        self,
        *,
        index: int,
        use_complex_dtype: bool = False,
        observe: Observer | None = None,
    ) -> RealSymmetricMatrix | ComplexHermitianMatrix:
        return next(
            self.matrix_stream(
                (index,), use_complex_dtype=use_complex_dtype, observe=observe
            )
        )

    def _solve(self, item: draws.Draw, *, vectors: bool) -> solves.Eigensystem:
        try:
            result = solves.eigensystem(item.matrix, vectors=vectors)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise solves.SolveError(item.index, str(error), None) from error
        if result.status != 0 or result.reason != "ok":
            raise solves.SolveError(item.index, result.reason, result.status)
        return result

    def eigsys_stream(
        self,
        indices: Iterable[int],
        *,
        use_complex_dtype: bool = False,
        observe: Observer | None = None,
    ) -> Iterator[tuple[RealEigenvalues, OrthogonalMatrix | UnitaryMatrix]]:
        for item in self._draw_stream(
            indices, vectors=True, use_complex_dtype=use_complex_dtype, observe=observe
        ):
            result = self._solve(item, vectors=True)
            energies = item.levels if item.levels is not None else result.energies
            yield energies, result.vectors

    def eigvals_stream(
        self,
        indices: Iterable[int],
        *,
        use_complex_dtype: bool = False,
        observe: Observer | None = None,
    ) -> Iterator[RealEigenvalues]:
        for item in self._draw_stream(
            indices, vectors=False, use_complex_dtype=use_complex_dtype, observe=observe
        ):
            if item.levels is not None:
                yield item.levels
            else:
                yield self._solve(item, vectors=False).energies

    def porter_thomas_distribution(
        self,
        widths: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        num_open_channels: int = 1,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        return porter_thomas_distribution(
            widths,
            dyson_index=self.dyson_index,
            num_open_channels=num_open_channels,
        )

    def wigner_surmise(
        self,
        spacings: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        return wigner_surmise(spacings, dyson_index=self.dyson_index)

    def universal_connected_bulk_sff(
        self,
        /,
        times: np.ndarray[tuple[int], np.dtype[np.floating]],
        *,
        gaussian_window_width: float | None = None,
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.floating]]:
        return connected_bulk_sff(
            times,
            dyson_index=self.dyson_index,
            dimension=self.dimension,
            gaussian_window_width=gaussian_window_width,
        )

    def _allocate_empty_complex_hermitian_memory_for_matrix(
        self,
    ) -> ComplexHermitianMatrix:
        return np.empty((self.dimension, self.dimension), self.complex_dtype, order="F")

    def _allocate_empty_real_symmetric_memory_for_matrix(self) -> RealSymmetricMatrix:
        return np.empty((self.dimension, self.dimension), self.real_dtype, order="F")

    def _allocate_empty_memory_for_matrix(
        self,
        use_complex_dtype: bool,
    ) -> RealSymmetricMatrix | ComplexHermitianMatrix:
        if use_complex_dtype or self.dyson_index != 1:
            return self._allocate_empty_complex_hermitian_memory_for_matrix()
        else:
            return self._allocate_empty_real_symmetric_memory_for_matrix()

    def _pick_linalg_dtype(self, use_complex_dtype: bool = False) -> np.dtype:
        if use_complex_dtype or self.dyson_index != 1:
            return self.complex_dtype
        else:
            return self.real_dtype

    def _pick_blas_gemm(self, *, use_complex_dtype: bool = False):
        matrix_dtype = self._pick_linalg_dtype(use_complex_dtype=use_complex_dtype)
        return scipy.linalg.get_blas_funcs("gemm", dtype=matrix_dtype)

    def _pick_blas_her(self, *, use_complex_dtype: bool = False):
        matrix_dtype = self._pick_linalg_dtype(use_complex_dtype=use_complex_dtype)
        routine = "her" if np.issubdtype(matrix_dtype, np.complexfloating) else "syr"
        return scipy.linalg.get_blas_funcs(routine, dtype=matrix_dtype)

    def _pick_lapack_geev(self, *, use_complex_dtype: bool = False):
        matrix_dtype = self._pick_linalg_dtype(use_complex_dtype=use_complex_dtype)
        return scipy.linalg.get_lapack_funcs("geev", dtype=matrix_dtype)
