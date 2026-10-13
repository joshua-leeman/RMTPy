import math
from collections.abc import Callable, Iterator
from functools import cached_property, partial
from typing import ClassVar, cast, override

import attrs
import numba
import numpy as np

import rmtpy.validators

from ..conversion import RMT_CONVERTER, SourceDict
from ..fermions import (
    MajoranaFermionBasis,
    QMonomialsDataComplex,
    QMonomialsDataReal,
    QMonomialsDecomposed,
    QMonomialsIndices,
)
from ..polynomials import (
    FloatFunction,
    OrthonormalPolynomials,
    q_hermite_polynomial_weight,
    q_hermite_polynomials,
)
from .base_ensemble import RandomMatrixEnsemble
from .many_body_ensemble import (
    ComplexHermitianMatrix,
    ManyBodyEnsemble,
    RealSymmetricMatrix,
)

SYK_INITIALISM: str = "SYK"

NUM_MAJORANAS_LIMIT_BY_Q: dict[int, int] = {2: 32, 4: 32, 6: 26, 8: 24, 10: 22}


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def build_syk_matrix_with_imaginary_prefactor(
    matrix: ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    monomials_idxs: QMonomialsIndices,
    monomials_data: QMonomialsDataComplex,
    rng: np.random.Generator,
) -> None:
    num_monomials = monomials_data.shape[0]
    num_nonzeros = monomials_data.shape[1]
    coefficients = std_dev * rng.standard_normal(num_monomials, real_dtype)

    matrix.fill(0.0)
    for i in range(num_monomials):
        for j in range(num_nonzeros):
            entry_idx = (monomials_idxs[i, 0, j], monomials_idxs[i, 1, j])
            matrix[entry_idx] += 1j * coefficients[i] * monomials_data[i, j]


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def build_syk_matrix_without_imaginary_prefactor(
    matrix: RealSymmetricMatrix | ComplexHermitianMatrix,
    real_dtype: type[np.floating],
    std_dev: float,
    monomials_idxs: QMonomialsIndices,
    monomials_data: QMonomialsDataReal | QMonomialsDataComplex,
    rng: np.random.Generator,
) -> None:
    num_monomials = monomials_data.shape[0]
    num_nonzeros = monomials_data.shape[1]
    coefficients = std_dev * rng.standard_normal(num_monomials, real_dtype)

    matrix.fill(0.0)
    for i in range(num_monomials):
        for j in range(num_nonzeros):
            entry_idx = (monomials_idxs[i, 0, j], monomials_idxs[i, 1, j])
            matrix[entry_idx] += coefficients[i] * monomials_data[i, j]


def _are_q_and_num_majoranas_allowed(
    syk: SachdevYeKitaevEnsemble,
    _: attrs.Attribute[int],
    q: int,
) -> None:
    if q not in NUM_MAJORANAS_LIMIT_BY_Q:
        raise ValueError(
            f"`q` must be one of {tuple(NUM_MAJORANAS_LIMIT_BY_Q)}, got {q}."
        )
    if syk.num_majoranas > NUM_MAJORANAS_LIMIT_BY_Q[q]:
        raise ValueError(
            f"For the SYK q={q} model, `num_majoranas` cannot exceed "
            + f"{NUM_MAJORANAS_LIMIT_BY_Q[q]} due to memory constraints."
        )
    elif q >= syk.num_majoranas:
        raise ValueError(
            f"The SYK q-parameter {q} must be less than the number of majorana "
            + f"fermions, here {syk.num_majoranas}."
        )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SachdevYeKitaevEnsemble(ManyBodyEnsemble):
    initialism: ClassVar[str] = SYK_INITIALISM

    q: int = attrs.field(
        validator=(
            attrs.validators.instance_of(int),
            attrs.validators.gt(0),
            rmtpy.validators.is_even_number,
            _are_q_and_num_majoranas_allowed,
        ),
    )
    is_even_parity: bool = attrs.field(
        default=True,
        converter=attrs.converters.to_bool,
    )

    @classmethod
    @override
    def create(
        cls,
        src: SourceDict | RandomMatrixEnsemble,
    ) -> SachdevYeKitaevEnsemble:
        return RMT_CONVERTER.structure(src, cls)

    @cached_property
    def suppression(self) -> float:
        return sum(
            ((-1) ** (self.q - k) / math.comb(self.num_majoranas, self.q))
            * (math.comb(self.q, k) * math.comb(self.num_majoranas - self.q, self.q - k))
            for k in range(self.q + 1)
        )

    @cached_property
    def std_dev(self) -> float:
        conventional_denominator = cast(int, self.num_majoranas ** (self.q - 1))
        variance_factor = math.factorial(self.q - 1) / conventional_denominator
        return self.interaction_strength * cast(float, np.sqrt(variance_factor))

    @cached_property
    def majorana_fermion_basis(self) -> MajoranaFermionBasis:
        return MajoranaFermionBasis(
            num_majoranas=self.num_majoranas,
            in_real_basis=self.dyson_index == 1,
            is_even_parity=self.is_even_parity,
        )

    @cached_property
    def _decomposed_q_monomials(self) -> QMonomialsDecomposed:
        return self.majorana_fermion_basis.build_decomposed_majorana_monomials(q=self.q)

    @cached_property
    def _build_matrix(self) -> Callable[..., None]:
        if self.q % 4 == 2:
            return build_syk_matrix_with_imaginary_prefactor
        else:
            return build_syk_matrix_without_imaginary_prefactor

    @property
    @override
    def spectral_radius(self) -> float:
        radius_factor = math.comb(self.num_majoranas, self.q) / (1 - self.suppression)
        return 2 * self.std_dev * cast(float, np.sqrt(radius_factor))

    @property
    @override
    def orthonormal_polynomials(self) -> OrthonormalPolynomials:
        return partial(q_hermite_polynomials, eta=self.suppression)

    @property
    @override
    def polynomial_weight(self) -> FloatFunction:
        return partial(
            q_hermite_polynomial_weight,
            support_radius=self.spectral_radius,
            eta=self.suppression,
        )

    @property
    @override
    def latex_name(self) -> str:
        parity = "even" if self.is_even_parity else "odd"
        return (
            rf"{{\text{{{type(self).initialism}}}}}_{{q = {self.q}}}"
            rf"^\text{{{parity}}}"
            rf"(N_\text{{m}} = {{{self.num_majoranas}}})"
        )

    @property
    @override
    def dyson_index(self) -> int:
        if self.q == 2:
            return 0

        return {(0, 0): 1, (0, 4): 4}.get((self.q % 4, self.num_majoranas % 8), 2)

    @property
    @override
    def token_name(self) -> str:
        parity = "even" if self.is_even_parity else "odd"
        return f"{super().token_name}_{self.q}_{parity}"

    @override
    def generate_matrix(
        self,
        *,
        use_complex_dtype: bool = False,
    ) -> RealSymmetricMatrix | ComplexHermitianMatrix:
        matrix = self._allocate_empty_memory_for_matrix(use_complex_dtype)
        self._build_matrix(
            matrix,
            self.real_dtype.type,
            self.std_dev,
            self._decomposed_q_monomials[0],
            self._decomposed_q_monomials[1],
            self.rng,
        )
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
            self._build_matrix(
                matrix,
                self.real_dtype.type,
                self.std_dev,
                self._decomposed_q_monomials[0],
                self._decomposed_q_monomials[1],
                self.rng,
            )
            yield matrix
