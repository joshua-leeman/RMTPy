from collections.abc import Callable, Iterator, Sequence
from typing import cast, override

import attrs
import numpy as np
import scipy.linalg

from .. import contacts
from ..draws import Draw
from ..ensembles.poisson_ensemble import PoissonEnsemble
from .base_compound import ComplexHamiltonian, CompoundEnsemble, order_compound_fields


@attrs.frozen(
    kw_only=True,
    eq=False,
    weakref_slot=False,
    field_transformer=order_compound_fields,
)
class PoissonCompoundEnsemble(CompoundEnsemble):
    ensemble: PoissonEnsemble = attrs.field(
        converter=PoissonEnsemble.create,
        validator=attrs.validators.instance_of(PoissonEnsemble),
    )

    @override
    def effective_hamiltonian_stream(
        self, indices: Sequence[int], *, observe: Callable[[Draw], None] | None = None
    ) -> Iterator[ComplexHamiltonian]:
        prepared = self.contacts
        blas_gemm = self._pick_blas_gemm(use_complex_dtype=True)

        for eigenvalues, eigenvectors in self.ensemble.eigsys_stream(
            indices, observe=observe, use_complex_dtype=True
        ):
            rotated_coupling_matrix = contacts.project(eigenvectors, prepared)

            effective_hamiltonian = cast(
                np.ndarray[tuple[int, int], np.dtype[np.complexfloating]],
                blas_gemm(
                    alpha=-0.5j,
                    a=rotated_coupling_matrix,
                    trans_a=0,
                    b=rotated_coupling_matrix,
                    trans_b=2,
                    beta=0.0,
                    c=eigenvectors,
                    overwrite_c=True,
                ),
            )

            effective_hamiltonian[np.diag_indices(self.ensemble.dimension)] += eigenvalues

            yield effective_hamiltonian

    def _pick_blas_gemm(self, *, use_complex_dtype: bool = False):
        matrix_dtype = self._pick_linalg_dtype(use_complex_dtype=use_complex_dtype)
        return scipy.linalg.get_blas_funcs("gemm", dtype=matrix_dtype)

    def _pick_lapack_heev(self, *, use_complex_dtype: bool = False):
        matrix_dtype = self._pick_linalg_dtype(use_complex_dtype=use_complex_dtype)
        routine = "heev" if np.issubdtype(matrix_dtype, np.complexfloating) else "syev"
        return scipy.linalg.get_lapack_funcs(routine, dtype=matrix_dtype)
