from __future__ import annotations

from functools import cached_property
from typing import override

import attrs
import numpy as np
from scipy.sparse import csc_array

from ..ensembles.many_body_ensemble import ComplexHermitianMatrix
from ..fermions import WidthMatrixDecomposed, build_decomposed_width_matrix
from .base_compound import CompoundEnsemble


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class FermionicCompoundEnsemble(CompoundEnsemble):
    @cached_property
    def conjugated_coupling_matrix(self) -> csc_array:
        raise NotImplementedError()

    @cached_property
    def decomposed_width_matrix(self) -> WidthMatrixDecomposed:
        return build_decomposed_width_matrix(
            conjugated_coupling_matrix=self.conjugated_coupling_matrix
        )

    @override
    def _add_width_matrix(self, hamiltonian: ComplexHermitianMatrix) -> None:
        width_matrix_idxs, width_matrix_data = self.decomposed_width_matrix
        row_idxs = np.asarray(width_matrix_idxs[0], dtype=np.int32)
        col_idxs = np.asarray(width_matrix_idxs[1], dtype=np.int32)
        hamiltonian[row_idxs, col_idxs] -= 0.5j * width_matrix_data
