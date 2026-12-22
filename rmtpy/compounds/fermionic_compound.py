from __future__ import annotations

from functools import cached_property
from hashlib import sha256
from typing import override

import attrs
import numpy as np
from scipy.sparse import csc_array

from ..ensembles.many_body_ensemble import (
    ComplexHermitianMatrix,
    OrthogonalMatrix,
    UnitaryMatrix,
)
from ..fermions import WidthMatrixDecomposed, build_decomposed_width_matrix
from .base_compound import CompoundEnsemble, CouplingMatrix


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class FermionicCompoundEnsemble(CompoundEnsemble):
    @cached_property
    def conjugated_coupling_matrix(self) -> csc_array:
        raise NotImplementedError()

    @property
    @override
    def physical_contacts(self) -> dict:
        columns = self.conjugated_coupling_matrix.conj().T.tocsc(copy=True)
        columns.sort_indices()
        return {
            "representation": "ordered-sparse-columns",
            "unit": "sqrt(E)",
            "shape": list(columns.shape),
            "column_starts": sha256(columns.indptr.astype("<i8")).hexdigest(),
            "basis_rows": sha256(columns.indices.astype("<i8")).hexdigest(),
            "amplitudes": sha256(columns.data).hexdigest(),
            "dtype": columns.data.dtype.str,
            "model": self.channel_model,
        }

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

    @override
    def _rotate_coupling_matrix_by_eigvecs(
        self,
        eigvecs: OrthogonalMatrix | UnitaryMatrix,
    ) -> tuple[CouplingMatrix, CouplingMatrix]:
        rotated_conjugated_coupling_matrix = self.conjugated_coupling_matrix @ eigvecs

        output = (
            eigvecs[:, : self.num_open_channels]
            if np.can_cast(
                rotated_conjugated_coupling_matrix.dtype,
                eigvecs.dtype,
                casting="same_kind",
            )
            else None
        )
        rotated_coupling_matrix = np.conjugate(
            rotated_conjugated_coupling_matrix.T,
            out=output,
        )
        return rotated_coupling_matrix, np.transpose(rotated_conjugated_coupling_matrix)
