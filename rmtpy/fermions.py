import math
from collections.abc import Iterable
from functools import cached_property
from itertools import chain, combinations, islice
from typing import cast

import attrs
import numpy as np
from scipy import sparse

from .validators import is_even_number

type ParityBlockSlice = tuple[slice, slice]
type MajoranaFermions = tuple[sparse.csr_array, ...]
type ComplexFermions = tuple[tuple[sparse.csr_array, ...], tuple[sparse.csr_array, ...]]

type QMonomialsIndices = np.ndarray[tuple[int, int, int], np.dtype[np.int32]]
type QMonomialsDataReal = np.ndarray[tuple[int, int], np.dtype[np.int8]]
type QMonomialsDataComplex = np.ndarray[tuple[int, int], np.dtype[np.complex64]]
type QMonomialsDecomposed = tuple[
    QMonomialsIndices, QMonomialsDataReal | QMonomialsDataComplex
]

type WidthMatrixDecomposed = tuple[
    np.ndarray[tuple[int, int], np.dtype[np.int32]],
    np.ndarray[tuple[int], np.dtype[np.complex64]],
]


def build_majorana_fermions(*, num_majoranas: int) -> MajoranaFermions:
    pauli_matrices = (
        sparse.csr_array([[0, 1], [1, 0]], dtype=np.complex64),
        sparse.csr_array([[0, -1j], [1j, 0]], dtype=np.complex64),
        sparse.csr_array([[1, 0], [0, -1]], dtype=np.complex64),
    )

    majorana_fermions = list(pauli_matrices[:2])
    chirality_matrix = pauli_matrices[-1]

    if num_majoranas == 2:
        return tuple(majorana_fermions)

    for i in range(num_majoranas // 2 - 1):
        identity_matrix = sparse.eye_array(cast(int, pow(2, i + 1)), format="csr")
        next_majorana_fermions: list[sparse.csr_array] = [
            sparse.kron(pauli_matrices[0], majorana_fermion, format="csr")
            for majorana_fermion in majorana_fermions
        ]
        next_majorana_fermions.append(
            sparse.kron(pauli_matrices[0], chirality_matrix, format="csr")
        )
        next_majorana_fermions.append(
            sparse.kron(pauli_matrices[1], identity_matrix, format="csr")
        )

        if i < num_majoranas // 2 - 2:
            majorana_fermions = next_majorana_fermions
            chirality_matrix = sparse.kron(
                pauli_matrices[2], identity_matrix, format="csr"
            )
        else:
            return tuple(next_majorana_fermions)

    raise RuntimeError("Failed to construct Majorana fermions: Invalid `num_majoranas`.")


def build_charge_conjugation_unitary_from_majoranas(
    majorana_fermions: MajoranaFermions,
    /,
) -> sparse.csr_array:
    dimension = cast(int, pow(2, len(majorana_fermions) // 2))
    running_product = sparse.eye_array(dimension, format="csr")

    for majorana_fermion in majorana_fermions[::2]:
        running_product = majorana_fermion.dot(running_product)

    return running_product


def rotate_majorana_fermions_to_real_basis(
    *,
    majorana_fermions: MajoranaFermions,
    charge_conjugation_unitary: sparse.csr_array,
) -> MajoranaFermions:
    rotated_majorana_fermions: list[sparse.csr_array] = []
    for majorana_fermion in majorana_fermions:
        maj_P = majorana_fermion.dot(charge_conjugation_unitary)
        P_maj = charge_conjugation_unitary.dot(majorana_fermion)
        P_maj_P = charge_conjugation_unitary.dot(maj_P)
        rotated_majorana_fermions.append(
            (majorana_fermion + P_maj_P + 1j * (maj_P - P_maj)) / 2
        )

    return tuple(rotated_majorana_fermions)


def build_complex_fermions_from_majoranas(
    majorana_fermions: MajoranaFermions,
    /,
) -> ComplexFermions:
    num_complex_fermions = len(majorana_fermions) // 2
    annihilation_operators: list[sparse.csr_array] = [
        (majorana_fermions[2 * k] - 1j * majorana_fermions[2 * k + 1]) / 2
        for k in range(num_complex_fermions)
    ]
    creation_operators: list[sparse.csr_array] = [
        (majorana_fermions[2 * k] + 1j * majorana_fermions[2 * k + 1]) / 2
        for k in range(num_complex_fermions)
    ]
    return tuple(annihilation_operators), tuple(creation_operators)


def build_vacuum_from_complex_fermions(
    complex_fermions: ComplexFermions,
    /,
) -> sparse.csr_array:
    num_complex_fermions = len(complex_fermions[0])
    dimension = cast(int, pow(2, num_complex_fermions))

    vacuum_projector = sparse.eye_array(dimension, format="csr")
    for k in range(num_complex_fermions):
        vacuum_projector = complex_fermions[1][k].dot(vacuum_projector)
        vacuum_projector = complex_fermions[0][k].dot(vacuum_projector)

    arbitrary_state = sparse.csr_array(np.ones((dimension, 1)))
    vacuum_state = vacuum_projector.dot(arbitrary_state)

    vacuum_squared_norm = cast(float, vacuum_state.multiply(vacuum_state.conj()).sum())
    if vacuum_squared_norm != 1.0:
        vacuum_state = cast(sparse.csr_array, vacuum_state / np.sqrt(vacuum_squared_norm))

    return vacuum_state


def build_vacuum_from_number_of_majoranas(num_majoranas: int, /) -> sparse.csr_array:
    majorana_fermions = build_majorana_fermions(num_majoranas=num_majoranas)
    complex_fermions = build_complex_fermions_from_majoranas(majorana_fermions)
    return build_vacuum_from_complex_fermions(complex_fermions)


def build_decomposed_majorana_monomials(
    *,
    q: int,
    majorana_fermions: MajoranaFermions,
    parity_block_slice: ParityBlockSlice,
    in_real_basis: bool,
) -> QMonomialsDecomposed:
    num_majoranas = len(majorana_fermions)
    num_nonzeros = cast(int, pow(2, num_majoranas // 2 - 1))
    num_monomials = math.comb(num_majoranas, q)

    monomials_idxs = np.empty((num_monomials, 2, num_nonzeros), np.int32, order="C")
    if in_real_basis:
        monomials_data = np.empty((num_monomials, num_nonzeros), np.int8, order="C")
    else:
        monomials_data = np.empty((num_monomials, num_nonzeros), np.complex64, order="C")

    for term_num, idx_tuple in enumerate(combinations(range(num_majoranas), q)):
        q_body_term = majorana_fermions[idx_tuple[0]]
        for k in range(1, q):
            q_body_term = q_body_term.dot(majorana_fermions[idx_tuple[k]])

        if in_real_basis:
            q_body_term = q_body_term.real.astype(np.int8)

        q_body_term_coo = q_body_term[parity_block_slice].tocoo()
        monomials_idxs[term_num, 0, :] = q_body_term_coo.row
        monomials_idxs[term_num, 1, :] = q_body_term_coo.col
        monomials_data[term_num, :] = q_body_term_coo.data

    return monomials_idxs, monomials_data


def build_conjugated_compound_coupling_matrix(
    *,
    num_free_complex_fermions: int,
    coupling_strengths: np.ndarray[tuple[int], np.dtype[np.floating]],
    creation_operators: MajoranaFermions,
    vacuum_state: sparse.csr_array,
    block_slice: ParityBlockSlice,
) -> sparse.csc_array:
    num_complex_fermions = len(creation_operators)
    num_open_channels = math.comb(num_complex_fermions, num_free_complex_fermions)
    return _build_conjugated_compound_coupling_matrix(
        occupations=combinations(range(num_complex_fermions), num_free_complex_fermions),
        num_open_channels=num_open_channels,
        coupling_strengths=coupling_strengths,
        creation_operators=creation_operators,
        vacuum_state=vacuum_state,
        block_slice=block_slice,
    )


def _build_conjugated_compound_coupling_matrix(
    *,
    occupations: Iterable[tuple[int, ...]],
    num_open_channels: int,
    coupling_strengths: np.ndarray[tuple[int], np.dtype[np.floating]],
    creation_operators: MajoranaFermions,
    vacuum_state: sparse.csr_array,
    block_slice: ParityBlockSlice,
) -> sparse.csc_array:
    if coupling_strengths.shape != (num_open_channels,):
        raise ValueError(
            "`coupling_strengths` must contain one coupling per generated "
            + f"operator string; expected shape ({num_open_channels},), "
            + f"got {coupling_strengths.shape}."
        )

    coupling_matrix_columns: list[sparse.csr_array] = []
    for indices in occupations:
        state = vacuum_state
        for index in reversed(indices):
            state = creation_operators[index].dot(state)

        coupling_matrix_columns.append(state[block_slice[0]])

    coupling_matrix = sparse.hstack(coupling_matrix_columns, format="csr")

    coupling_matrix = coupling_matrix.multiply(coupling_strengths).tocsr()

    if not np.any(np.imag(coupling_matrix.data)):
        coupling_matrix = coupling_matrix.real

    return cast(sparse.csc_array, coupling_matrix.conj().transpose())


def build_decomposed_width_matrix(
    *,
    conjugated_coupling_matrix: sparse.csc_array,
) -> WidthMatrixDecomposed:
    width_matrix = (
        conjugated_coupling_matrix.conj().transpose() @ conjugated_coupling_matrix
    )
    width_matrix_coo = width_matrix.tocoo()

    num_nonzeros = len(width_matrix_coo.data)
    width_matrix_idxs = np.empty((2, num_nonzeros), np.int32, order="C")
    width_matrix_dtype = np.result_type(width_matrix_coo.data.dtype, np.complex64)
    width_matrix_data = np.empty((num_nonzeros,), width_matrix_dtype, order="C")

    width_matrix_idxs[0, :] = width_matrix_coo.row
    width_matrix_idxs[1, :] = width_matrix_coo.col
    width_matrix_data[:] = width_matrix_coo.data

    return width_matrix_idxs, width_matrix_data


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class MajoranaFermionBasis:
    num_majoranas: int = attrs.field(
        validator=(
            attrs.validators.instance_of(int),
            attrs.validators.gt(0),
            is_even_number,
        ),
    )
    in_real_basis: bool = attrs.field(
        default=False,
        converter=attrs.converters.to_bool,
    )
    is_even_parity: bool = attrs.field(
        default=True,
        converter=attrs.converters.to_bool,
    )

    @cached_property
    def num_complex_fermions(self) -> int:
        return self.num_majoranas // 2

    @cached_property
    def dimension(self) -> int:
        return cast(int, pow(2, self.num_complex_fermions))

    @cached_property
    def majorana_fermions(self) -> MajoranaFermions:
        majorana_fermions = build_majorana_fermions(num_majoranas=self.num_majoranas)

        if self.in_real_basis:
            charge_conjugation_unitary = build_charge_conjugation_unitary_from_majoranas(
                majorana_fermions
            )
            majorana_fermions = rotate_majorana_fermions_to_real_basis(
                majorana_fermions=majorana_fermions,
                charge_conjugation_unitary=charge_conjugation_unitary,
            )

        return majorana_fermions

    @cached_property
    def complex_fermions(self) -> ComplexFermions:
        return build_complex_fermions_from_majoranas(self.majorana_fermions)

    @cached_property
    def charge_conjugation_unitary(self) -> sparse.csr_array:
        return build_charge_conjugation_unitary_from_majoranas(self.majorana_fermions)

    @cached_property
    def parity_block_slice(self) -> ParityBlockSlice:
        vacuum_state = build_vacuum_from_number_of_majoranas(self.num_majoranas)
        if vacuum_state.count_nonzero() != 1:
            raise ValueError("Vacuum state must have only one nonzero entry.")

        vacuum_state_norm = cast(float, vacuum_state.multiply(vacuum_state.conj()).sum())
        if not np.isclose(vacuum_state_norm, 1.0):
            raise ValueError("Vacuum state must be normalized.")

        parity_sector_dimension = vacuum_state.shape[0] // 2
        index_of_nonzero_entry = cast(int, vacuum_state.nonzero()[0][0])

        if (index_of_nonzero_entry < parity_sector_dimension) ^ (not self.is_even_parity):
            block_starting_idx = 0
        else:
            block_starting_idx = parity_sector_dimension

        return (
            slice(block_starting_idx, block_starting_idx + parity_sector_dimension),
            slice(block_starting_idx, block_starting_idx + parity_sector_dimension),
        )

    @cached_property
    def vacuum_state(self) -> sparse.csr_array:
        return build_vacuum_from_complex_fermions(self.complex_fermions)

    def build_decomposed_majorana_monomials(self, *, q: int) -> QMonomialsDecomposed:
        return build_decomposed_majorana_monomials(
            q=q,
            majorana_fermions=self.majorana_fermions,
            parity_block_slice=self.parity_block_slice,
            in_real_basis=self.in_real_basis,
        )

    def build_conjugated_compound_coupling_matrix(
        self,
        *,
        num_free_complex_fermions: int,
        coupling_strengths: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> sparse.csc_array:
        return build_conjugated_compound_coupling_matrix(
            num_free_complex_fermions=num_free_complex_fermions,
            coupling_strengths=coupling_strengths,
            creation_operators=self.complex_fermions[1],
            vacuum_state=self.vacuum_state,
            block_slice=self.parity_block_slice,
        )

    def build_conjugated_compound_coupling_matrix_for_channels(
        self,
        *,
        num_open_channels: int,
        coupling_strengths: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> sparse.csc_array:
        if isinstance(num_open_channels, (bool, np.bool_)) or not isinstance(
            num_open_channels, (int, np.integer)
        ):
            raise TypeError("`num_open_channels` must be an integer.")
        if not 1 <= num_open_channels <= self.dimension // 2:
            raise ValueError(
                "`num_open_channels` must be between 1 and the parity-sector "
                f"dimension {self.dimension // 2}, got {num_open_channels}."
            )
        particle_numbers = range(
            0 if self.is_even_parity else 1, self.num_complex_fermions + 1, 2
        )
        occupations = chain.from_iterable(
            combinations(range(self.num_complex_fermions), number)
            for number in particle_numbers
        )
        return _build_conjugated_compound_coupling_matrix(
            occupations=islice(occupations, int(num_open_channels)),
            num_open_channels=int(num_open_channels),
            coupling_strengths=coupling_strengths,
            creation_operators=self.complex_fermions[1],
            vacuum_state=self.vacuum_state,
            block_slice=self.parity_block_slice,
        )
