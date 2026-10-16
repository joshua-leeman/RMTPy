import unittest
from itertools import combinations

import numpy as np

from rmtpy.fermions import MajoranaFermionBasis


class FermionTests(unittest.TestCase):
    def test_majorana_and_complex_fermion_algebra(self) -> None:
        for real_basis in (False, True):
            with self.subTest(real_basis=real_basis):
                basis = MajoranaFermionBasis(num_majoranas=8, in_real_basis=real_basis)
                majoranas = tuple(
                    operator.toarray() for operator in basis.majorana_fermions
                )
                identity = np.eye(basis.dimension)
                for i, first in enumerate(majoranas):
                    np.testing.assert_allclose(first, first.conj().T, atol=1e-06)
                    for j, second in enumerate(majoranas):
                        np.testing.assert_allclose(
                            first @ second + second @ first,
                            2 * identity if i == j else 0,
                            atol=1e-06,
                        )
                annihilation, creation = basis.complex_fermions
                vacuum = basis.vacuum_state.toarray()
                np.testing.assert_allclose(vacuum.conj().T @ vacuum, [[1.0]], atol=1e-06)
                for i, operator in enumerate(annihilation):
                    np.testing.assert_allclose(
                        operator.toarray().conj().T, creation[i].toarray()
                    )
                    np.testing.assert_allclose(operator @ vacuum, 0, atol=1e-06)
                    for j, adjoint in enumerate(creation):
                        np.testing.assert_allclose(
                            (operator @ adjoint + adjoint @ operator).toarray(),
                            identity if i == j else 0,
                            atol=1e-06,
                        )
                charge = basis.charge_conjugation_unitary.toarray()
                np.testing.assert_allclose(charge.conj().T @ charge, identity, atol=1e-06)

    def test_parity_blocks_and_packed_monomials(self) -> None:
        for even_parity in (False, True):
            basis = MajoranaFermionBasis(num_majoranas=6, is_even_parity=even_parity)
            block = basis.parity_block_slice
            other = MajoranaFermionBasis(num_majoranas=6, is_even_parity=not even_parity)
            self.assertNotEqual(block, other.parity_block_slice)
            if even_parity:
                self.assertAlmostEqual(
                    float(np.linalg.norm(basis.vacuum_state.toarray()[block[0]])), 1.0
                )
            for q in (2, 4):
                indices, coefficients = basis.build_decomposed_majorana_monomials(q=q)
                for term, selection in enumerate(combinations(range(6), q)):
                    product = np.eye(basis.dimension, dtype=np.complex128)
                    for index in selection:
                        product = product @ basis.majorana_fermions[index].toarray()
                    packed = np.zeros((4, 4), dtype=np.complex128)
                    packed[indices[term, 0], indices[term, 1]] = coefficients[term]
                    np.testing.assert_array_equal(packed, product[block])
