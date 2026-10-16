import math
import unittest
from itertools import combinations

import numpy as np

from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.ensembles.many_body_ensemble import ManyBodyEnsemble
from rmtpy.fermions import MajoranaFermionBasis


def create_ensemble(
    ensemble_type: type[ManyBodyEnsemble],
    *,
    seed: int,
    dtype: str = "complex128",
    interaction_strength: float = 1.0,
) -> ManyBodyEnsemble:
    if ensemble_type is SYK:
        return SYK(
            num_majoranas=8,
            q=4,
            seed=seed,
            dtype=dtype,
            interaction_strength=interaction_strength,
        )

    return ensemble_type(
        num_majoranas=8, seed=seed, dtype=dtype, interaction_strength=interaction_strength
    )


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


class EnsembleTests(unittest.TestCase):
    def test_seeded_generation_streaming_and_eigensystems(self) -> None:
        for ensemble_type in (GOE, GUE, GSE, BdGC, BdGD, Poisson, SYK):
            for dtype in ("complex64", "complex128"):
                with self.subTest(ensemble=ensemble_type.__name__, dtype=dtype):
                    ensemble = create_ensemble(ensemble_type, dtype=dtype, seed=73)
                    streamed = create_ensemble(ensemble_type, dtype=dtype, seed=73)
                    matrices = streamed.matrix_stream(3)
                    tolerance = 2e-05 if dtype == "complex64" else 1e-11
                    previous = None
                    for _ in range(3):
                        matrix = ensemble.generate_matrix()
                        from_stream = next(matrices).copy()
                        self.assertEqual(matrix.shape, (8, 8))
                        expected_dtype = (
                            ensemble.real_dtype
                            if ensemble.dyson_index == 1
                            else ensemble.complex_dtype
                        )
                        self.assertEqual(matrix.dtype, expected_dtype)
                        np.testing.assert_allclose(
                            matrix, matrix.conj().T, atol=tolerance
                        )
                        np.testing.assert_allclose(matrix, from_stream, atol=tolerance)
                        if previous is not None:
                            self.assertFalse(np.allclose(matrix, previous))
                        previous = from_stream
                    control = create_ensemble(ensemble_type, dtype=dtype, seed=19)
                    solver = create_ensemble(ensemble_type, dtype=dtype, seed=19)
                    matrix = control.generate_matrix()
                    eigenvalues, eigenvectors = next(solver.eigsys_stream(1))
                    np.testing.assert_allclose(
                        matrix @ eigenvectors, eigenvectors * eigenvalues, atol=tolerance
                    )
                    np.testing.assert_allclose(
                        eigenvectors.conj().T @ eigenvectors, np.eye(8), atol=tolerance
                    )

    def test_symplectic_and_particle_hole_symmetries(self) -> None:
        for ensemble_type in (GSE, BdGC, BdGD):
            with self.subTest(ensemble=ensemble_type.__name__):
                matrix = ensemble_type(num_majoranas=8, seed=18).generate_matrix()
                eigenvalues = np.linalg.eigvalsh(matrix)
                if ensemble_type is GSE:
                    np.testing.assert_allclose(
                        eigenvalues[::2], eigenvalues[1::2], atol=1e-11
                    )
                    np.testing.assert_allclose(matrix[4:, 4:], matrix[:4, :4].conj())
                    np.testing.assert_allclose(matrix[:4, 4:], -matrix[:4, 4:].T)
                else:
                    np.testing.assert_allclose(
                        eigenvalues, -eigenvalues[::-1], atol=1e-11
                    )
                    if ensemble_type is BdGC:
                        np.testing.assert_allclose(matrix[4:, 4:], -matrix[:4, :4].conj())
                        np.testing.assert_allclose(matrix[:4, 4:], matrix[:4, 4:].T)
                    else:
                        np.testing.assert_array_equal(matrix.real, 0)

    def test_syk_hamiltonian_matches_dense_operator_construction(self) -> None:
        for num_majoranas, q in ((6, 2), (6, 4), (8, 4), (8, 6), (12, 4)):
            for even_parity in (False, True):
                with self.subTest(num_majoranas=num_majoranas, q=q, parity=even_parity):
                    ensemble = SYK(
                        num_majoranas=num_majoranas,
                        q=q,
                        is_even_parity=even_parity,
                        seed=91,
                    )
                    basis = ensemble.majorana_fermion_basis
                    expected = np.zeros(
                        (ensemble.dimension, ensemble.dimension), dtype=np.complex128
                    )
                    variance = math.factorial(q - 1) / num_majoranas ** (q - 1)
                    coefficients = np.sqrt(variance) * np.random.default_rng(
                        91
                    ).standard_normal(math.comb(num_majoranas, q))
                    prefactor = 1j if q % 4 == 2 else 1.0
                    for coefficient, selection in zip(
                        coefficients, combinations(range(num_majoranas), q), strict=True
                    ):
                        product = basis.majorana_fermions[selection[0]]
                        for index in selection[1:]:
                            product = product @ basis.majorana_fermions[index]
                        expected += (
                            prefactor
                            * coefficient
                            * product[basis.parity_block_slice].toarray()
                        )
                    matrix = ensemble.generate_matrix()
                    np.testing.assert_allclose(matrix, expected, atol=1e-11)
                    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-11)
                    expected_beta = (
                        0
                        if q == 2
                        else {(0, 0): 1, (0, 4): 4}.get((q % 4, num_majoranas % 8), 2)
                    )
                    self.assertEqual(ensemble.dyson_index, expected_beta)
                    self.assertEqual(
                        ensemble.eigval_degeneracy, 2 if expected_beta == 4 else 1
                    )

    def test_poisson_preserves_drawn_spectra_and_basis_rng(self) -> None:
        for flag in ("GOE", "GUE", "GSE"):
            with self.subTest(flag=flag):
                ensemble = Poisson(num_majoranas=6, eigvec_ensemble_flag=flag, seed=12)
                control = Poisson(num_majoranas=6, eigvec_ensemble_flag=flag, seed=12)
                self.assertIs(ensemble.rng, ensemble.eigvec_ensemble.rng)
                matrices = ensemble.matrix_stream(3)
                eigensystems = control.eigsys_stream(3)
                for _ in range(3):
                    matrix = next(matrices).copy()
                    eigenvalues, _ = next(eigensystems)
                    np.testing.assert_allclose(
                        np.linalg.eigvalsh(matrix), eigenvalues, atol=1e-11
                    )
                    self.assertTrue(
                        np.all(np.abs(eigenvalues) <= ensemble.spectral_radius)
                    )

    def test_physical_scale_and_invalid_ensemble_parameters(self) -> None:
        for ensemble_type in (GOE, GUE, GSE, BdGC, BdGD, Poisson, SYK):
            first = create_ensemble(ensemble_type, seed=9)
            scaled = create_ensemble(ensemble_type, interaction_strength=2.0, seed=9)
            np.testing.assert_allclose(
                scaled.generate_matrix(), 2 * first.generate_matrix(), atol=1e-11
            )
        for num_majoranas, q in ((5, 2), (4, 4), (8, 3), (8, 12), (28, 6)):
            with (
                self.subTest(num_majoranas=num_majoranas, q=q),
                self.assertRaises(ValueError),
            ):
                _ = SYK(num_majoranas=num_majoranas, q=q)
        with self.assertRaises(ValueError):
            _ = Poisson(num_majoranas=6, eigvec_ensemble_flag="unknown")
