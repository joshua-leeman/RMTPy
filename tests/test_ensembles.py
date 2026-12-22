import math
import unittest
from itertools import combinations
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.ensembles.many_body_ensemble import ManyBodyEnsemble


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


class EnsembleTests(unittest.TestCase):
    def test_gaussian_entry_covariance_is_invariant_under_basis_rotation(self) -> None:
        # A real two-coordinate rotation is an allowed transformation in all
        # three classes (with its conjugate partner in the GSE representation).
        rotation = np.array([[1.0, 1.0], [-1.0, 1.0]]) / math.sqrt(2)
        for ensemble_type in (GOE, GUE, GSE):
            for dtype in ("complex64", "complex128"):
                with self.subTest(ensemble=ensemble_type.__name__, dtype=dtype):
                    ensemble = ensemble_type(num_majoranas=8, seed=501, dtype=dtype)
                    num_components = 3 if ensemble_type is GOE else 4
                    samples = np.empty((20000, num_components))
                    rotated = np.empty_like(samples)
                    for index, matrix in enumerate(
                        ensemble.matrix_stream(range(1, len(samples) + 1))
                    ):
                        block = matrix[:2, :2] / ensemble.std_dev
                        transformed = rotation @ block @ rotation.T
                        samples[index, :3] = block[(0, 1, 1), (0, 1, 0)].real
                        rotated[index, :3] = transformed[(0, 1, 1), (0, 1, 0)].real
                        if num_components == 4:
                            samples[index, 3:] = block[1:2, 0].imag
                            rotated[index, 3:] = transformed[1:2, 0].imag
                    expected = np.diag([2.0, 2.0, 1.0, 1.0][:num_components])
                    for values in (samples, rotated):
                        mean = cast(
                            np.ndarray[tuple[int], np.dtype[np.float64]],
                            values.mean(axis=0),
                        )
                        np.testing.assert_allclose(mean, 0, atol=0.04)
                        np.testing.assert_allclose(
                            np.cov(values, rowvar=False), expected, atol=0.08, rtol=0
                        )

    def test_bdgc_pairing_covariance_is_invariant_under_phase_rotation(self) -> None:
        for num_majoranas in (4, 8):
            for dtype in ("complex64", "complex128"):
                with self.subTest(num_majoranas=num_majoranas, dtype=dtype):
                    ensemble = BdGC(num_majoranas=num_majoranas, seed=502, dtype=dtype)
                    halfway = ensemble.dimension // 2
                    rows, columns = np.triu_indices(halfway)
                    phase = np.exp(1j * math.pi / 8)
                    # U = diag(e^(i theta) I, e^(-i theta) I) preserves
                    # particle-hole symmetry and sends B to e^(2i theta) B.
                    rotation = np.diag([phase] * halfway + [phase.conjugate()] * halfway)
                    samples = np.empty((20000, 2 * len(rows)))
                    rotated = np.empty_like(samples)
                    for index, matrix in enumerate(
                        ensemble.matrix_stream(range(1, len(samples) + 1))
                    ):
                        block = matrix[:halfway, halfway:] / ensemble.std_dev
                        entries = block[rows, columns]
                        samples[index] = np.concatenate((entries.real, entries.imag))
                        transformed = rotation @ matrix @ rotation.conj().T
                        block = transformed[:halfway, halfway:] / ensemble.std_dev
                        entries = block[rows, columns]
                        rotated[index] = np.concatenate((entries.real, entries.imag))
                    expected = np.diag(np.tile(np.where(rows == columns, 2.0, 1.0), 2))
                    for values in (samples, rotated):
                        mean = cast(
                            np.ndarray[tuple[int], np.dtype[np.float64]],
                            values.mean(axis=0),
                        )
                        np.testing.assert_allclose(mean, 0, atol=0.06)
                        np.testing.assert_allclose(
                            np.cov(values, rowvar=False), expected, atol=0.12, rtol=0
                        )

    def test_seeded_generation_streaming_and_eigensystems(self) -> None:
        for ensemble_type in (GOE, GUE, GSE, BdGC, BdGD, Poisson, SYK):
            for dtype in ("complex64", "complex128"):
                with self.subTest(ensemble=ensemble_type.__name__, dtype=dtype):
                    ensemble = create_ensemble(ensemble_type, dtype=dtype, seed=73)
                    streamed = create_ensemble(ensemble_type, dtype=dtype, seed=73)
                    matrices = streamed.matrix_stream((1, 2, 3))
                    tolerance = 2e-05 if dtype == "complex64" else 1e-11
                    previous = None
                    for draw_index in range(1, 4):
                        matrix = ensemble.generate_matrix(index=draw_index)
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
                    matrix = control.generate_matrix(index=1)
                    eigenvalues, eigenvectors = next(solver.eigsys_stream((1,)))
                    np.testing.assert_allclose(
                        matrix @ eigenvectors, eigenvectors * eigenvalues, atol=tolerance
                    )
                    np.testing.assert_allclose(
                        eigenvectors.conj().T @ eigenvectors, np.eye(8), atol=tolerance
                    )

    def test_symplectic_and_particle_hole_symmetries(self) -> None:
        for ensemble_type in (GSE, BdGC, BdGD):
            with self.subTest(ensemble=ensemble_type.__name__):
                matrix = ensemble_type(num_majoranas=8, seed=18).generate_matrix(index=1)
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
                    coefficients = np.sqrt(variance) * np.random.Generator(
                        np.random.PCG64DXSM(
                            np.random.SeedSequence(ensemble.sequence.key(1, 2))
                        )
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
                            * product[basis.parity_block_slice]
                            .toarray()
                            .astype(np.complex128)
                        )
                    matrix = ensemble.generate_matrix(index=1)
                    np.testing.assert_allclose(matrix, expected, atol=1e-11, rtol=0)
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

    def test_poisson_eigenvalues_preserve_selected_degeneracy(self) -> None:
        for flag in ("GOE", "GUE", "GSE"):
            for dtype in ("complex64", "complex128"):
                with self.subTest(flag=flag, dtype=dtype):
                    ensemble = Poisson(
                        num_majoranas=8, eigvec_ensemble_flag=flag, dtype=dtype, seed=12
                    )
                    degeneracy = 2 if flag == "GSE" else 1
                    self.assertEqual(ensemble.eigval_degeneracy, degeneracy)
                    self.assertEqual(ensemble.dyson_index, 0)
                    for eigenvalues in ensemble.eigvals_stream((1, 2, 3)):
                        self.assertEqual(eigenvalues.shape, (ensemble.dimension,))
                        self.assertEqual(eigenvalues.dtype, ensemble.real_dtype)
                        self.assertTrue(np.all(np.diff(eigenvalues) >= 0))
                        self.assertTrue(
                            np.all(np.abs(eigenvalues) <= ensemble.spectral_radius)
                        )
                        self.assertEqual(
                            len(np.unique(eigenvalues)), ensemble.dimension // degeneracy
                        )
                        if degeneracy == 2:
                            np.testing.assert_array_equal(
                                eigenvalues[::2], eigenvalues[1::2]
                            )

    def test_poisson_preserves_drawn_spectra_and_independent_frame(self) -> None:
        for flag in ("GOE", "GUE", "GSE"):
            for dtype in ("complex64", "complex128"):
                for use_complex_dtype in (False, True):
                    with self.subTest(
                        flag=flag, dtype=dtype, use_complex_dtype=use_complex_dtype
                    ):
                        ensemble = Poisson(
                            num_majoranas=8,
                            eigvec_ensemble_flag=flag,
                            dtype=dtype,
                            seed=12,
                        )
                        streamed = attrs.evolve(ensemble)
                        control = attrs.evolve(ensemble)
                        self.assertNotEqual(
                            ensemble.sequence.key(1, 3), ensemble.sequence.key(1, 4)
                        )
                        matrices = streamed.matrix_stream(
                            (1, 2, 3), use_complex_dtype=use_complex_dtype
                        )
                        eigensystems = control.eigsys_stream(
                            (1, 2, 3), use_complex_dtype=use_complex_dtype
                        )
                        tolerance = 2e-05 if dtype == "complex64" else 1e-11
                        for draw_index in range(1, 4):
                            matrix = ensemble.generate_matrix(
                                index=draw_index, use_complex_dtype=use_complex_dtype
                            )
                            eigenvalues, eigenvectors = next(eigensystems)
                            expected_dtype = (
                                ensemble.real_dtype
                                if flag == "GOE" and not use_complex_dtype
                                else ensemble.complex_dtype
                            )
                            self.assertEqual(matrix.dtype, expected_dtype)
                            np.testing.assert_allclose(
                                matrix, next(matrices), atol=tolerance
                            )
                            np.testing.assert_allclose(
                                np.linalg.eigvalsh(matrix), eigenvalues, atol=tolerance
                            )
                            np.testing.assert_allclose(
                                matrix @ eigenvectors,
                                eigenvectors * eigenvalues,
                                atol=tolerance,
                            )
                            np.testing.assert_allclose(
                                eigenvectors.conj().T @ eigenvectors,
                                np.eye(ensemble.dimension),
                                atol=tolerance,
                            )

    def test_poisson_gse_matrices_preserve_kramers_symmetry(self) -> None:
        for num_majoranas in (4, 8):
            for dtype in ("complex64", "complex128"):
                with self.subTest(num_majoranas=num_majoranas, dtype=dtype):
                    ensemble = Poisson(
                        num_majoranas=num_majoranas,
                        eigvec_ensemble_flag="GSE",
                        dtype=dtype,
                        seed=18,
                    )
                    halfway = ensemble.dimension // 2
                    identity = np.eye(halfway)
                    zeros = np.zeros_like(identity)
                    symplectic_form = np.block([[zeros, identity], [-identity, zeros]])
                    tolerance = 2e-05 if dtype == "complex64" else 1e-11
                    matrix = ensemble.generate_matrix(index=1)
                    eigenvalues = np.linalg.eigvalsh(matrix)
                    np.testing.assert_allclose(matrix, matrix.conj().T, atol=tolerance)
                    np.testing.assert_allclose(
                        matrix,
                        -symplectic_form @ matrix.conj() @ symplectic_form,
                        atol=tolerance,
                    )
                    np.testing.assert_allclose(
                        eigenvalues[::2], eigenvalues[1::2], atol=tolerance
                    )

    def test_poisson_streams_yield_requested_number(self) -> None:
        for flag in ("GOE", "GUE", "GSE"):
            for dtype in ("complex64", "complex128"):
                for realizs in (0, 1, 3):
                    with self.subTest(flag=flag, dtype=dtype, realizs=realizs):
                        ensemble = Poisson(
                            num_majoranas=6,
                            eigvec_ensemble_flag=flag,
                            dtype=dtype,
                            seed=12,
                        )
                        self.assertEqual(
                            len(list(ensemble.eigvals_stream(range(1, realizs + 1)))),
                            realizs,
                        )
                        self.assertEqual(
                            len(list(ensemble.eigsys_stream(range(1, realizs + 1)))),
                            realizs,
                        )
                        self.assertEqual(
                            len(list(ensemble.matrix_stream(range(1, realizs + 1)))),
                            realizs,
                        )

    def test_physical_scale_and_invalid_ensemble_parameters(self) -> None:
        for ensemble_type in (GOE, GUE, GSE, BdGC, BdGD, Poisson, SYK):
            first = create_ensemble(ensemble_type, seed=9)
            scaled = create_ensemble(ensemble_type, interaction_strength=2.0, seed=9)
            self.assertNotEqual(first.sequence.generation, scaled.sequence.generation)

            def fixed_variates(key):
                return np.random.default_rng(102 + key[-1])

            with patch("rmtpy.draws._generator", side_effect=fixed_variates):
                np.testing.assert_allclose(
                    scaled.generate_matrix(index=1),
                    2 * first.generate_matrix(index=1),
                    atol=1e-11,
                )
        for num_majoranas, q in ((5, 2), (4, 4), (8, 3), (8, 12), (28, 6)):
            with (
                self.subTest(num_majoranas=num_majoranas, q=q),
                self.assertRaises(ValueError),
            ):
                _ = SYK(num_majoranas=num_majoranas, q=q)
        with self.assertRaises(ValueError):
            _ = Poisson(num_majoranas=6, eigvec_ensemble_flag="unknown")
