import unittest
from collections.abc import Callable
from itertools import product
from typing import cast

import numpy as np

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, SYK, Poisson
from rmtpy.ensembles.many_body_ensemble import UnitaryMatrix
from tests.support import build_compound


class CompoundTests(unittest.TestCase):
    def test_effective_hamiltonians_have_the_expected_width_matrix(self) -> None:
        for source in (GOE, GUE):
            with self.subTest(source=source.__name__):
                couplings = np.array([0.5, 1.0, 1.5])
                compound = CompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=source(num_majoranas=6, seed=18),
                    couplings=couplings,
                )
                control = source(num_majoranas=6, seed=18)
                stream = compound.effective_hamiltonian_stream((1, 2))
                for index in (1, 2):
                    expected = control.generate_matrix(
                        index=index, use_complex_dtype=True
                    )
                    expected[np.arange(3), np.arange(3)] -= 0.5j * couplings**2
                    effective = next(stream).copy()
                    np.testing.assert_allclose(effective, expected, atol=1e-11)
                    np.testing.assert_allclose(
                        1j * (effective - effective.conj().T),
                        np.diag([0.25, 1.0, 2.25, 0.0]),
                        atol=1e-11,
                    )
                    self.assertTrue(np.all(np.linalg.eigvals(effective).imag <= 1e-11))

    def test_poisson_effective_hamiltonians_preserve_physical_decay(self) -> None:
        for flag in ("GOE", "GUE", "GSE", "BdGC", "BdGD"):
            with self.subTest(flag=flag):
                compound = PoissonCompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=Poisson(num_majoranas=6, eigvec_ensemble_flag=flag, seed=73),
                    symmetry_preserving_contacts=False,
                )
                for matrix in (
                    compound.generate_effective_hamiltonian(index=1),
                    *(
                        value.copy()
                        for value in compound.effective_hamiltonian_stream((2, 3))
                    ),
                ):
                    width_matrix = 1j * (matrix - matrix.conj().T)
                    np.testing.assert_allclose(
                        width_matrix, width_matrix.conj().T, atol=1e-11
                    )
                    self.assertGreaterEqual(
                        float(np.min(np.linalg.eigvalsh(width_matrix))), -1e-11
                    )
                    np.testing.assert_allclose(
                        np.trace(width_matrix).real, np.sum(compound.couplings**2)
                    )
                    self.assertTrue(np.all(np.linalg.eigvals(matrix).imag <= 1e-11))

    def test_syk_channels_preserve_parity_and_canonical_openings(self) -> None:
        for (num_majoranas, even_parity, free_fermions), dtype in product(
            ((6, False, 1), (6, True, 2), (8, True, 2), (12, False, 1)),
            ("complex64", "complex128"),
        ):
            with self.subTest(
                num_majoranas=num_majoranas, parity=even_parity, dtype=dtype
            ):
                ensemble = SYK(
                    num_majoranas=num_majoranas,
                    q=4,
                    is_even_parity=even_parity,
                    dtype=dtype,
                    seed=11,
                )
                compound = SYKCompoundEnsemble(
                    symmetry_preserving_contacts=False,
                    ensemble=ensemble,
                    num_free_complex_fermions=free_fermions,
                )
                conjugated = compound.conjugated_coupling_matrix.toarray()
                self.assertIn(
                    conjugated.dtype, (ensemble.real_dtype, ensemble.complex_dtype)
                )
                self.assertEqual(
                    conjugated.shape, (compound.num_open_channels, ensemble.dimension)
                )
                self.assertTrue(np.any(conjugated))
                control = SYK(
                    num_majoranas=num_majoranas,
                    q=4,
                    is_even_parity=even_parity,
                    dtype=dtype,
                    seed=11,
                )
                expected = control.generate_matrix(
                    index=1, use_complex_dtype=True
                ) - 0.5j * (conjugated.conj().T @ conjugated)
                np.testing.assert_allclose(
                    compound.generate_effective_hamiltonian(index=1),
                    expected,
                    atol=2e-6 if dtype == "complex64" else 1e-11,
                )
        mismatch = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False,
            ensemble=SYK(num_majoranas=8, q=4),
            num_free_complex_fermions=1,
        )
        with self.assertRaises(ValueError):
            _ = mismatch.conjugated_coupling_matrix
        symplectic = SYK(num_majoranas=12, q=4)
        couplings = np.ones(6)
        couplings[0] = 2.0
        compound = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False,
            ensemble=SYK(num_majoranas=12, q=4, is_even_parity=False),
            num_free_complex_fermions=1,
            couplings=couplings,
        )
        coupling = compound.conjugated_coupling_matrix
        np.testing.assert_allclose(
            (coupling @ coupling.conj().T).toarray(), np.diag(couplings**2)
        )
        odd = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False,
            ensemble=symplectic,
            num_free_complex_fermions=2,
        )
        self.assertEqual(odd.num_open_channels, 15)
        odd.validate_canonical_channels()

    def test_reaction_scattering_and_delay_matrices_match_dense_resolvents(self) -> None:
        energies = np.array([-0.4, 0.3])
        for source in (GOE, GUE):
            with self.subTest(source=source.__name__):

                def compound(source: type[GOE] | type[GUE] = source) -> CompoundEnsemble:
                    return CompoundEnsemble(
                        num_free_complex_fermions=1,
                        ensemble=source(num_majoranas=6, seed=99),
                        couplings=np.array([0.5, 0.8, 1.1]),
                    )

                hamiltonian = source(num_majoranas=6, seed=99).generate_matrix(
                    index=1, use_complex_dtype=True
                )
                coupling = np.zeros((4, 3))
                coupling[:3] = np.diag([0.5, 0.8, 1.1])
                expected_k = np.array(
                    [
                        0.5
                        * coupling.T
                        @ np.linalg.solve(energy * np.eye(4) - hamiltonian, coupling)
                        for energy in energies
                    ]
                )
                expected_k2 = np.array(
                    [
                        0.5
                        * coupling.T
                        @ np.linalg.matrix_power(
                            np.linalg.inv(energy * np.eye(4) - hamiltonian), 2
                        )
                        @ coupling
                        for energy in energies
                    ]
                )
                k, _ = next(compound().reaction_matrix_stream((1,), energies=energies))
                pair_k, pair_k2, _ = next(
                    compound().reaction_matrix_pair_stream((1,), energies=energies)
                )
                scattering, _ = next(
                    compound().scattering_matrix_stream((1,), energies=energies)
                )
                identity = np.eye(3)
                expected_s = np.linalg.solve(
                    identity + 1j * expected_k, identity - 1j * expected_k
                )
                np.testing.assert_allclose(
                    scattering.conj().transpose(0, 2, 1) @ scattering,
                    np.broadcast_to(identity, scattering.shape),
                    atol=1e-11,
                )
                expected_q = np.array(
                    [
                        2
                        * np.linalg.solve(identity - 1j * reaction, derivative)
                        @ np.linalg.inv(identity + 1j * reaction)
                        for reaction, derivative in zip(
                            expected_k, expected_k2, strict=True
                        )
                    ]
                )
                q, _ = next(
                    compound().wigner_smith_matrix_stream((1,), energies=energies)
                )
                delays, _ = next(compound().time_delays_stream((1,), energies=energies))
                np.testing.assert_allclose(q, q.conj().transpose(0, 2, 1), atol=1e-11)
                self.assertTrue(np.all(delays > 0))
                for quantity, measured, expected in (
                    ("reaction", k, expected_k),
                    ("paired reaction", pair_k, expected_k),
                    ("squared resolvent", pair_k2, expected_k2),
                    ("scattering", scattering, expected_s),
                    ("Wigner-Smith", q, expected_q),
                    ("delays", delays, np.linalg.eigvalsh(expected_q)),
                ):
                    with self.subTest(quantity=quantity):
                        np.testing.assert_allclose(measured, expected, atol=1e-11)

    def test_partial_widths_match_rotated_channel_amplitudes(self) -> None:
        for source in (GOE, GUE, GSE):
            with self.subTest(source=source.__name__):
                couplings = np.array([0.5, 0.8, 1.1])
                compound = CompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=source(num_majoranas=6, seed=92),
                    couplings=couplings,
                    symmetry_preserving_contacts=False,
                )
                control = source(num_majoranas=6, seed=92)
                eigenvalues, eigenvectors = next(control.eigsys_stream((1,)))
                expected = np.abs(eigenvectors[:3, :].conj().T * couplings) ** 2
                widths = next(compound.partial_widths_stream((1,)))
                np.testing.assert_allclose(widths.sum(axis=0), couplings**2, atol=1e-11)
                self.assertTrue(np.all(widths >= 0))
                self.assertEqual(len(eigenvalues), len(widths))
                if source is GSE:
                    # Sum Kramers partners so the check does not select a degenerate basis.
                    widths = widths.reshape(2, 2, 3).sum(axis=1)
                    expected = expected.reshape(2, 2, 3).sum(axis=1)
                np.testing.assert_allclose(widths, expected, atol=1e-11)

    def test_couplings_are_copied_and_validated(self) -> None:
        values = np.array([0.5, 0.8])
        compound = CompoundEnsemble(
            num_free_complex_fermions=1, ensemble=GOE(num_majoranas=4), couplings=values
        )
        values[0] = 9.0
        np.testing.assert_array_equal(compound.couplings, [0.5, 0.8])
        self.assertFalse(np.shares_memory(values, compound.couplings))
        create = cast(Callable[..., CompoundEnsemble], CompoundEnsemble)
        for invalid in (np.nan, np.inf, -1.0, [1.0], [1.0, np.nan], [1.0, -1.0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _ = create(
                    ensemble=GOE(num_majoranas=4),
                    num_free_complex_fermions=1,
                    couplings=invalid,
                )
        scalar = create(
            ensemble=GOE(num_majoranas=4), num_free_complex_fermions=1, couplings=0.8
        )
        np.testing.assert_array_equal(scalar.couplings, [0.8, 0.8])

    def test_complex_rotation_preserves_its_eigenvectors(self) -> None:
        compound = build_compound()
        eigenvectors = np.array([[1.0, 1j], [1j, 1.0]]) / np.sqrt(2)
        original = eigenvectors.copy()
        rotated, adjoint = compound._rotate_coupling_matrix_by_eigvecs(
            cast(UnitaryMatrix, eigenvectors)
        )
        np.testing.assert_array_equal(eigenvectors, original)
        np.testing.assert_allclose(adjoint, rotated.conj())
