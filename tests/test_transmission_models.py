import unittest
from functools import reduce
from itertools import combinations, product
from unittest.mock import patch

import numpy as np

from rmtpy import contacts
from rmtpy.compounds import PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.theory.covariance import ApertureAlgebra, covariance, prepare_aperture
from rmtpy.theory.transmission import (
    contact_compound,
    predict_contacts,
    predict_transmission,
)
from tests.test_self_consistent_transmission import gaussian_basis


def projector_average(matrix):
    dimension = len(matrix)
    half = dimension // 2
    phases = np.array(list(product([1, 1j, -1, -1j], repeat=dimension - 1)))
    vectors = np.vstack(
        [
            np.eye(dimension),
            np.column_stack([np.ones(len(phases)), phases]) / np.sqrt(dimension),
        ]
    )
    weights = np.r_[
        np.full(dimension, 1 / dimension), np.full(len(phases), dimension / len(phases))
    ] / (dimension + 1)
    partners = np.column_stack((-vectors[:, half:], vectors[:, :half])).conj()
    pair = np.stack([vectors, partners], axis=-1)
    projectors = pair @ pair.conj().transpose(0, 2, 1)
    return half * np.einsum("n,nij->ij", weights, projectors @ matrix @ projectors) / 3


def majoranas():
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    operators = []
    for i in range(4):
        for op in (
            x if i == 0 else np.kron(x, np.kron(z, np.eye(2 ** (i - 1)))),
            np.kron(y, np.eye(2**i)),
        ):
            for _ in range(3 - i):
                op = np.kron(x, op)
            operators.append(op)
    return np.array(operators)


class MomentTests(unittest.TestCase):
    def test_projectors_include_crossed_terms(self):
        rng = np.random.default_rng(3812)
        tiny = np.diag([2.0**-80, 1.0])
        paired = Poisson(num_majoranas=4, eigvec_ensemble_flag="GSE")
        np.testing.assert_array_equal(covariance(paired, tiny), tiny / 3)
        for n in (4, 6):
            e = Poisson(num_majoranas=n, eigvec_ensemble_flag="GSE")
            d = e.dimension
            arbitrary = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            for x in (
                arbitrary,
                arbitrary + arbitrary.conj().T,
                np.eye(d),
                np.diag(np.linspace(0.3, 1, d)),
            ):
                expected = projector_average(x)
                np.testing.assert_allclose(covariance(e, x), expected, rtol=0, atol=2e-15)
                if d == 2:
                    np.testing.assert_allclose(expected, x / 3, rtol=0, atol=1e-15)

    def test_groups_with_unequal_partners_and_missing_rows(self):
        e = Poisson(num_majoranas=6, eigvec_ensemble_flag="GSE")
        for strengths in ([0.3, 0.3, 0.9], [0.3, 0.3, 0.3, 0.3], [0.3, 0.6, 0.3, 0.6]):
            c = PoissonCompoundEnsemble(
                ensemble=e,
                num_open_channels=len(strengths),
                couplings=strengths,
                symmetry_preserving_contacts=False,
            )
            grouped = prepare_aperture(c)
            x = np.zeros(4)
            x[: len(strengths)] = np.square(strengths) / (2 * e.spectral_radius)
            groups, labels = np.unique(
                np.column_stack((x, np.roll(x, 2))), axis=0, return_inverse=True
            )
            sample = np.arange(len(groups)) + 1j * np.arange(len(groups))[::-1]
            expected = projector_average(np.diag(sample[labels])).diagonal()
            np.testing.assert_allclose(
                grouped.covariance(sample)[labels], expected, atol=1e-15
            )
            np.testing.assert_allclose(
                grouped.trace(sample), sample[labels].mean(), atol=1e-15
            )
            for limit in (0, 128):
                with patch("rmtpy.theory.covariance.MAX_PREPARED_UNKNOWNS", limit):
                    full = ApertureAlgebra(c, reduce_sectors=False)
                expanded = sample[labels, None, None]
                np.testing.assert_allclose(
                    full.covariance(expanded).ravel(), expected, atol=1e-15
                )
                np.testing.assert_allclose(
                    full.contraction(expanded), grouped.contraction(sample), atol=1e-15
                )

    def test_gaussian_dense_actions(self):
        x = np.arange(16).reshape(4, 4) + 1j * np.eye(4)[::-1]
        for family in (GOE, GUE, GSE, BdGC, BdGD):
            e = family(num_majoranas=6)
            expected = (
                sum(a @ x @ a for a in gaussian_basis(e.initialism, 4))
                * (e.std_dev / e.spectral_radius) ** 2
            )
            np.testing.assert_allclose(covariance(e, x), expected, rtol=0, atol=4e-15)

    def test_signed_pauli_conjugation_both_parities(self):
        rng = np.random.default_rng(271)
        for q, even in product((4, 6), (True, False)):
            e = SYK(num_majoranas=8, q=q, is_even_parity=even)
            operators = majoranas()
            if e.dyson_index == 1:
                rotation = (
                    np.eye(16) - 1j * reduce(np.matmul, operators[::2])
                ) / np.sqrt(2)
                operators = rotation @ operators @ rotation.conj().T
            block = slice(0, 8) if even else slice(8, 16)
            terms = np.array(
                [
                    reduce(np.matmul, group)[block, block]
                    for group in combinations(operators, q)
                ]
            )
            x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
            expected = (terms @ x @ terms.conj().transpose(0, 2, 1)).sum(axis=0) * (
                e.std_dev / e.spectral_radius
            ) ** 2
            np.testing.assert_allclose(covariance(e, x), expected, rtol=0, atol=2e-15)

    def test_sector_includes_omitted_zeros(self):
        e = SYK(num_majoranas=8, q=4, is_even_parity=True)
        for count, backend in ((7, "fermion-number"), (6, "fock-diagonal")):
            c = SYKCompoundEnsemble(
                ensemble=e,
                num_open_channels=count,
                couplings=[0.0] + [0.8] * (count - 1),
                symmetry_preserving_contacts=False,
            )
            self.assertEqual(prepare_aperture(c).backend, backend)
            reduced, full = [
                predict_transmission(
                    energies=np.array([0.2 * e.spectral_radius]),
                    compound=c,
                    reduce_sectors=choice,
                )
                for choice in (True, False)
            ]
            np.testing.assert_allclose(
                reduced.mean_scattering_amplitudes,
                full.mean_scattering_amplitudes,
                atol=2e-12,
            )
            if count == 6:
                self.assertGreater(np.ptp(reduced.transmission_coefficients[1:]), 0.006)


class PhysicalPredictionTests(unittest.TestCase):
    def test_doublet_closure_separate_from_direct_and_withheld_scale(self):
        e = Poisson(num_majoranas=4, eigvec_ensemble_flag="GSE", seed=127)
        c = PoissonCompoundEnsemble(
            ensemble=e,
            num_open_channels=2,
            couplings=np.sqrt(e.spectral_radius * np.array([0.3, 1.0])),
            symmetry_preserving_contacts=False,
        )
        for reduced in (True, False):
            p = predict_transmission(
                energies=np.array([0.19 * e.spectral_radius]),
                compound=c,
                reduce_sectors=reduced,
            )
            self.assertAlmostEqual(
                p.transmission_coefficients[0, 0], 0.67444845, places=8
            )
            self.assertLess(p.diagnostics[0, 0], 1e-10)
        with self.assertRaisesRegex(ValueError, "paired"):
            contact_compound(ensemble=e, contacts=c.contacts, multiplier=1.0)

    def test_optical_and_closure_at_actual_probes(self):
        e = GUE(num_majoranas=6)
        w = np.diag(np.sqrt(e.spectral_radius * np.array([2.0**-80, 0, 0.25, 4.0])))
        probes = e.spectral_radius * np.array([1.5, 0.0, -1.5, 0.0])
        kwargs = dict(
            ensemble=e,
            contacts=contacts.prepare(w, ensemble=e),
            energies=probes,
            multiplier=-1.0,
        )
        optical = predict_contacts(**kwargs, reference_model="optical")
        closure = predict_contacts(**kwargs, reference_model="self_consistent")
        self.assertNotEqual(optical.backend, closure.backend)
        self.assertAlmostEqual(optical.transmission_coefficients[0, 1] / (2.0**-78), 1.0)
        np.testing.assert_allclose(optical.mean_scattering_amplitudes[2:, 1], [0.6, -0.6])
        for p in (optical, closure):
            np.testing.assert_array_equal(
                p.mean_scattering_amplitudes[:, 1], p.mean_scattering_amplitudes[:, 3]
            )
            np.testing.assert_allclose(
                p.mean_scattering_amplitudes[:, 0],
                p.mean_scattering_amplitudes[:, 2].conj(),
            )
            self.assertLess(p.mean_scattering_amplitudes[2, 0].imag, 0)
            np.testing.assert_array_equal(p.transmission_coefficients[1], 0)
        with self.assertRaises(ValueError):
            predict_contacts(
                **(kwargs | dict(energies=[0.0, 2**53 + 1])), reference_model="optical"
            )

    def test_domain_is_independent_of_numerical_admission(self):
        for e, w, reason in (
            (GUE(num_majoranas=6), np.ones((4, 2)), "orthogonal"),
            (GOE(num_majoranas=6), np.eye(4, dtype=complex)[:, :2] * 1j, "Real"),
            (GSE(num_majoranas=6), np.eye(4)[:, [0, 2]] * [1.0, 0.25], "paired"),
            (SYK(num_majoranas=8, q=4), np.eye(8)[:, :2], "orientation"),
            (
                Poisson(num_majoranas=6, eigvec_ensemble_flag="BdGC"),
                np.eye(4)[:, :2],
                "Poisson",
            ),
            (
                Poisson(num_majoranas=6, eigvec_ensemble_flag="BdGD"),
                np.eye(4)[:, :2],
                "Poisson",
            ),
        ):
            bound = contacts.prepare(w, ensemble=e)
            for law in ("optical", "self_consistent"):
                with self.assertRaisesRegex(ValueError, reason):
                    predict_contacts(
                        ensemble=e,
                        contacts=bound,
                        energies=[0.0],
                        multiplier=1.0,
                        reference_model=law,
                    )

    def test_invariant_frames_and_physical_syk(self):
        for family, law in ((GOE, "orthogonal"), (GUE, "unitary"), (GSE, "symplectic")):
            e = family(num_majoranas=6)
            bound = contacts.haar(
                ensemble=e, channels=2, law=law, seed=23, strengths=[0.7, 0.7]
            )
            for source in [
                bound,
                contacts.prepare(
                    bound.matrix, ensemble=e, partners=bound.record.get("partners")
                ),
            ]:
                c = contact_compound(ensemble=e, contacts=source, multiplier=-2.0)
                np.testing.assert_allclose(c.couplings, 1.4)
        e = GSE(num_majoranas=6)
        columns = np.diag([0.4, 0.75, 0.4, 0.75])
        paired = contacts.prepare(columns, ensemble=e, partners=[2, 3, 0, 1])
        p = predict_contacts(
            ensemble=e,
            contacts=paired,
            multiplier=1.0,
            energies=[0.1],
            reference_model="self_consistent",
        )
        actual = p.mean_scattering_amplitudes[:, 0]
        np.testing.assert_array_equal(actual[:2], actual[2:])
        self.assertGreater(abs(actual[0] - actual[1]), 0.01)
        e = SYK(num_majoranas=8, q=4, is_even_parity=True)
        for preserve in (True, False):
            c = SYKCompoundEnsemble(
                ensemble=e,
                num_open_channels=2,
                couplings=[0.5, 0.8],
                symmetry_preserving_contacts=preserve,
            )
            rebuilt = contact_compound(ensemble=e, contacts=c.contacts, multiplier=1.0)
            np.testing.assert_array_equal(rebuilt.contacts.matrix, c.contacts.matrix)
        with self.assertRaisesRegex(ValueError, "orientation"):
            contact_compound(
                ensemble=e,
                contacts=contacts.haar(ensemble=e, channels=2, law="orthogonal", seed=12),
                multiplier=1.0,
            )
