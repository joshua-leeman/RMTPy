import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import contacts, solves
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.draws import draw
from rmtpy.ensembles import GOE, GSE, GUE, SYK, Poisson
from rmtpy.plans import generation_for


def reopen(prepared, ensemble):
    record = json.loads(json.dumps(prepared.record))
    return contacts.prepare(record, ensemble=generation_for(ensemble))


class PhysicalContacts(TestCase):
    def test_general_matrix_preserves_basis_phases_order_and_ownership(self):
        ensemble = GOE(num_majoranas=4)
        matrix = np.array([[1, 1j, 0], [1j, 2, 0]], complex)
        original = matrix.copy()
        labels = ["left", "right", "dark"]
        bound = contacts.prepare(matrix, ensemble=ensemble, labels=labels)
        matrix.fill(np.nan)
        labels.reverse()
        bound.record["labels"].reverse()
        self.assertEqual(bound.labels, ("left", "right", "dark"))
        self.assertFalse(bound.orthogonal)
        self.assertFalse(bound.preserves_antiunitary)
        self.assertFalse(bound.real)
        with self.assertRaises(ValueError):
            bound.matrix.flags.writeable = True
        loaded = reopen(bound, ensemble)
        np.testing.assert_array_equal(loaded.matrix, original)
        np.testing.assert_array_equal(loaded.column(1), original[:, 1])
        np.testing.assert_allclose(loaded.norms, np.linalg.norm(original, axis=0))
        out = np.empty((2, 2), complex)
        self.assertIs(contacts.opening(loaded, out=out), out)
        np.testing.assert_allclose(out, original @ original.conj().T)
        directions = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
        projected = contacts.project(directions, loaded)
        np.testing.assert_allclose(projected, directions.conj().T @ original)
        np.testing.assert_allclose(
            abs(projected) ** 2, [[2, 0.5, 0], [0, 4.5, 0]], atol=1e-15
        )

    def test_coordinate_selection_is_disjoint_and_native(self):
        for ensemble in (
            GSE(num_majoranas=8, dtype="complex64"),
            Poisson(num_majoranas=8, eigvec_ensemble_flag="GSE"),
        ):
            factory = (
                PoissonCompoundEnsemble
                if isinstance(ensemble, Poisson)
                else CompoundEnsemble
            )
            compound = factory(
                ensemble=ensemble, num_open_channels=4, couplings=[1, 1, 2, 2]
            )
            bound = compound.contacts
            self.assertEqual(bound.record["basis_rows"], [0, 4, 1, 5])
            self.assertEqual(bound.record["partners"], [1, 0, 3, 2])
            self.assertTrue(bound.preserves_antiunitary)
            dense = contacts.prepare(bound.matrix, ensemble=ensemble)
            self.assertNotEqual(bound.record, dense.record)
            vectors = np.arange(64, dtype=ensemble.complex_dtype).reshape(8, 8) * (1 + 1j)
            before = vectors.copy()
            selected = vectors[:, 1::2]
            out = np.empty((4, 4), ensemble.complex_dtype)
            for prepared in (bound, dense, reopen(bound, ensemble)):
                self.assertIs(contacts.project(selected, prepared, out=out), out)
                np.testing.assert_array_equal(out, selected.conj().T @ bound.matrix)
                np.testing.assert_array_equal(
                    contacts.opening(prepared), bound.matrix @ bound.matrix.conj().T
                )
                with self.assertRaises(ValueError):
                    contacts.project(selected, prepared, out=vectors[:4, :4])
            np.testing.assert_array_equal(vectors, before)
            with self.assertRaises(ValueError):
                compound.couplings[0] = 0

    def test_symmetry_and_orthogonality_are_independent(self):
        ensemble = GOE(num_majoranas=4)
        mixed = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
        for factors, symmetric in (([1, 1], True), ([1, 2], False)):
            bound = contacts.prepare(mixed * factors, ensemble=ensemble)
            self.assertTrue(bound.orthogonal)
            self.assertFalse(bound.real)
            self.assertEqual(bound.preserves_antiunitary, symmetric)
        real = contacts.prepare([[1, 1], [0, 1]], ensemble=ensemble)
        self.assertFalse(real.orthogonal)
        self.assertTrue(real.preserves_antiunitary)
        gse = GSE(num_majoranas=6)
        broken = contacts.prepare(np.eye(4)[:, :2], ensemble=gse)
        self.assertTrue(broken.orthogonal)
        self.assertFalse(broken.preserves_antiunitary)
        paired = contacts.prepare(np.eye(4), ensemble=gse, partners=[2, 3, 0, 1])
        self.assertTrue(paired.preserves_antiunitary)
        self.assertEqual(reopen(paired, gse).record, paired.record)
        for pairs in ([0, 1, 2, 3], [1, 0, 3, 2], [1, 2, 3, 0], [2, 1]):
            with self.assertRaises(ValueError):
                contacts.prepare(np.eye(4), ensemble=gse, partners=pairs)
        with self.assertRaises(ValueError):
            contacts.prepare(np.diag([1, 1, 1j, 1]), ensemble=gse, partners=[2, 3, 0, 1])

    def test_channel_and_internal_changes_preserve_only_the_correct_observables(self):
        rng = np.random.default_rng(93)
        ensemble = GUE(num_majoranas=6, seed=231)
        h = draw(ensemble.sequence, index=4).matrix
        w = np.array([[1, 0.2j], [1j, 1.2], [0, 1j], [0.5, 0]])
        u = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
        t, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        _, vectors = np.linalg.eigh(h)
        a = contacts.project(vectors, contacts.prepare(w, ensemble=ensemble))
        rotated = contacts.project(vectors, contacts.prepare(w @ u, ensemble=ensemble))
        np.testing.assert_allclose(rotated @ u.conj().T, a, atol=1e-14)
        self.assertGreater(np.max(abs(abs(rotated) ** 2 - abs(a) ** 2)), 0.05)
        probes = np.array([-0.41, 0.32])

        def response(h, w):
            return solves.open_response(
                h, contacts.prepare(w, ensemble=ensemble), energies=probes, delay=True
            )

        base = response(h, w)
        internal = response(t @ h @ t.conj().T, t @ w)
        channel = response(h, w @ u)
        other = response(h, t @ w)
        for field in ("amplitudes", "gram"):
            expected = getattr(base, field)
            np.testing.assert_allclose(
                getattr(internal, field), expected, atol=2e-13, rtol=0
            )
            np.testing.assert_allclose(
                getattr(channel, field), u.conj().T @ expected @ u, atol=2e-13, rtol=0
            )
            self.assertGreater(np.max(abs(getattr(other, field) - expected)), 0.01)

    def test_reject_invalid_input_and_forged_record(self):
        ensemble = GOE(num_majoranas=4, dtype="float32")
        for invalid in (
            np.empty((2, 0)),
            np.ones(3),
            np.ones((3, 1)),
            np.eye(2, dtype=bool),
            [[np.nan], [0]],
            [[1e50], [1]],
            [[1e-55], [0]],
            [["1"], ["2"]],
        ):
            with self.assertRaises(ValueError):
                contacts.prepare(invalid, ensemble=ensemble)
        for bad in (
            dict(unit="E"),
            dict(frame="Fock"),
            dict(labels=("x", "x")),
            dict(labels=("X", " ")),
        ):
            with self.assertRaises(ValueError):
                contacts.prepare(np.eye(2), ensemble=ensemble, **bad)
        bound = CompoundEnsemble(ensemble=ensemble, num_open_channels=2).contacts
        for field, value in (
            ("unit", "E"),
            ("basis", "other"),
            ("basis_rows", [1, 0]),
            ("strengths", [1, 2]),
            ("partners", [1, 0]),
            ("dtype", "O"),
            ("normalized_from", [0.5, 1.0]),
        ):
            with self.assertRaises(ValueError):
                contacts.prepare({**bound.record, field: value}, ensemble=ensemble)
        for invalid in (1j, True, np.inf, 1e42):
            with self.assertRaises((TypeError, ValueError)):
                contacts.validate_multipliers(bound, [invalid])
        contacts.validate_multipliers(bound, [0, -0.5, 1])
        for invalid in ([1 + 1j, 2], True):
            with self.assertRaises(ValueError):
                CompoundEnsemble(
                    ensemble=ensemble, num_open_channels=2, couplings=invalid
                )

    def test_explicit_profile_records_input_and_scaled_strengths(self):
        ensemble = GOE(num_majoranas=6)
        compound = CompoundEnsemble(
            ensemble=ensemble, num_open_channels=2, couplings=[1, 3]
        )
        normalized = contacts.normalize_compound_profile(compound)
        record = normalized.physical_contacts
        self.assertEqual(record["normalized_from"], [1, 3])
        np.testing.assert_allclose(
            record["strengths"], np.sqrt(ensemble.spectral_radius) * np.array([0.5, 1.5])
        )
        np.testing.assert_array_equal(compound.couplings, [1, 3])
        self.assertEqual(reopen(normalized.contacts, ensemble).record, record)
        with self.assertRaises(TypeError):
            contacts.normalize_compound_profile(compound.contacts)

    def test_fixed_haar_frames_moments_and_reserved_stream(self):
        for model, law, fourth in (
            (GOE, "orthogonal", 3 / 24),
            (GUE, "unitary", 2 / 20),
            (GSE, "symplectic", 2 / 20),
        ):
            ensemble = model(num_majoranas=6, seed=18)
            matrix = draw(ensemble.sequence, index=2)
            kwargs = dict(ensemble=ensemble, channels=4, law=law, seed=18)
            frame = contacts.haar(**kwargs)
            np.testing.assert_allclose(
                frame.matrix.conj().T @ frame.matrix, np.eye(4), atol=2e-15
            )
            if law == "symplectic":
                upper, lower = np.split(frame.matrix[:, ::2].conj(), 2)
                np.testing.assert_array_equal(
                    frame.matrix[:, 1::2], np.vstack((-lower, upper))
                )
            self.assertEqual(frame.record["preparation"]["key"][-3:], [0, 0, 5])
            scaled = contacts.haar(**kwargs, strengths=[0, 0, 2, 2])
            self.assertEqual(frame.record["frame"], scaled.record["frame"])
            np.testing.assert_array_equal(scaled.matrix, frame.matrix * [0, 0, 2, 2])
            self.assertNotEqual(
                frame.record["frame"], contacts.haar(**kwargs, stream=1).record["frame"]
            )
            with patch("numpy.random.Generator", side_effect=AssertionError("redraw")):
                self.assertEqual(reopen(scaled, ensemble).record, scaled.record)
            self.assertEqual(
                draw(ensemble.sequence, index=2).fingerprint, matrix.fingerprint
            )
            samples = np.array(
                [
                    abs(contacts.haar(**kwargs, stream=i).matrix[0, 0]) ** 2
                    for i in range(512)
                ]
            )
            self.assertAlmostEqual(samples.mean(), 0.25, delta=0.05)
            self.assertAlmostEqual(np.mean(samples**2), fourth, delta=0.035)
        for bad in (
            dict(channels=3),
            dict(channels=6),
            dict(strengths=[1, 2, 1, 2]),
            dict(law="unknown"),
        ):
            with self.assertRaises(ValueError):
                contacts.haar(**(kwargs | bad))

    def test_syk_orientation_occupations_and_antiunitary_on_matched_coefficients(self):
        for n in (8, 12):
            ensemble = SYK(num_majoranas=n, q=4, is_even_parity=False, seed=231)
            basis = ensemble.majorana_fermion_basis
            d = ensemble.dimension
            j = (
                np.eye(d)
                if n == 8
                else basis.charge_conjugation_unitary[basis.parity_block_slice].toarray()
            )
            np.testing.assert_allclose(
                j @ j.conj(), (1 if n == 8 else -1) * np.eye(d), atol=1e-14
            )
            draw_before = draw(ensemble.sequence, index=3)
            h = draw_before.matrix
            np.testing.assert_allclose(j @ h.conj() @ j.conj().T, h, atol=1e-14)
            strengths = np.repeat(np.arange(1, n // 4 + 1), 2)
            openings = []
            for adapted in (False, True):
                compound = SYKCompoundEnsemble(
                    ensemble=ensemble,
                    num_free_complex_fermions=1,
                    symmetry_preserving_contacts=adapted,
                    couplings=strengths,
                )
                prepared = compound.contacts
                w = prepared.matrix
                np.testing.assert_array_equal(reopen(prepared, ensemble).matrix, w)
                np.testing.assert_allclose(
                    w.conj().T @ w, np.diag(strengths**2), atol=1e-13
                )
                np.testing.assert_allclose(prepared.norms, strengths, atol=1e-13)
                _, vectors = np.linalg.eigh(h)
                before = vectors.copy()
                projected = contacts.project(vectors, prepared)
                np.testing.assert_allclose(projected, vectors.conj().T @ w, atol=1e-14)
                np.testing.assert_array_equal(before, vectors)
                np.testing.assert_allclose(
                    (abs(projected) ** 2).sum(axis=0), strengths**2, atol=1e-13
                )
                self.assertEqual(
                    prepared.record["candidate_occupations"],
                    [1 << bit for bit in range(n // 2)],
                )
                masks = prepared.record["occupations"]
                if adapted and n == 8:
                    self.assertIsNone(masks)
                else:
                    self.assertEqual(
                        [mask.bit_count() for mask in masks],
                        [1, 5] * 3 if adapted else [1] * (n // 2),
                    )
                    for bit in range(n // 2):
                        z = (
                            1j
                            * basis.majorana_fermions[2 * bit]
                            @ basis.majorana_fermions[2 * bit + 1]
                        )[basis.parity_block_slice]
                        signs = np.array([1 - 2 * ((mask >> bit) & 1) for mask in masks])
                        np.testing.assert_allclose(z @ w, w * signs, atol=1e-14)
                opening = contacts.opening(prepared)
                openings.append(opening)
                self.assertEqual(prepared.preserves_antiunitary, adapted)
                self.assertEqual(
                    np.allclose(j @ opening.conj() @ j.conj().T, opening), adapted
                )
                if adapted:
                    jc = np.eye(4) if n == 8 else np.kron(np.eye(3), [[0, -1], [1, 0]])
                    np.testing.assert_allclose(j @ w.conj(), w @ jc, atol=1e-14)
                self.assertEqual(
                    draw(ensemble.sequence, index=3).coefficient_fingerprint,
                    draw_before.coefficient_fingerprint,
                )
            self.assertGreater(np.max(abs(openings[0] - openings[1])), 0.1)

    def test_syk_invalid_parity_and_pairing_stop_before_sampling(self):
        ensemble = SYK(num_majoranas=12, q=4)
        invalid = SYKCompoundEnsemble(ensemble=ensemble, num_free_complex_fermions=1)
        with (
            patch.object(SYK, "eigsys_stream", side_effect=AssertionError("draw")),
            self.assertRaisesRegex(ValueError, "share parity"),
        ):
            next(invalid.partial_widths_stream((1,)))
        with self.assertRaisesRegex(ValueError, "Kramers"):
            SYKCompoundEnsemble(
                ensemble=ensemble, num_open_channels=2, couplings=[1, 1 + 5e-13]
            )
