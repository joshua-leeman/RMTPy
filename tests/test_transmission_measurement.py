from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, contacts, solves
from rmtpy.compounds import CompoundEnsemble, SYKCompoundEnsemble
from rmtpy.draws import draw, matrix_fingerprint
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.families import transmission


def experiment(
    ensemble,
    w,
    *,
    energies=(-0.5, 0, 0.75, 0),
    multipliers=(0, 0.5, -0.5, 1),
    pairs=(),
    columns=(),
    tile=128,
    sequence=None,
):
    return api.plan(
        ensemble,
        "transmission",
        sequence=ensemble.sequence if sequence is None else sequence,
        measurements=dict(
            contacts=w,
            fields=("amplitudes",),
            coordinate="raw",
            energies=energies,
            multipliers=multipliers,
            pairs=pairs,
            columns=columns,
            tile=tile,
        ),
    )


def prescribed(plan, h):
    realization = draw(plan.sequence, index=1)
    matrix = h.astype(realization.matrix.dtype, order="F", copy=True)
    return replace(realization, matrix=matrix, fingerprint=matrix_fingerprint(matrix))


def direct(h, w, m, e):
    b = m * w
    x = np.linalg.solve(e * np.eye(len(h)) - h + 0.5j * b @ b.conj().T, b)
    return np.eye(w.shape[1]) - 1j * b.conj().T @ x


class TransmissionMeasurement(TestCase):
    def test_unique_reactions_preserve_repeated_signed_slots_and_inputs(self):
        ensemble = GUE(num_majoranas=6, seed=231)
        w = np.array(
            [[0.5, 0.3j], [0.375j, 0.625], [-0.5 + 0.25j, 0.25j], [0.125, -0.25 + 0.5j]]
        )
        plan = experiment(
            ensemble, w, pairs=((0, 1, 1, 0), (1, 0, 1, 0)), columns=(0, 1), tile=2
        )
        self.assertEqual(plan.slots, ((0, 0), (1, 1), (0, 1), (1, 0)))
        realization = draw(plan.sequence, index=2)
        h = realization.matrix.copy(order="F")
        work = transmission.workspace(plan)
        with (
            patch.object(solves, "eigensystem", wraps=solves.eigensystem) as system,
            patch.object(solves, "reactions", wraps=solves.reactions) as reactions,
            patch.object(solves, "amplitudes", wraps=solves.amplitudes) as amplitudes,
        ):
            row = transmission.measure(realization, plan=plan, workspace=work)
        self.assertEqual(
            (system.call_count, reactions.call_count, amplitudes.call_count), (1, 2, 9)
        )
        self.assertEqual(work.resolvent.shape, (2, len(h)))
        saved = row.amplitudes.copy()
        transmission.measure(draw(plan.sequence, index=4), plan=plan, workspace=work)
        assert_array_equal(saved, row.amplitudes)
        assert_array_equal(realization.matrix, h)
        self.assertFalse(row.amplitudes.flags.writeable)
        self.assertEqual(row.fingerprint, matrix_fingerprint(h))
        transmission.validate(row, plan)
        assert_array_equal(row.amplitudes[1], row.amplitudes[2])
        assert_array_equal(row.amplitudes[:, 1], row.amplitudes[:, 3])
        for i, m in enumerate(plan.multipliers):
            for j, e in enumerate(plan.energies):
                expected = direct(h, w, m, e)
                assert_allclose(
                    row.amplitudes[i, j],
                    [expected[a, b] for a, b in plan.slots],
                    atol=2e-13,
                )
        realization.matrix[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            transmission.measure(realization, plan=plan)

    def test_all_frames_against_direct_open_equation(self):
        for cls in (GOE, GUE, GSE, BdGC, BdGD):
            for poisson in (False, True):
                settings = dict(num_majoranas=6, seed=231, dtype="complex128")
                ensemble = (
                    Poisson(eigvec_ensemble_flag=cls.initialism, **settings)
                    if poisson
                    else cls(**settings)
                )
                with self.subTest(frame=cls.initialism, poisson=poisson):
                    w = np.array([[1, 0.3j], [0.4 + 0.1j, 0.6], [1j, 0.3], [0, -0.1j]])
                    plan = experiment(
                        ensemble, w, energies=(0.31,), multipliers=(1,), columns=(0, 1)
                    )
                    realization = draw(plan.sequence, index=2, frame=poisson)
                    h = realization.matrix
                    if poisson:
                        _, v = np.linalg.eigh(h)
                        h = (v * realization.levels) @ v.conj().T
                        if cls is GSE:
                            assert_array_equal(
                                realization.levels[::2], realization.levels[1::2]
                            )
                    result = transmission.measure(realization, plan=plan)
                    transmission.validate(result, plan)
                    self.assertEqual(
                        result.frame_fingerprint, realization.frame_fingerprint
                    )
                    expected = direct(h, w, 1, 0.31)
                    assert_allclose(
                        result.amplitudes[0, 0],
                        [expected[a, b] for a, b in plan.slots],
                        atol=1e-12,
                    )

    def test_invoking_selected_row_and_haar_projections(self):
        for cls, law in ((GOE, "orthogonal"), (GUE, "unitary"), (GSE, "symplectic")):
            e = cls(num_majoranas=6, seed=231)
            coordinate = CompoundEnsemble(
                ensemble=e, num_open_channels=2, couplings=[1, 1]
            )
            frame = contacts.haar(
                ensemble=e, channels=2, law=law, seed=5, labels=["alpha", "beta"]
            )
            for contact in (coordinate.contacts, frame):
                plan = experiment(e, contact, energies=(0.47,), multipliers=(0.6,))
                self.assertEqual(plan.contacts.record, contact.record)
                if contact is not frame:
                    self.assertIsNotNone(plan.contacts._rows)
                realization = draw(plan.sequence, index=3)
                expected = direct(realization.matrix, contact.matrix, 0.6, 0.47)
                with patch.object(
                    contacts.Contacts, "matrix", side_effect=AssertionError
                ):
                    result = transmission.measure(realization, plan=plan)
                assert_allclose(result.amplitudes[0, 0], np.diag(expected), atol=1e-13)

    def test_antiunitary_breaking_and_asymmetric_partners(self):
        e = GSE(num_majoranas=6, seed=231)
        for w in (np.eye(4)[:, [0, 1]], np.eye(4)[:, [0, 2]] * [1, 0.2]):
            plan = experiment(e, w, energies=(0.19,), multipliers=(1,))
            self.assertFalse(plan.contacts.preserves_antiunitary)
            realization = draw(plan.sequence, index=2)
            row = transmission.measure(realization, plan=plan)
            assert_allclose(
                row.amplitudes[0, 0],
                direct(realization.matrix, w, 1, 0.19).diagonal(),
                atol=3e-13,
            )

    def test_fixed_syk_canonical_adapted_and_general_frames(self):
        for n in (8, 10, 12):
            e = SYK(num_majoranas=n, q=4, is_even_parity=False, seed=231)
            realization = draw(e.sequence, index=3)
            frames = [np.eye(e.dimension, dtype=complex)[:, :2]]
            frames.append(frames[0].copy())
            frames[-1][2, 0] = 1j
            frames[-1][:, 0] /= np.sqrt(2)
            if n != 10:
                for adapted in (False, True):
                    frames.append(
                        SYKCompoundEnsemble(
                            ensemble=e,
                            num_free_complex_fermions=1,
                            symmetry_preserving_contacts=adapted,
                            couplings=np.ones(n // 2),
                        ).contacts
                    )
            observed = []
            for w in frames:
                plan = experiment(e, w, energies=(0.193,), multipliers=(1,))
                if isinstance(w, contacts.Contacts):
                    self.assertEqual(w.record, plan.contacts.record)
                row = transmission.measure(realization, plan=plan)
                self.assertEqual(
                    row.coefficient_fingerprint, realization.coefficient_fingerprint
                )
                expected = direct(realization.matrix, plan.contacts.matrix, 1, 0.193)
                assert_allclose(row.amplitudes[0, 0], np.diag(expected), atol=2e-12)
                observed.append(row.amplitudes[0, 0, 0])
            self.assertGreater(abs(observed[0] - observed[1]), 1e-5)

    def test_simultaneous_rotation_and_changing_channel_labels(self):
        e = GUE(num_majoranas=6, seed=231)
        h = draw(e.sequence, index=4).matrix
        w = np.array([[1, 0.3j], [0.2j, 0.5], [0.2j, 0], [0, 1]])
        u = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
        t = np.eye(4)[[2, 3, 1, 0]] * np.array([1, 1j, -1j, -1])

        def response(h, w):
            p = experiment(e, w, energies=(0.5,), multipliers=(1,), columns=(0, 1))
            row = transmission.measure(prescribed(p, h), plan=p)
            out = np.empty((2, 2), complex)
            out[tuple(np.asarray(p.slots).T)] = row.amplitudes[0, 0]
            return out

        original = response(h, w)
        rotated = response(h, w @ u)
        assert_allclose(w @ w.conj().T, (w @ u) @ (w @ u).conj().T, atol=1e-14)
        self.assertGreater(abs(rotated - original).max(), 0.01)
        assert_allclose(original, u @ rotated @ u.conj().T, atol=1e-13)
        assert_allclose(original, response(t @ h @ t.conj().T, t @ w), atol=1e-13)

    def test_translated_probes_closed_level_and_failed_dark_solve(self):
        for dtype in ("float32", "float64"):
            e = GOE(num_majoranas=6, seed=231, dtype=dtype)
            gamma = 2.0**-25
            for center in (0.0, 1.0):
                probes = (center - gamma, center, center + gamma, center)
                p = experiment(e, 2.0**-12 * np.eye(4), energies=probes, multipliers=(1,))
                row = transmission.measure(prescribed(p, center * np.eye(4)), plan=p)
                transmission.validate(row, p)
                assert_allclose(row.amplitudes[0, :, 0], [1j, -1, -1j, -1], atol=1e-14)
                self.assertEqual(row.evidence[0, 1, 1], transmission.ROUTES.index("open"))
            p = experiment(e, np.eye(4)[:, :1], energies=(0, 0.25), multipliers=(1,))
            row = transmission.measure(prescribed(p, np.zeros((4, 4))), plan=p)
            transmission.validate(row, p)
            self.assertEqual(
                row.evidence[0, 0, 0], transmission.REASONS.index("singular")
            )
            self.assertTrue(np.isnan(row.amplitudes[0, 0, 0]))
            self.assertTrue(np.isfinite(row.amplitudes[0, 1, 0]))

    def test_finite_scaled_contacts_and_unrepresentable_coordinates(self):
        e = GUE(num_majoranas=6, seed=231)
        for coordinates in ([0.0, 2**53 + 1], [np.uint64(2**53 + 1)], [1 + 1j], [np.inf]):
            with self.assertRaises(ValueError):
                experiment(e, np.eye(4), energies=coordinates)
        for magnitude in (2.0**-540, 2.0**540):
            p = experiment(
                e, magnitude * np.eye(4), energies=(0.5,), multipliers=(1 / magnitude,)
            )
            row = transmission.measure(prescribed(p, np.zeros((4, 4))), plan=p)
            transmission.validate(row, p)
            assert_allclose(row.amplitudes[0, 0], -1j, atol=1e-15)

    def test_malformed_repeated_slot_zero_strength_and_duplicate_column(self):
        e = GUE(num_majoranas=6, seed=231)
        p = experiment(e, np.eye(4))
        row = transmission.measure(draw(p.sequence, index=1), plan=p)
        for i in (0, 2):
            bad = row.amplitudes.copy()
            bad[i] *= -1
            with self.assertRaises(ValueError):
                transmission.validate(replace(row, amplitudes=bad), p)
        for kwargs in (
            dict(columns=(0, 0)),
            dict(pairs=((1, 2, 3, 4),)),
            dict(pairs=((0, 1, 0),)),
        ):
            with self.assertRaises(ValueError):
                experiment(e, np.eye(4), **kwargs)
