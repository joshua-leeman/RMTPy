import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment

from rmtpy import api, contacts, solves
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.coordinates import distinct_gaps
from rmtpy.ensembles import GSE, GUE, SYK, Poisson
from rmtpy.families import resonances


def measurement(ensemble, w, multipliers=(0, -0.5, 1, 0.5, 1)):
    return api.plan(
        ensemble,
        "resonances",
        sequence=ensemble.sequence,
        measurements=dict(
            fields=("poles",), coordinate="raw", contacts=w, multipliers=multipliers
        ),
    )


def check_poles(actual, expected, *, atol=3e-12):
    rows, cols = linear_sum_assignment(abs(actual[:, None] - expected))
    np.testing.assert_allclose(actual[rows], expected[cols], atol=atol, rtol=0)


class ResonanceSolves(unittest.TestCase):
    def test_visible_trace_against_noncommuting_open_response_and_rotations(self):
        rng = np.random.default_rng(73)
        h = GUE(num_majoranas=6, seed=231).generate_matrix(index=3)
        w = np.array([[1, 1j], [1 + 1j, 1], [0, 1j], [-0.25, 0.5j]])
        effective = h - 0.5j * w @ w.conj().T
        self.assertGreater(
            np.linalg.norm(
                effective @ effective.conj().T - effective.conj().T @ effective
            ),
            1,
        )
        probes = np.array([-1, 0.25, 1.3, 0.25])
        gram = solves.open_response(h, w, energies=probes, delay=True).gram
        unitary = np.linalg.qr(rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))[
            0
        ]
        channels = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
        for matrix, physical in (
            (h, w),
            (unitary.conj().T @ h @ unitary, unitary.conj().T @ w),
            (h, w @ channels),
        ):
            opening = resonances.solve(matrix, physical)
            self.assertTrue(opening.valid)
            self.assertEqual(opening.multiplicity, 1)
            self.assertTrue(opening.visible.all())
            self.assertEqual(opening.poles.dtype, np.complex128)
            check_poles(opening.poles, np.linalg.eigvals(effective))
            np.testing.assert_allclose(opening.poles.sum(), effective.trace(), atol=1e-13)
            np.testing.assert_allclose(opening.widths.sum(), np.vdot(w, w), atol=1e-13)
            np.testing.assert_allclose(
                opening.trace(probes), gram.trace(axis1=1, axis2=2).real, rtol=3e-13
            )
            np.testing.assert_allclose(
                opening.delay(probes, channel_count=2),
                opening.trace(probes) / 2,
                rtol=1e-15,
            )
        changed = resonances.solve(h, unitary @ w)
        self.assertGreater(
            abs(np.sort_complex(changed.poles) - np.sort_complex(opening.poles)).max(),
            1e-2,
        )

    def test_defect_and_discriminant_perturbation(self):
        w = np.ones((2, 1))
        for delta in (0.0, -(2.0**-20), 2.0**-20):
            a = 0.5 + delta
            h = np.diag([-a, a])
            opening = resonances.solve(h, w)
            self.assertTrue(opening.valid)
            self.assertEqual(len(opening.poles), 2)
            np.testing.assert_allclose(
                (opening.poles + 0.5j) ** 2, delta * (1 + delta), atol=5e-16
            )
            if not delta:
                nilpotent = h - 0.5j * (w @ w.T - np.eye(2))
                np.testing.assert_array_equal(nilpotent @ nilpotent, np.zeros((2, 2)))
                self.assertEqual(np.linalg.matrix_rank(nilpotent), 1)
                self.assertEqual(opening.multiplicity, 0)
                self.assertEqual(len(np.unique(opening.root_groups)), 1)
                self.assertLess(opening.evidence[:, 6].max(), 1e-6)
                self.assertEqual(len(opening.gaps()), 0)
                probes = np.arange(-1, 1.1, 0.5)
                np.testing.assert_allclose(
                    opening.trace(probes), 2 / (probes**2 + 0.25), atol=1e-13, rtol=0
                )
            else:
                self.assertEqual(len(np.unique(opening.root_groups)), 2)
                self.assertEqual(len(opening.gaps()), int(delta > 0))
                self.assertEqual(opening.multiplicity, 1)
        previous = resonances.solve([[0, 0.25], [0.25, 0]], [[1], [0]])
        np.testing.assert_allclose((previous.poles + 0.25j) ** 2, 0, atol=1e-16)
        self.assertEqual(len(previous.gaps()), 0)
        self.assertEqual(previous.multiplicity, 0)

    def test_dark_singular_equation_visible_limit_and_area(self):
        h = np.diag([0.0, 2.0])
        w = np.array([[1.0], [0.0]])
        opening = resonances.solve(h, w)
        np.testing.assert_array_equal(opening.poles, [-0.5j, 2])
        np.testing.assert_array_equal(opening.visible, [True, False])
        grid = np.array([-1.0, 0.0, 1.8, 2.25])
        direct = solves.open_response(h, w, energies=grid, delay=True)
        np.testing.assert_allclose(opening.trace(grid), direct.gram[:, 0, 0].real)
        with self.assertRaises(solves.ResponseError):
            solves.open_response(h, w, energies=[2.0], delay=True)
        self.assertAlmostEqual(opening.trace([2.0])[0], 4 / 17)
        for channels in (1, 2):
            area, _ = quad(
                lambda x, n=channels: opening.delay([x], channel_count=n)[0],
                -np.inf,
                np.inf,
            )
            self.assertAlmostEqual(area, 2 * np.pi / channels, places=12)
        all_dark = resonances.solve(h, w, multiplier=0)
        np.testing.assert_array_equal(all_dark.trace([0.0, 2.0]), [0.0, 0.0])

    def test_near_pole_precision_and_range(self):
        for amplitude in (2.0**-12, 2.0**-300):
            width = amplitude**2
            for center in [0.0, 1.0] if amplitude == 2.0**-12 else [0.0]:
                half = np.array([-1, 0, 1, 1]) * width / 2
                h = np.eye(4, dtype=np.float32) * center
                w = np.eye(4) * amplitude
                opening = resonances.solve(h, w)
                visible = opening.delay(center + half, channel_count=4)
                np.testing.assert_allclose(
                    visible * width, [2.0, 4.0, 2.0, 2.0], rtol=1e-14
                )
                direct = solves.open_response(h, w, energies=center + half, delay=True)
                np.testing.assert_allclose(visible, direct.gram[:, 0, 0].real, rtol=1e-14)
        for m in (2.0**-600, 2.0**600):
            self.assertEqual(
                resonances.solve(np.eye(2), np.eye(2), multiplier=m).reason, "range"
            )

    def test_split_mixed_and_equal_centers_unequal_widths(self):
        for centers, widths, gaps, g in (
            ([-1.8, -1.8, 2.4, 2.4], [1, 1, 2, 2], [4.2], 2),
            ([-1.8, -1.8, 2.4, 2.4], [1, 3, 2, 4], [4.2], 1),
            ([-1.8, -1.2, 2.4, 2.4], [1, 3, 2, 2], [0.6, 3.6], 0),
            ([-1.8, -1.2, 2.4, 3.0], [1, 3, 2, 2], [0.6, 3.6, 0.6], 1),
        ):
            result = resonances.solve(np.diag(centers), np.diag(np.sqrt(widths)))
            self.assertEqual(result.multiplicity, g)
            np.testing.assert_allclose(result.gaps(), gaps)
            np.testing.assert_allclose(
                result.gaps(result.poles.real * 2 + 1), np.array(gaps) * 2
            )
            self.assertEqual(len(result.widths), 4)
        split = np.nextafter(1.0, 2.0)
        tiny = resonances.solve(np.diag([1.0, split]), np.eye(2))
        np.testing.assert_array_equal(tiny.gaps(), [split - 1])

    def test_no_bridge_across_uncertain_center(self):
        h = np.diag([-4.0, -2.0, 1.0, 1.0, 3.0, 7.0])
        h[2, 3] = h[3, 2] = 2.0**-50
        result = resonances.solve(h, np.eye(6))
        self.assertEqual(result.multiplicity, 0)
        np.testing.assert_array_equal(
            result.groups == 0, [False, False, True, True, False, False]
        )
        np.testing.assert_array_equal(result.evidence[:, 15], [1, -1, -1, -1, 1, 0])
        np.testing.assert_allclose(result.gaps(), [2.0, 4.0])
        with self.assertRaises(ValueError):
            distinct_gaps([1, 2, 3], groups=[1, 0, 1])

    def test_status_shape_precision_nonfinite_and_corruption(self):
        h, w = np.diag([0.0, 1.0]), np.eye(2)
        roots = np.array([-0.5j, 1 - 0.5j])
        basis = np.eye(2, dtype=complex)
        for response, reason in (
            ((roots, None, None, 17), "solver_status"),
            ((roots, basis, basis, None), "missing_status"),
            ((roots[:1], basis, basis, 0), "shape"),
            ((roots.astype(np.complex64), basis, basis, 0), "precision"),
            ((roots * np.nan, basis, basis, 0), "nonfinite"),
            ((roots, basis, basis[::-1], 0), "residual"),
            ((roots.conj(), basis, basis, 0), "passivity"),
            ((roots,), "shape"),
        ):
            with (
                self.subTest(reason=reason),
                patch.object(resonances, "zgeev", return_value=response),
            ):
                failed = resonances.solve(h, w)
                self.assertEqual(failed.reason, reason)
                self.assertTrue(np.isnan(failed.poles).all())
                self.assertTrue(np.isnan(failed.trace([0.0])).all())
        for matrix, columns in ((h, []), (h + 1j, w), (h * np.nan, w), (h, w * np.nan)):
            with self.assertRaises(ValueError):
                resonances.solve(matrix, columns)

    def test_centers_must_remain_in_the_closed_numerical_range(self):
        h = GUE(num_majoranas=6, seed=231).generate_matrix(index=1)
        w = np.eye(4)[:, :2]
        scale = 2.0**-300
        weak = resonances.solve(h, w, multiplier=scale)
        np.testing.assert_allclose(weak.widths.sum() / scale**2, 2.0, rtol=1e-14)
        roots = np.arange(4, dtype=complex) * 1e30 - 0.5j * 1e60
        basis = np.eye(4, dtype=complex)
        with patch.object(resonances, "zgeev", return_value=(roots, basis, basis, 0)):
            result = resonances.solve(h, w, multiplier=1e30)
        self.assertEqual(result.reason, "center_range")
        self.assertFalse(result.valid)

    def test_near_real_noise_is_retained_separately(self):
        h = np.array([[1.0, 0.5], [0.5, 1.0]])
        w = np.zeros((2, 1))
        zgeev = resonances.zgeev

        def noisy(matrix, **kwargs):
            z, u, v, info = zgeev(matrix, **kwargs)
            z.imag[0] = np.finfo(float).eps
            return z, u, v, info

        with patch.object(resonances, "zgeev", side_effect=noisy):
            result = resonances.solve(h, w)
        self.assertTrue(result.valid)
        self.assertGreater(result.poles.imag.max(), 0)
        np.testing.assert_array_equal(result.widths, [0, 0])
        np.testing.assert_array_equal(result.trace([0.0]), [0])

    def test_indexed_openings_projection_and_physical_orientation(self):
        for precision in ("float32", "float64"):
            for model in (GSE, Poisson):
                kwargs = {"eigvec_ensemble_flag": "GSE"} if model == Poisson else {}
                e = model(num_majoranas=8, seed=231, dtype=precision, **kwargs)
                compound = (
                    PoissonCompoundEnsemble if model == Poisson else CompoundEnsemble
                )
                prepared = compound(
                    ensemble=e, num_open_channels=4, couplings=[1, 1, 2, 2]
                ).contacts
                bound = measurement(e, prepared)
                draw = api.draw(e.sequence, index=7, frame=model == Poisson)
                before = draw.matrix.copy()
                with patch.object(
                    contacts.Contacts,
                    "matrix",
                    new_callable=unittest.mock.PropertyMock,
                    side_effect=AssertionError,
                ):
                    row = resonances.measure(draw, plan=bound)
                resonances.validate(row, bound)
                np.testing.assert_array_equal(before, draw.matrix)
                self.assertEqual(row.fingerprint, draw.fingerprint)
                self.assertEqual(row.frame_fingerprint, draw.frame_fingerprint)
                h = before.astype(complex)
                if model == Poisson:
                    _, v = np.linalg.eigh(h)
                    h = (v * draw.levels) @ v.conj().T
                for i, m in enumerate(bound.multipliers):
                    result = resonances.opening(row, i)
                    self.assertEqual(result.multiplicity, 2)
                    B = m * prepared.matrix.astype(complex)
                    check_poles(
                        result.poles, np.linalg.eigvals(h - 0.5j * B @ B.conj().T)
                    )
                np.testing.assert_array_equal(row.poles[2], row.poles[4])
                np.testing.assert_array_equal(row.poles[1], row.poles[3])
                np.testing.assert_array_equal(
                    resonances.opening(row, 0).widths, np.zeros(len(h))
                )
                haar = contacts.haar(ensemble=e, law="symplectic", channels=4, seed=27)
                row = resonances.measure(draw, plan=measurement(e, haar, (1.0,)))
                self.assertEqual(resonances.opening(row, 0).multiplicity, 2)
                broken = measurement(e, np.eye(8)[:, :4], (1.0,))
                split = resonances.opening(resonances.measure(draw, plan=broken), 0)
                self.assertEqual(
                    split.structure, resonances.Structure.COMPLEMENTARY_CONTACTS
                )
                self.assertEqual(len(split.gaps()), 3)
                self.assertEqual(len(np.unique(split.root_groups)), 8)
                self.assertEqual(split.multiplicity, 1)
                broken = measurement(e, np.eye(8)[:, :4] * [1, 0.5, 0.25, 0.75], (1.0,))
                self.assertEqual(
                    resonances.opening(
                        resonances.measure(draw, plan=broken), 0
                    ).multiplicity,
                    1,
                )

    def test_syk_actual_charge_conjugation_vs_canonical_contacts(self):
        for precision in ("float32", "float64"):
            e = SYK(
                num_majoranas=12, q=4, is_even_parity=False, seed=231, dtype=precision
            )
            draw = api.draw(e.sequence, index=3)
            basis = e.majorana_fermion_basis
            J = basis.charge_conjugation_unitary[basis.parity_block_slice].toarray()
            np.testing.assert_allclose(J @ J.conj(), -np.eye(e.dimension))
            np.testing.assert_allclose(J @ draw.matrix.conj() @ J.conj().T, draw.matrix)
            for preserve in (False, True):
                compound = SYKCompoundEnsemble(
                    ensemble=e,
                    num_free_complex_fermions=1,
                    symmetry_preserving_contacts=preserve,
                    couplings=[1, 1, 2, 2, 3, 3],
                )
                plan = measurement(e, compound, (0.0, 0.25))
                row = resonances.measure(draw, plan=plan)
                resonances.validate(row, plan)
                self.assertEqual(
                    row.coefficient_fingerprint, draw.coefficient_fingerprint
                )
                self.assertEqual(resonances.opening(row, 0).multiplicity, 2)
                opening = resonances.opening(row, 1)
                self.assertEqual(opening.multiplicity, 2 if preserve else 1)
                W = 0.25 * compound.contacts.matrix.astype(complex)
                loss = W @ W.conj().T
                self.assertEqual(
                    np.allclose(J @ loss.conj() @ J.conj().T, loss), preserve
                )
                check_poles(opening.poles, np.linalg.eigvals(draw.matrix - 0.5j * loss))

    def test_failed_setting_preserves_siblings_and_identity(self):
        e = GUE(num_majoranas=6, seed=231)
        plan = measurement(e, np.eye(4)[:, :2], (0.0, 1.0, -0.5))
        draw = api.draw(e.sequence, index=21)
        original = draw.matrix.copy()
        zgeev = resonances.zgeev

        def failure(matrix, **kwargs):
            if matrix[0, 0].imag == -0.5:
                matrix.fill(33j)
                return np.full(len(matrix), 33j), None, None, 7
            return zgeev(matrix, **kwargs)

        with patch.object(resonances, "zgeev", side_effect=failure):
            row = resonances.measure(draw, plan=plan)
        resonances.validate(row, plan)
        self.assertEqual(
            (row.index, row.fingerprint, row.status, row.reason),
            (21, draw.fingerprint, 7, "failed_opening"),
        )
        self.assertTrue(resonances.opening(row, 0).valid)
        self.assertEqual(resonances.opening(row, 1).reason, "solver_status")
        np.testing.assert_array_equal(draw.matrix, original)
        self.assertTrue(resonances.opening(row, 2).valid)
        np.testing.assert_array_equal(
            row.poles[2], resonances.solve(original, plan.contacts, multiplier=-0.5).poles
        )
        with self.assertRaises(ValueError):
            row.evidence.flags.writeable = True
        for column in range(len(resonances.EVIDENCE)):
            evidence = row.evidence.copy()
            evidence[0, 0, column] += 1
            with self.subTest(column=column), self.assertRaises(ValueError):
                resonances.validate(replace(row, evidence=evidence), plan)
        corrupt = row.poles.copy()
        corrupt[1, 0] = 33j
        with self.assertRaises(ValueError):
            resonances.validate(replace(row, poles=corrupt), plan)
        draw.matrix[0, 0] += 1
        with self.assertRaises(ValueError):
            resonances.measure(draw, plan=plan)

    def test_held_out_scale_after_neighboring_refinements(self):
        from rmtpy.simulations.resonance_statistics.weisskopf_reference import (
            WeisskopfReference,
        )
        from rmtpy.simulations.transmission_coefficients import predict_transmission

        for model in (GUE, GSE):
            with self.subTest(ensemble=model.__name__):
                ensemble = model(num_majoranas=6, seed=231)
                compound = CompoundEnsemble(
                    ensemble=ensemble, num_open_channels=2, couplings=[0.5, 0.5]
                )
                scale = WeisskopfReference.compute(
                    compound, initial_energies=np.linspace(-6, 6, 11), rtol=1.0e-4
                )
                nodes = scale.theory_energies
                probes = nodes[:-1] + 0.37 * np.diff(nodes)
                self.assertFalse(np.intersect1d(probes, nodes).size)
                fresh = predict_transmission(
                    compound=compound, energies=probes, reduce_sectors=False
                )
                expected = fresh.transmission_coefficients.sum(axis=0) / (2 * np.pi)
                np.testing.assert_allclose(
                    scale.interpolator()(probes),
                    expected,
                    rtol=scale.interpolation_rtol,
                    atol=scale.interpolation_floor
                    * scale.theory_weisskopf_estimate.max(),
                )
