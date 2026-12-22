import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from rmtpy import api
from rmtpy.families.states import amplitudes, measure, populations
from rmtpy.solves import eigensystem
from tests.cdo_support import state_plan


class EvolutionPrecision(unittest.TestCase):
    def test_all_native_types_and_mixed_products_against_dense_generator(self):
        for law in ("GOE", "GUE", "GSE", "Poisson"):
            for dtype in ("float32", "float64"):
                for mode in ("native", "mixed"):
                    with self.subTest(law=law, dtype=dtype, mode=mode):
                        plan = state_plan(
                            law,
                            frame="GSE" if law == "Poisson" else None,
                            precision=dtype,
                            evolution=mode,
                        )
                        item = api.draw(plan.sequence, index=3, frame=law == "Poisson")
                        H = item.matrix.copy()
                        solved = eigensystem(H.copy(order="F"), vectors=True)
                        V = solved.vectors
                        if law == "Poisson":
                            basis = V.astype(complex)
                            H = (basis * item.levels) @ basis.conj().T
                        direct = np.stack(
                            [expm(-1j * t * H.astype(complex)) for t in plan.times],
                            axis=-1,
                        )
                        eps = np.finfo(dtype).eps
                        tol = 64 * len(H) * eps
                        assert_allclose(V.conj().T @ V, np.eye(len(H)), atol=tol, rtol=0)
                        product_eps = np.finfo(np.float32).eps if mode == "mixed" else eps
                        budget = (
                            64
                            * len(H)
                            * product_eps
                            * (1 + max(abs(solved.energies)) * max(plan.times))
                        )
                        for label in range(4):
                            row = measure(
                                api.draw(plan.sequence, index=3, frame=law == "Poisson"),
                                plan=replace(plan, initial=label),
                            )
                            self.assertLessEqual(row.residual, tol * max(1, row.scale))
                            assert_array_equal(
                                row.energies,
                                item.levels if law == "Poisson" else solved.energies,
                            )
                            assert_allclose(
                                row.populations,
                                abs(direct[:, label]) ** 2,
                                rtol=0,
                                atol=budget,
                            )
                            assert_array_equal(row.populations[:, 1], np.eye(4)[:, label])
                            assert_allclose(row.norm_error, 0, atol=budget)
                            self.assertTrue((row.populations >= 0).all())
                            self.assertFalse(row.populations.flags.writeable)
                            if plan.generation.multiplicity == 2:
                                partner = (label + 2) % 4
                                assert_allclose(row.leakage, 0, atol=budget**2)
                                assert_array_equal(
                                    row.leakage[[0, 2, 3, 4]],
                                    row.populations[partner, [0, 2, 3, 4]],
                                )

    def test_phase_precision_column_pairing_conjugation_and_tiles(self):
        H = api.draw(state_plan("GUE").sequence, index=5).matrix
        levels, V = np.linalg.eigh(H)
        times = np.array([1, 0, -2, 1.5, 4])
        expected = np.stack([expm(-1j * t * H)[:, 1] for t in times], axis=-1)
        parts = list(amplitudes(levels, V, initial_index=1, times=times, tile=2))
        self.assertEqual([v.shape[1] for _, v in parts], [2, 2, 1])
        self.assertFalse(np.shares_memory(parts[0][1], parts[1][1]))
        assert_allclose(
            np.column_stack([a for _, a in parts]), expected, rtol=0, atol=2e-13
        )
        wrong = V @ (np.exp(-1j * np.outer(levels, times)) * V[1, :, None])
        self.assertGreater(np.max(abs(abs(wrong) ** 2 - abs(expected) ** 2)), 0.01)
        perm = [1, 2, 0, 3]

        def evolve(E, U):
            return populations(E, U, initial_index=1, times=times, tile=3)

        assert_allclose(
            evolve(levels[perm], V[:, perm]), abs(expected) ** 2, atol=2e-13, rtol=0
        )
        self.assertGreater(
            np.max(abs(evolve(levels, V[:, perm]) - abs(expected) ** 2)), 0.01
        )
        times = np.array([1e8])
        single = V.astype(np.complex64)
        exact = single.astype(complex) @ (
            np.exp(-1j * levels * times[0]) * single[1].conj()
        )
        assert_allclose(evolve(levels, single)[:, 0], abs(exact) ** 2, atol=1e-6, rtol=0)

    def test_identity_degenerate_rotation_and_close_levels(self):
        H = api.draw(state_plan().sequence, index=2).matrix
        _, V = np.linalg.eigh(H)
        levels = np.array([0.0, 0.0, 1.0, 1.0])
        times = [0, np.pi, 1e8]

        def evolve(E, U):
            return populations(E, U, initial_index=0, times=times, tile=1)

        rotation = np.kron(np.eye(2), [[1, 1j], [1j, 1]]) / np.sqrt(2)
        assert_allclose(
            evolve(levels, V @ rotation), evolve(levels, V), atol=1e-14, rtol=0
        )
        assert_allclose(evolve(levels, np.eye(4)), np.eye(4)[:, [0, 0, 0]], atol=1e-14)
        shifted = levels.copy()
        shifted[1] += 1e-8
        mixed = np.array(
            [[1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]],
            dtype=float,
        ) / np.sqrt(2)
        transfer = np.sin(0.5 * shifted[1] * np.asarray(times)) ** 2
        expected = np.zeros((4, len(times)))
        expected[0] = 1 - transfer
        expected[1] = transfer
        split = evolve(shifted, mixed)
        assert_allclose(split, expected, atol=1e-14, rtol=0)
        self.assertGreater(np.max(abs(split - evolve(levels, mixed))), 0.2)
        assert_allclose(evolve(shifted, np.eye(4)), evolve(levels, np.eye(4)), atol=1e-14)

    def test_failures_are_not_completed_rows(self):
        plan = state_plan()
        draw = api.draw(plan.sequence, index=1)
        with patch("rmtpy.solves.zheev", return_value=(np.ones(4), draw.matrix, 2)):
            row = measure(draw, plan=plan)
        self.assertFalse(row.valid)
        self.assertEqual(row.status, 2)
        for vectors in (np.zeros((4, 4), complex), np.ones((4, 4), complex)):
            with patch("rmtpy.solves.zheev", return_value=(np.ones(4), vectors, 0)):
                failed = measure(draw, plan=plan)
            self.assertEqual(failed.reason, "evolution")
        self.assertTrue(np.isnan(row.populations).all())
        with self.assertRaises(ValueError):
            measure(replace(draw, fingerprint="1" * 64), plan=plan)
        with patch(
            "rmtpy.families.states.amplitudes",
            return_value=[(slice(0, 2), np.zeros((4, 2)))],
        ):
            row = measure(draw, plan=plan)
        self.assertEqual(row.reason, "evolution")
        self.assertTrue(np.isnan(row.populations).all())
        self.assertTrue(np.isnan(row.energies).all())
