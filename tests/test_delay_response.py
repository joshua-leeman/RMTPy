import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from rmtpy import api, contacts, delay_limits, solves
from rmtpy.ensembles import GUE, Poisson
from rmtpy.families import delays, resonances


def fixed(H, W, energies, **options):
    return api.plan(
        np.asarray(H),
        "delays",
        sequence=api.Sequence(0),
        measurements=dict(
            coordinate="raw",
            fields=("packed",),
            contacts=W,
            multipliers=options.pop("multipliers", [1.0]),
            energies=energies,
            **options,
        ),
    )


def measure(plan, workspace=None):
    draw = api.draw(plan.sequence, index=1)
    row = delays.measure(draw, plan=plan, workspace=workspace)
    delays.validate(row, plan)
    return row


class DelayResponseTests(unittest.TestCase):
    def setUp(self):
        self.H = np.diag(np.arange(4.0))
        self.W = np.array([[0.75, 1.25], [0.75, -1.25], [0.0, 0.0], [0.0, 0.0]])
        self.grid = np.array([-1e-4, -1e-9, 0.0, 1e-9, 1e-4])

    def test_complex_packing_order_and_round_trip(self):
        Q = np.array([[1, 2 + 3j, 4 + 5j], [2 - 3j, 6, 7 + 8j], [4 - 5j, 7 - 8j, 9]])
        expected = [1, 6, 9, 2, 3, 4, 5, 7, 8]
        np.testing.assert_array_equal(delays.pack(Q), expected)
        batch = np.stack([Q, Q.T])[None, ...]
        packed = delays.pack(batch)
        np.testing.assert_array_equal(delays.unpack(packed), batch)
        self.assertFalse(np.shares_memory(packed, batch))
        with self.assertRaises(ValueError):
            delays.pack(Q + 1j * np.eye(3))
        for invalid in (np.ones(5), np.ones(4, complex), np.empty(0)):
            with self.assertRaises(ValueError):
                delays.unpack(invalid)

    def test_bright_pointwise_recovery_preassembly_and_trace(self):
        for d in (4, 9):
            H = np.diag(np.arange(d, dtype=float))
            W = np.pad(self.W, ((0, d - 4), (0, 0)))
            row = measure(fixed(H, W, self.grid, tile=2))
            Q = delays.unpack(row.packed[0])
            direct = solves.open_response(H, W, energies=self.grid, delay=True)
            np.testing.assert_allclose(Q, direct.gram, atol=2e-12, rtol=0)
            center = row.evidence[0, 2]
            self.assertEqual(delays.REASONS[int(center[2])], "closed_pole")
            self.assertEqual(
                delays.ROUTES[int(center[1])], "open" if d == 4 else "bordered"
            )
            self.assertTrue(np.isfinite(row.evidence[0, [0, 1, 3, 4], 5]).all())
            np.testing.assert_allclose(
                np.linalg.eigvalsh(Q[2]), np.array([288.0, 800.0]) / 353, atol=1e-13
            )
            poles = resonances.solve(H, W)
            self.assertEqual(np.count_nonzero(poles.visible), 2)
            np.testing.assert_allclose(
                Q.trace(axis1=-2, axis2=-1), poles.trace(self.grid), rtol=1e-12
            )

    def test_repeated_requests_tile_reuse_and_corruption(self):
        energies = [0.75, 0.0, -0.5, 0.75]
        plan = fixed(self.H, self.W, energies, tile=2, multipliers=[0.5, 1.0, -0.5, 0.0])
        work = delays.workspace(plan)
        with (
            patch.object(solves, "eigensystem", wraps=solves.eigensystem) as factor,
            patch.object(contacts, "project", wraps=contacts.project) as project,
            patch.object(solves, "reactions", wraps=solves.reactions) as reactions,
            patch.object(solves, "wigner_smith", wraps=solves.wigner_smith) as responses,
        ):
            row = measure(plan, work)
        self.assertEqual(
            (
                factor.call_count,
                project.call_count,
                reactions.call_count,
                responses.call_count,
            ),
            (1, 1, 2, 9),
        )
        self.assertEqual(work.resolvent.shape, (2, 4))
        work.resolvent.fill(np.nan)
        work.identity.fill(np.nan)
        np.testing.assert_array_equal(row.packed[0], row.packed[2])
        np.testing.assert_array_equal(row.evidence[:, 0], row.evidence[:, -1])
        np.testing.assert_array_equal(row.packed[3, [0, 2, 3]], 0)
        self.assertTrue(np.isnan(row.packed[3, 1]).all())
        for field, slot, value in (
            ("packed", (0, 0, 0), -1),
            ("packed", (0, 0, 1), np.nan),
            ("packed", (0, 0, 2), 3),
            ("packed", (1, 2, 2), 1e12),
            ("packed", (3, 1, 0), 0),
            ("evidence", (1, 1, 3), 0.5),
            ("evidence", (1, 0, 5), 1),
            ("evidence", (1, 0, 17), 3),
            ("evidence", (1, 0, 23), 0),
        ):
            data = getattr(row, field).copy()
            data[slot] = value
            with self.subTest(field=field, slot=slot), self.assertRaises(ValueError):
                delays.validate(replace(row, **{field: data}), plan)

    def test_ill_conditioned_full_solve_does_not_overwrite_reduced(self):
        d = 2.0**-48
        H = np.diag([-1.0, -d, d, 2.0])
        W = np.array([[1.0], [1j], [-1.0], [0.0]])
        direct = measure(fixed(H, W, [0.0], route="open"))
        self.assertTrue(np.isnan(direct.packed.item()))
        self.assertIn(
            delays.REASONS[int(direct.evidence[0, 0, 0])],
            ("conditioning", "cancellation", "singular", "residual"),
        )
        channel = measure(fixed(H, W, [0.0]))
        self.assertAlmostEqual(
            channel.packed.item() / ((1 + 2 / d**2) / 1.25), 1, places=13
        )

    def test_dark_weak_and_mixed_contacts_in_complex_frame(self):
        v = np.array([2, -5, 0, 0])
        u = np.array([5, 2, 0, 0])
        frame = (
            np.array([[1, 1, 1, 1], [1, 1j, -1, -1j], [1, -1, 1, -1], [1, -1j, -1, 1j]])
            / 2
        )
        H = frame @ (np.outer(v, v) + np.diag([0, 0, 3, 17])) @ frame.conj().T
        grid = np.array([-0.25, -(2.0**-34), 0, 2.0**-57, 0.25, 0])
        for scale, route in ((2.0**-80, "auto"), (2.0**60, "open")):
            for weak, bright in ((0, 1), (2.0**-37, 0), (-(2.0**-29), 1)):
                W = frame @ (1j * weak * u + bright * v) * np.sqrt(scale)
                plan = fixed(
                    H * scale,
                    W[:, None],
                    grid * scale,
                    multipliers=[-0.5, 0.5],
                    route=route,
                    tile=2,
                )
                row = measure(plan)
                a, b = 29 * (weak / 2) ** 2, 29 * (bright / 2) ** 2
                for j, z in enumerate(grid):
                    if not weak and not z:
                        self.assertEqual(
                            row.evidence[0, j, 0], delays.REASONS.index("singular")
                        )
                        self.assertTrue(np.isnan(row.packed[:, j]).all())
                        continue
                    gap = z - 29
                    q = (a * gap**2 + b * z**2) / (
                        (gap * z) ** 2 + ((a * gap + b * z) / 2) ** 2
                    )
                    np.testing.assert_allclose(
                        row.packed[:, j] * scale, q, rtol=1e-11, atol=0
                    )

    def test_original_matrix_recovery_keeps_both_equations(self):
        v = np.array([1.0, 3.0])
        H = np.outer(v, v)
        w = v + 2.0**-27 * np.array([3.0, -1.0])
        center = 2.0**30
        plan = fixed(H + center * np.eye(2), w[:, None], [center])
        row = measure(plan)
        self.assertEqual(row.packed.item(), 4 * 2.0**54 / 10)
        evidence = row.evidence
        self.assertEqual(delays.equation_names(evidence), delays.EQUATIONS)
        self.assertEqual(evidence[0, 0, 4], 2)
        self.assertEqual(evidence[0, 0, 15], delays.EQUATIONS.index("internal"))
        self.assertEqual(evidence[0, 0, 20], delays.EQUATIONS.index("exact_internal"))
        for index, value in (
            (1, 1),
            (15, 0),
            (18, 1),
            (21, 1),
            (22, 1),
            (23, -1),
            (24, 1),
        ):
            invalid = evidence.copy()
            invalid[0, 0, index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                delays.validate(replace(row, evidence=invalid), plan)

    def test_generated_single_precision_and_prescribed_levels(self):
        for ensemble in (
            GUE(num_majoranas=6, seed=231, dtype=np.dtype("complex64")),
            Poisson(num_majoranas=6, seed=231, eigvec_ensemble_flag="GSE"),
        ):
            prescribed = isinstance(ensemble, Poisson)
            W = np.eye(4, dtype=np.float32)
            draw = api.draw(ensemble.sequence, index=1, frame=prescribed)
            H = draw.matrix.astype(complex)
            if prescribed:
                frame = solves.eigensystem(draw.matrix.copy(order="F"), vectors=True)
                H = (frame.vectors * draw.levels) @ frame.vectors.conj().T
            z = float(draw.levels[0] if prescribed else np.linalg.eigvalsh(H)[0])
            plan = api.plan(
                ensemble,
                "delays",
                sequence=ensemble.sequence,
                measurements=dict(
                    fields=["packed"],
                    coordinate="raw",
                    contacts=W,
                    multipliers=[1.0],
                    energies=[z],
                ),
            )
            with patch.object(
                solves, "open_response", wraps=solves.open_response
            ) as direct:
                row = delays.measure(draw, plan=plan)
            delays.validate(row, plan)
            self.assertEqual(direct.call_count, 0 if prescribed else 1)
            if prescribed:
                np.testing.assert_array_equal(row.energies, draw.levels)
            X = np.linalg.solve((z + 0.5j) * W.astype(complex) - H, W)
            np.testing.assert_allclose(
                delays.unpack(row.packed[0, 0]), X.conj().T @ X, atol=1e-12
            )

    def test_unresolved_conditioning_keeps_neighbors(self):
        v = np.array([1.0, 3.0])
        H = np.diag(np.arange(17.0))
        H[:2, :2] = np.outer(v, v)
        w = np.pad(v + 2.0**-25 * np.array([3.0, -1.0]), (0, 15))
        row = measure(fixed(H, w[:, None], [-0.25, 0, 0.25]))
        np.testing.assert_array_equal(
            np.isfinite(row.packed[0, :, 0]), [True, False, True]
        )
        self.assertIn(
            delays.REASONS[int(row.evidence[0, 1, 0])], ("conditioning", "singular")
        )

    def test_shifted_repeated_scalar_line(self):
        width = 2.0**-24
        W = np.sqrt(width) * np.eye(4)
        for center in (0.0, 1.0):
            H = center * np.eye(4)
            energies = center + width * np.array([-0.5, 0.0, 0.5, 0.5])
            for route in ("auto", "open"):
                row = measure(fixed(H, W, energies, route=route))
                np.testing.assert_array_equal(energies, row.evidence[0, :, 3])
                expected = np.array([2, 4, 2, 2])[:, None, None] * np.eye(4) / width
                np.testing.assert_array_equal(delays.unpack(row.packed[0]), expected)

    def test_extreme_multiplier_tiles_do_not_mutate_shared_reactions(self):
        W = np.eye(4, 2)
        energies = [0.5, 0.25, 0.75]
        baseline = measure(fixed(self.H, W, energies, tile=2))
        for exponent in (510, -510, 600, -600):
            m = 2.0**exponent
            row = measure(fixed(self.H, W, energies, tile=2, multipliers=[m, 1.0]))
            np.testing.assert_array_equal(baseline.packed[0], row.packed[1])
            np.testing.assert_array_equal(baseline.evidence[0], row.evidence[1])
            if abs(exponent) == 510:
                expected = 2.0**-1018
                np.testing.assert_allclose(
                    row.packed[0, 0, :2], expected, atol=0, rtol=1e-14
                )
            else:
                self.assertTrue(np.isnan(row.packed[0]).all())
                np.testing.assert_array_equal(
                    row.evidence[0, :, 0], delays.REASONS.index("range")
                )

    def test_negative_channel_modes_trigger_recovery_or_gap(self):
        plan = fixed(self.H, self.W, [0.5])
        original = solves.reactions

        def corrupt(*args, **kwargs):
            pair = original(*args, **kwargs)
            pair.K2[:] *= -1
            return pair

        with patch.object(solves, "reactions", side_effect=corrupt):
            recovered = measure(plan)
            self.assertEqual(
                delays.REASONS[int(recovered.evidence[0, 0, 2])], "negative_mode"
            )
            self.assertEqual(recovered.evidence[0, 0, 4], 3)
            with patch.object(
                solves,
                "pole_response",
                side_effect=np.linalg.LinAlgError("recovery failed"),
            ):
                failed = measure(plan)
        self.assertTrue(np.isnan(failed.packed).all())
        self.assertNotEqual(failed.evidence[0, 0, 0], 0)
        np.testing.assert_allclose(recovered.packed, measure(plan).packed, atol=1e-14)

    def test_domain(self):
        for grid in ([0.5j], [np.nan], [2**53 + 1], [], [[0]]):
            with self.assertRaises(ValueError):
                fixed(self.H, self.W, grid)
        for extra in ({"loss": 0.1}, {"profile": "varying"}):
            with self.assertRaises(ValueError):
                fixed(self.H, self.W, [0.0], **extra)

    def test_dark_failure_and_independent_sides(self):
        H = np.diag([0.0, 1.0])
        W = np.array([[0.0], [1.0]])
        steps = [1e-2, 1e-4, 1e-6, 1e-8]
        for route in ("open", "auto"):
            row = measure(fixed(H, W, [-0.01, 0.0, 0.01], route=route))
            np.testing.assert_array_equal(row.evidence[0, :, 0] == 0, [True, False, True])
            self.assertTrue(np.isnan(row.packed[0, 1]).all())
            self.assertEqual(delays.REASONS[int(row.evidence[0, 1, 0])], "singular")
            self.assertEqual(row.evidence[0, 1, 17], 1)
            invalid = row.evidence.copy()
            invalid[0, 1, 17] = 0
            with self.assertRaises(ValueError):
                delays.validate(
                    replace(row, evidence=invalid),
                    fixed(H, W, [-0.01, 0.0, 0.01], route=route),
                )
        result = delay_limits.dark_limit(H, W, energy=0.0, steps=steps)
        self.assertTrue(result["verified"])
        self.assertEqual(result["limit"], 0.8)
        x = result["offsets"]
        np.testing.assert_array_equal(x, np.outer(steps, [-1, 1]))
        np.testing.assert_allclose(
            result["sides"], 1 / ((x - 1) ** 2 + 0.25), atol=0, rtol=1e-14
        )
        for offsets, sides, reason in (
            (x[:, 1], result["sides"][:, 1], "one_sided"),
            (x, np.sign(x), "disagreement"),
            (x, 1 / x**2, "divergence"),
            (x, np.ones_like(x), "inconclusive"),
        ):
            self.assertEqual(delay_limits.verdict(offsets, sides, candidate=0.8), reason)
        unsupported = delay_limits.dark_limit(H, np.ones_like(W), energy=0.0, steps=steps)
        self.assertFalse(unsupported["verified"])
        self.assertTrue(np.isnan(unsupported["limit"]))
        collapsed = delay_limits.dark_limit(H, W, energy=0.0, steps=[1e-4, 1e-6, 1e-18])
        self.assertFalse(collapsed["verified"])
        self.assertEqual(delay_limits.REASONS[int(collapsed["reason"])], "side_solve")

    def test_common_shift_keeps_relative_levels_and_physical_probe_slots(self):
        for origin in (2.0**20, 2.0**35, 2.0**50, -(2.0**50)):
            H = np.array([[origin, 1.0], [1.0, origin + 1.0]])
            W = np.eye(2)
            grid = [origin, 0.01, origin + 0.5, origin, 0.01]
            direct = measure(fixed(H, W, grid, route="open"))
            shifted = measure(fixed(H, W, grid, tile=2))
            np.testing.assert_array_equal(shifted.evidence[0, :, 3], grid)
            np.testing.assert_array_equal(shifted.evidence[0, :, 1], [1, 3, 1, 1, 3])
            self.assertEqual(shifted.evidence[0, 1, 2], delays.REASONS.index("range"))
            np.testing.assert_allclose(
                shifted.packed, direct.packed, rtol=1e-13, atol=1e-14
            )
            np.testing.assert_array_equal(shifted.packed[:, 1], direct.packed[:, 1])
            self.assertAlmostEqual(shifted.packed[0, 0, 0], 36 / 29, places=13)
            self.assertAlmostEqual(shifted.packed[0, 2, 1], 2 / 3, places=13)

    def test_scaled_packed_positive_semidefinite_validation(self):
        plan = fixed(self.H, np.eye(4, 3), [0.5])
        row = measure(plan)
        vector = np.array([1.0, 1j, 0.6 + 0.8j])
        gram = np.outer(vector, vector.conj())
        indefinite = 1.75 * np.eye(3) - 0.75
        with (
            patch.object(delays, "unpack", side_effect=AssertionError),
            patch.object(np.linalg, "eigh", side_effect=AssertionError),
            patch.object(np.linalg, "eigvalsh", side_effect=AssertionError),
        ):
            for factor in (2.0**-1000, 1.0, 2.0**1000):
                packed = delays.pack(factor * gram)[None, None, :]
                dependent = replace(row, packed=packed)
                delays.validate(dependent, plan)
                np.testing.assert_array_equal(dependent.packed, packed)
                corrupted = delays.pack(factor * indefinite)[None, None, :]
                with self.assertRaisesRegex(ValueError, "positive Gram"):
                    delays.validate(replace(row, packed=corrupted), plan)
