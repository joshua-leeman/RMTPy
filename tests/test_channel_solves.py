import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg.lapack import get_lapack_funcs

from rmtpy import contacts, solves
from rmtpy.ensembles import GUE


def dense(H, B, z):
    operator = z * np.eye(len(H)) - H + 0.5j * B @ B.conj().T
    X = np.linalg.solve(operator, B)
    return np.eye(B.shape[1]) - 1j * B.conj().T @ X, X.conj().T @ X


def bright_pair(dimension):
    W = np.zeros((dimension, 2), complex)
    W[:2] = [[0.75, 1.25], [0.75, -1.25]]
    return W


class ChannelTests(unittest.TestCase):
    def test_bare_point_and_scaled_approaches(self):
        offsets = np.logspace(-16, -2, 15)
        energies = np.r_[-offsets, 0, offsets]
        exact = (
            np.array([[216864, 61440 * (1 + 1j)], [61440 * (1 - 1j), 167200]]) / 124609
        )
        for dimension in (4, 9):
            for dtype in (np.complex64, np.complex128):
                bound = 4e-6 if dtype == np.complex64 else 3e-12
                for scale in (1e-20, 1, 1e20):
                    with self.subTest(dimension=dimension, dtype=dtype, scale=scale):
                        W = bright_pair(dimension) * np.sqrt(scale)
                        levels = np.arange(dimension) * scale
                        workspace = solves.ChannelWorkspace((len(energies), 2, 2), dtype)
                        for shift in (0, 1e-13):
                            z = scale * (energies + 1j * shift if shift else energies)
                            reaction = solves.reactions(
                                levels,
                                W,
                                energies=z,
                                workspace=workspace,
                                derivative=not shift,
                            )
                            S = solves.amplitudes(reaction, workspace=workspace)
                            expected = [dense(np.diag(levels), W, e) for e in z]
                            np.testing.assert_allclose(
                                S, [s for s, _ in expected], rtol=0, atol=bound
                            )
                            self.assertEqual(S.dtype, dtype)
                            if shift:
                                continue
                            Q = solves.wigner_smith(reaction, workspace=workspace)
                            self.assertEqual(Q.dtype, dtype)
                            np.testing.assert_allclose(
                                Q * scale,
                                [q * scale for _, q in expected],
                                rtol=0,
                                atol=bound,
                            )
                            np.testing.assert_allclose(
                                Q[15] * scale, exact, rtol=0, atol=bound
                            )
                            np.testing.assert_allclose(
                                np.linalg.eigvalsh(Q[15]) * scale,
                                np.array([288, 800]) / 353,
                                rtol=0,
                                atol=bound,
                            )
                            self.assertGreater(np.linalg.eigvalsh(Q).min(), 0)
                            center = workspace.diagnostics[15]
                            self.assertEqual(center.fallback, "Closed pole")
                            self.assertEqual(
                                center.route, "open" if dimension == 4 else "bordered"
                            )
                            self.assertGreater(center.fallback_seconds, 0)
                            if dimension == 9:
                                self.assertEqual(center.equations[-1].dimension, 3)
        for dtype, scale in ((np.complex64, 1e25), (np.complex128, 1e200)):
            workspace = solves.ChannelWorkspace((1, 2, 2), dtype)
            reaction = solves.reactions(
                [0, scale],
                np.sqrt(scale) * np.eye(2),
                energies=[scale / 2],
                workspace=workspace,
                derivative=True,
            )
            Q = solves.wigner_smith(reaction, workspace=workspace)
            np.testing.assert_allclose(
                scale * Q[0], 2 * np.eye(2), atol=8 * np.finfo(dtype).eps, rtol=0
            )

    def test_complex_mixing_factor_order_and_derivative(self):
        H = GUE(num_majoranas=6, seed=231).generate_matrix(index=3)
        W = np.array([[1, 1j], [0.5j, 0.25], [-0.25, 0.75j], [1 + 0.2j, 0.5]])
        before = H.copy()
        ensemble = GUE(num_majoranas=6, seed=231)
        prepared = contacts.prepare(W, ensemble=ensemble)
        levels, V = np.linalg.eigh(H)
        A = contacts.project(V, prepared)
        energies = np.array([0.17, -0.31, 0.17])
        workspace = solves.ChannelWorkspace((5, 2, 2), A.dtype)
        r = solves.reactions(
            levels, A, energies=energies, workspace=workspace, derivative=True
        )
        self.assertGreater(np.linalg.norm(r.K @ r.K2 - r.K2 @ r.K), 1e-5)
        for m in (-0.45, 1, 0, 1):
            direct = solves.open_response(
                H, prepared, multiplier=m, energies=energies, delay=True
            )
            S = solves.amplitudes(r, multiplier=m, workspace=workspace)
            Q = solves.wigner_smith(r, multiplier=m, workspace=workspace)
            np.testing.assert_allclose(S, direct.amplitudes, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(Q, direct.gram, atol=1e-12, rtol=1e-12)
            for i, z in enumerate(energies):
                s, q = dense(H, m * W, z)
                np.testing.assert_allclose(S[i], s, rtol=0, atol=1e-12)
                np.testing.assert_allclose(Q[i], q, rtol=0, atol=1e-12)
                np.testing.assert_allclose(S[i].conj().T @ S[i], np.eye(2), atol=1e-12)
                errors = []
                for h in (1e-3, 1e-4, 1e-5):
                    derivative = (
                        dense(H, m * W, z + h)[0] - dense(H, m * W, z - h)[0]
                    ) / (2 * h)
                    errors.append(np.max(abs(-1j * s.conj().T @ derivative - Q[i])))
                self.assertLess(errors[-1], 1e-8)
                if m:
                    self.assertLess(errors[-1], errors[0])
        np.testing.assert_array_equal(H, before)

    def test_absorption_and_lossless_domain(self):
        W = bright_pair(4)
        H = np.diag(np.arange(4.0))
        for z in (0.2j, 0.3 + 0.125j):
            direct = solves.open_response(H, W, energies=[z])
            S = direct.amplitudes[0]
            np.testing.assert_allclose(
                np.eye(2) - S.conj().T @ S, 2 * z.imag * direct.gram[0], atol=2e-15
            )
            self.assertGreater(np.linalg.norm(S.conj().T @ S - np.eye(2)), 0.1)
            with self.assertRaises(ValueError):
                solves.open_response(H, W, energies=[z], delay=True)
            workspace = solves.ChannelWorkspace((1, 2, 2), W.dtype)
            with self.assertRaises(ValueError):
                solves.reactions(
                    H.diagonal(), W, energies=[z], derivative=True, workspace=workspace
                )
            r = solves.reactions(H.diagonal(), W, energies=[z], workspace=workspace)
            with self.assertRaises(ValueError):
                solves.wigner_smith(r, workspace=workspace)
            with self.assertRaises(ValueError):
                solves.amplitudes(r, workspace=workspace, multiplier=1j)

    def test_dark_level_gap_and_independently_verified_limit(self):
        levels = np.array([0.0, 1.0])
        W = np.array([[0.0], [1.0]])
        workspace = solves.ChannelWorkspace((3, 1, 1), np.dtype(complex))
        for m in (1.0, 0.0):
            regular = np.array([-1e-8, 1e-8])
            r = solves.reactions(
                levels, W, energies=regular, workspace=workspace, derivative=True
            )
            S = solves.amplitudes(r, multiplier=m, workspace=workspace)
            Q = solves.wigner_smith(r, multiplier=m, workspace=workspace)
            bright_s, bright_q = dense(np.array([[1.0]]), m * W[1:], 0.0)
            np.testing.assert_allclose(S[:, 0, 0], bright_s.item(), rtol=0, atol=2e-8)
            np.testing.assert_allclose(Q[:, 0, 0], bright_q.item(), rtol=0, atol=2e-8)
            with self.assertRaises(solves.ResponseError) as failed:
                solves.open_response(
                    np.diag(levels), W, energies=[-0.1, 0.0], multiplier=m
                )
            self.assertEqual(len(failed.exception.diagnostics), 2)
            self.assertEqual(failed.exception.diagnostics[-1].equations[0].status, 1)
            singular = solves.reactions(
                levels, W, energies=[0.0], workspace=workspace, derivative=True
            )
            with self.assertRaises(solves.ResponseError):
                solves.wigner_smith(singular, multiplier=m, workspace=workspace)
            self.assertEqual(workspace.diagnostics[0].fallback, "Closed pole")
            self.assertIn("status", workspace.diagnostics[0].reason)

    def test_destructive_failure_invalidates_solution_and_preserves_status(self):
        levels = np.arange(4.0)
        W = bright_pair(4)
        workspace = solves.ChannelWorkspace((1, 2, 2), W.dtype)
        reaction = solves.reactions(
            levels, W, energies=[0.25], workspace=workspace, derivative=True
        )
        gesv, gecon = get_lapack_funcs(("gesv", "gecon"), (W,))
        calls = []

        def fail_right(factor, rhs, **kwargs):
            calls.append(len(factor))
            if len(calls) == 2:
                factor.fill(np.nan)
                rhs[:] = np.eye(2)
                return factor, None, rhs, 2
            return gesv(factor, rhs, **kwargs)

        with patch.object(solves, "get_lapack_funcs", return_value=(fail_right, gecon)):
            Q = solves.wigner_smith(reaction, workspace=workspace)
        np.testing.assert_allclose(Q[0], dense(np.diag(levels), W, 0.25)[1], atol=1e-15)
        self.assertEqual(calls, [2, 2, 4])
        probe = workspace.diagnostics[0]
        self.assertEqual([v.status for v in probe.equations], [0, 2, 0])
        self.assertIn("right solver status 2", probe.fallback)

        def bad(factor, rhs, **kwargs):
            lu, piv, solution, status = gesv(factor, rhs, **kwargs)
            solution[:] = np.eye(*solution.shape)
            return lu, piv, solution, status

        with (
            patch.object(solves, "get_lapack_funcs", return_value=(bad, gecon)),
            self.assertRaises(solves.ResponseError),
        ):
            solves.wigner_smith(reaction, workspace=workspace)
        self.assertIn("scaled residual", workspace.diagnostics[0].reason)
        self.assertIn("scaled residual", workspace.diagnostics[0].fallback)

    def test_views_repeated_strengths_and_consumed_storage(self):
        levels = np.arange(4.0)
        W = bright_pair(4)
        workspace = solves.ChannelWorkspace((5, 2, 2), W.dtype)
        probes = np.array([0.17, -0.31, 0.66])
        reaction = solves.reactions(
            levels, W, energies=probes, workspace=workspace, derivative=True
        )
        self.assertFalse(np.shares_memory(reaction.K, reaction.K2))
        K, K2 = reaction.K.copy(), reaction.K2.copy()
        selected = reaction[::-2]
        self.assertTrue(np.shares_memory(reaction.K, selected.K))
        saved = []
        consumed = []
        gesv, gecon = get_lapack_funcs(("gesv", "gecon"), (W,))

        def copying(factor, rhs, **kwargs):
            for a in (factor, rhs):
                self.assertTrue(a.flags.writeable)
                for b in (reaction.K, reaction.K2, *consumed):
                    self.assertFalse(np.shares_memory(a, b))
            self.assertFalse(np.shares_memory(factor, rhs))
            result = gesv(factor.copy(order="F"), rhs.copy(order="F"), **kwargs)
            factor.fill(np.nan)
            rhs.fill(np.nan)
            consumed.extend([factor, rhs])
            return result

        with patch.object(solves, "get_lapack_funcs", return_value=(copying, gecon)):
            for m in (0.5, 2, 0.5):
                S = solves.amplitudes(selected, workspace=workspace, multiplier=m)
                Q = solves.wigner_smith(selected, workspace=workspace, multiplier=m)
                saved.append((m, S[:, 0, 1], Q[:, 0, 1]))
        np.testing.assert_array_equal(K, reaction.K)
        np.testing.assert_array_equal(K2, reaction.K2)
        alias = np.eye(2, dtype=complex)[None, :, :]
        np.testing.assert_allclose(
            solves.wigner_smith(alias, alias, workspace=workspace), alias
        )
        for array in (
            workspace.resolvent,
            reaction.K,
            reaction.K2,
            reaction.projected,
            reaction.levels,
        ):
            array.fill(np.nan)
        for m, S, Q in saved:
            expected = [dense(np.diag(levels), m * W, z) for z in probes[::-2]]
            np.testing.assert_allclose(S, [s[0, 1] for s, _ in expected], atol=1e-13)
            np.testing.assert_allclose(Q, [q[0, 1] for _, q in expected], atol=1e-13)
