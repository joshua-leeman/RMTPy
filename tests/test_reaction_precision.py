import unittest
from unittest.mock import patch

import numpy as np

from rmtpy import solves
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GUE


class ReactionPrecisionTests(unittest.TestCase):
    def test_balanced_pairs_survive_slicing_and_reuse(self):
        for dtype, extreme in ((np.complex64, 25), (np.complex128, 54)):
            workspace = solves.ChannelWorkspace((3, 1, 1), dtype)
            for b in (2, 5, 11, extreme):
                d = 2.0**-b
                levels = np.array([-1, -d, d, 2])
                A = np.array([[1], [1j], [-1], [0]], dtype)
                for order in ([0, 1, 2, 3], [1, 2, 0, 3]):
                    with self.subTest(dtype=dtype, b=b, order=order):
                        r = solves.reactions(
                            levels[order],
                            A[order],
                            energies=[0, 3, 0],
                            workspace=workspace,
                            derivative=True,
                        )[::-2]
                        np.testing.assert_array_equal(r.K, 0.5)
                        saved = r.contractions
                        if b == extreme:
                            self.assertGreater(saved[0][0].refined_entries, 0)
                        self.assertEqual(saved[0], saved[1])
                        for m in (-0.5, 1, 2):
                            S = solves.amplitudes(r, multiplier=m, workspace=workspace)
                            Q = solves.wigner_smith(r, multiplier=m, workspace=workspace)
                            expected_s = (1 - 0.5j * m * m) / (1 + 0.5j * m * m)
                            expected_q = m * m * (1 + 2 / d**2) / (1 + m**4 / 4)
                            tolerance = 8 * np.finfo(dtype).eps
                            np.testing.assert_allclose(S, expected_s, rtol=tolerance)
                            np.testing.assert_allclose(Q, expected_q, rtol=tolerance)
                            self.assertEqual(
                                workspace.diagnostics[0].contractions, saved[0]
                            )

    def test_complex_derivative_entry_and_asymmetric_offset(self):
        for dtype, b in ((np.complex64, 25), (np.complex128, 54)):
            d = 2.0**-b
            workspace = solves.ChannelWorkspace((1, 2, 2), dtype)
            A = np.array([[1, 1j], [1, 1j], [1, -1j], [0, 0]], dtype)
            levels = [-1, -d, d, 2]
            r = solves.reactions(
                levels, A, energies=[0], workspace=workspace, derivative=True
            )
            np.testing.assert_array_equal(r.K[0].diagonal(), 0.5)
            self.assertEqual(r.K2[0, 0, 1], 0.5j)
            self.assertEqual(r.K2[0, 1, 0], -0.5j)
            self.assertGreaterEqual(r.contractions[0][1].refined_entries, 2)
            A[2, 0] = 1 + np.finfo(dtype).eps
            perturbed = solves.reactions(levels, A, energies=[0], workspace=workspace)
            eps = float(np.finfo(dtype).eps)
            self.assertEqual(
                perturbed.K[0, 0, 0], dtype(0.5 - eps / d - eps**2 / (2 * d))
            )

    def test_large_terms_without_cancellation_stay_on_fast_path(self):
        for dtype, b in ((np.complex64, 25), (np.complex128, 54)):
            d = 2.0**-b
            workspace = solves.ChannelWorkspace((1, 1, 1), dtype)
            with patch.object(solves, "_refined_entry", side_effect=AssertionError):
                r = solves.reactions(
                    [-d, -d],
                    [[1], [1]],
                    energies=[0],
                    workspace=workspace,
                    derivative=True,
                )
            self.assertEqual(r.K.item(), 1 / d)
            self.assertEqual(r.K2.item(), 1 / d**2)
            for info in r.contractions[0]:
                self.assertFalse(info.promoted)
                self.assertEqual(info.refined_entries, 0)

    def test_raw_streams_and_closed_failure_slot(self):
        vectors = (
            np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
        )
        for dtype, b in (("complex64", 25), ("complex128", 54)):
            d = 2.0**-b
            levels = np.array([-1, -d, d, 2.0])
            compound = CompoundEnsemble(
                ensemble=GUE(num_majoranas=6, dtype=dtype, seed=231),
                num_open_channels=1,
                couplings=2.0,
            )
            for stream in (
                compound.reaction_matrix_stream,
                compound.reaction_matrix_pair_stream,
            ):
                with patch.object(
                    GUE, "eigsys_stream", return_value=[(levels, vectors.astype(dtype))]
                ):
                    result = next(stream((1,), energies=np.array([0.0])))
                    self.assertEqual(result[0].item(), 0.25)
                    with self.assertRaises(solves.ResponseError) as failed:
                        next(stream((1,), energies=np.array([0.0, d])))
                    probe = failed.exception.diagnostics[-1]
                    self.assertEqual(probe.index, 1)
                    self.assertEqual(probe.reason, "closed pole")

    def test_unrepresentable_contraction_keeps_neighbor_and_first_reaction(self):
        workspace = solves.ChannelWorkspace((2, 1, 1), np.complex64)
        r = solves.reactions(
            [0], [[1]], energies=[2.0, 2.0**-80], workspace=workspace, derivative=True
        )
        self.assertEqual(r.K[1].item(), 2.0**79)
        self.assertFalse(np.isfinite(r.K2[1]).all())
        self.assertIn("Unrepresentable K2", workspace.diagnostics[1].reason)
        Q = solves.wigner_smith(r, workspace=workspace)
        self.assertIn("Unrepresentable K2", workspace.diagnostics[1].fallback)
        self.assertEqual(workspace.diagnostics[1].route, "open")
        np.testing.assert_allclose(Q[:, 0, 0], [1 / 4.25, 4], rtol=1e-6)
        np.testing.assert_array_equal(
            solves.wigner_smith(r[:1], workspace=workspace), Q[:1]
        )

    def test_underflow_and_structural_zero_with_nonzero_multiplier(self):
        for dtype, b in ((np.complex64, 80), (np.complex128, 540)):
            workspace = solves.ChannelWorkspace((1, 2, 2), dtype)
            r = solves.reactions(
                [0],
                np.array([[2.0**-b, 0]], dtype),
                energies=[1],
                workspace=workspace,
                derivative=True,
            )
            for matrix in (r.K, r.K2):
                self.assertFalse(np.isfinite(matrix[0, 0, 0]))
                np.testing.assert_array_equal(matrix[0, 1], 0)
                np.testing.assert_array_equal(matrix[0, :, 1], 0)
            for info in r.contractions[0]:
                self.assertIn("underflow", info.reason)
            Q = solves.wigner_smith(r, multiplier=2.0 ** (b - 35), workspace=workspace)
            np.testing.assert_array_equal(Q[0], np.diag([2.0**-70, 0]))
            self.assertIn("underflow", workspace.diagnostics[0].fallback)

    def test_recovery_rebuilds_bordered_equation_from_levels_and_contacts(self):
        workspace = solves.ChannelWorkspace((1, 1, 1), np.complex64)
        d = 2.0**-5
        r = solves.reactions(
            [-1, -d, d, 2],
            np.array([[1], [1], [1], [0]], np.complex64),
            energies=[0],
            workspace=workspace,
            derivative=True,
        )
        r.K.fill(np.nan)
        r.K2.fill(np.nan)
        S = solves.amplitudes(r, workspace=workspace)
        Q = solves.wigner_smith(r, workspace=workspace)
        np.testing.assert_allclose(S, 0.6 - 0.8j, rtol=8e-6)
        np.testing.assert_allclose(Q, 0.8 * (1 + 2 / d**2), rtol=8e-6)
        probe = workspace.diagnostics[0]
        self.assertEqual(probe.route, "bordered")
        self.assertEqual(probe.fallback, "Nonfinite contraction")
        self.assertEqual(probe.contractions[-1].scale, 0.5)
