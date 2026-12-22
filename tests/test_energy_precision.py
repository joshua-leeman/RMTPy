import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rmtpy import solves
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GUE, MATRIX_BUILDERS
from rmtpy.simulations import TimeDelayStatisticsSimulation
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogramPlot,
)
from rmtpy.simulations.time_delay_statistics.time_delay_statistics_simulation import (
    to_delay_energies,
)

GAMMA = 2.0**-25
STRENGTH = 2.0**-12


def identity(matrix, *args):
    matrix[:] = np.eye(len(matrix))


def translated_compound():
    ensemble = GUE(
        num_majoranas=6, seed=231, dtype="complex64", max_spectral_polynomial_degree=0
    )
    return CompoundEnsemble(ensemble=ensemble, num_open_channels=4, couplings=STRENGTH)


class EnergyTests(unittest.TestCase):
    def test_translated_real_tiles_slices_and_duplicate(self):
        grid = np.array([-1, 0, 1, 1]) * GAMMA
        expected_s = np.array([1j, -1, -1j, -1j])[:, None, None] * np.eye(4)
        expected_q = np.array([1, 2, 1, 1])[:, None, None] * np.eye(4) / GAMMA
        for dtype in (np.complex64, np.complex128):
            W = STRENGTH * np.eye(4, dtype=dtype)
            workspace = solves.ChannelWorkspace((5, 4, 4), dtype)
            for center in (0.0, 1.0):
                levels = np.full(4, center, dtype=W.real.dtype)
                for route in ([0, 1, 2, 3], [3, 2, 1, 0], [0, 1], [2], [0]):
                    energies = center + grid[route]
                    direct = solves.open_response(
                        np.diag(levels), W, energies=energies, delay=True
                    )
                    np.testing.assert_array_equal(direct.amplitudes, expected_s[route])
                    np.testing.assert_array_equal(direct.gram, expected_q[route])
                    np.testing.assert_array_equal(
                        [p.energy for p in direct.diagnostics], energies
                    )
                    pair = solves.reactions(
                        levels, W, energies=energies, derivative=True, workspace=workspace
                    )
                    np.testing.assert_array_equal(pair.energies, energies)
                    np.testing.assert_array_equal(
                        [p.energy for p in workspace.diagnostics], energies
                    )
                    self.assertFalse(np.shares_memory(pair.energies, energies))
                    for index in (
                        slice(None),
                        slice(None, None, -1),
                        np.array([-1, 0, -1]),
                    ):
                        selected = pair[index]
                        for op, target in (
                            (solves.amplitudes, expected_s),
                            (solves.wigner_smith, expected_q),
                        ):
                            observed = op(selected, workspace=workspace)
                            self.assertEqual(observed.dtype, dtype)
                            np.testing.assert_array_equal(observed, target[route][index])
                            np.testing.assert_array_equal(
                                [p.energy for p in workspace.diagnostics], energies[index]
                            )

    def test_internal_basis_and_absorption(self):
        T = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
        T = np.array([1, 1j, -1, 1])[:, None] * T
        for dtype, tol in ((np.complex64, 8e-6), (np.complex128, 2e-12)):
            levels = np.array([1, 1, 1 + 2.0**-21, 1 + 2.0**-21])
            H = ((T * levels) @ T.conj().T).astype(dtype)
            W = (T * STRENGTH).astype(dtype)
            A = T.astype(dtype).conj().T @ W
            workspace = solves.ChannelWorkspace((4, 4, 4), dtype)
            for eta in (0, GAMMA / 2):
                z = 1 + GAMMA * np.array([-1, 0, 1, 1])
                if eta:
                    z = z + 1j * eta
                gap = z[:, None] - levels
                expected_s = ((gap - 1j * GAMMA) / (gap + 1j * GAMMA))[
                    :, :, None
                ] * np.eye(4)
                expected_q = (2 * GAMMA / abs(gap + 1j * GAMMA) ** 2)[
                    :, :, None
                ] * np.eye(4)
                response = solves.open_response(H, W, energies=z, delay=not eta)
                np.testing.assert_allclose(
                    response.amplitudes, expected_s, rtol=0, atol=tol
                )
                np.testing.assert_allclose(
                    response.gram * GAMMA, expected_q * GAMMA, rtol=0, atol=tol
                )
                r = solves.reactions(
                    levels.astype(W.real.dtype),
                    A,
                    energies=z,
                    workspace=workspace,
                    derivative=not eta,
                )
                np.testing.assert_array_equal(r.energies, z)
                S = solves.amplitudes(r, workspace=workspace)
                np.testing.assert_allclose(S, expected_s, rtol=0, atol=tol)
                for matrix in (S, response.amplitudes):
                    loss = np.eye(4) - matrix.conj().transpose(0, 2, 1) @ matrix
                    np.testing.assert_allclose(
                        loss, 2 * eta * response.gram, rtol=0, atol=tol
                    )
                if eta:
                    with self.assertRaises(ValueError):
                        solves.wigner_smith(r, workspace=workspace)
                else:
                    Q = solves.wigner_smith(r, workspace=workspace)
                    np.testing.assert_allclose(
                        Q * GAMMA, expected_q * GAMMA, rtol=0, atol=tol
                    )

    def test_mixed_levels_and_forced_open_and_bordered_retries(self):
        workspace = solves.ChannelWorkspace((1, 1, 1), np.complex64)
        for dimension in (1, 8):
            W = STRENGTH * np.eye(dimension, 1, dtype=np.complex64)
            for level, z in ((1.0, 1.0 + GAMMA), (1.0 - GAMMA, 1.0)):
                levels = level + np.arange(dimension)
                pair = solves.reactions(
                    levels, W, energies=[z], derivative=True, workspace=workspace
                )
                np.testing.assert_array_equal(pair.levels, levels)
                np.testing.assert_array_equal(pair.K, 1)
                with patch.object(
                    solves, "_channel", side_effect=np.linalg.LinAlgError("forced retry")
                ):
                    for op, target in (
                        (solves.amplitudes, -1j),
                        (solves.wigner_smith, 1 / GAMMA),
                    ):
                        matrix = op(pair, workspace=workspace)
                        np.testing.assert_array_equal(matrix, target)
                        probe = workspace.diagnostics[0]
                        self.assertEqual(probe.energy, z)
                        self.assertEqual(
                            probe.route, "open" if dimension == 1 else "bordered"
                        )
                        self.assertEqual(probe.equations[-1].precision, "complex128")

    def test_absorption_below_native_range_and_unrepresentable_coordinates(self):
        levels = np.ones(1, np.float32)
        W = np.array([[2.0**-60]], np.complex64)
        z = 1 + 1j * 2.0**-150
        workspace = solves.ChannelWorkspace((1, 1, 1), np.complex64)
        r = solves.reactions(levels, W, energies=[z], workspace=workspace)
        np.testing.assert_array_equal(r.K, -1j * 2.0**29)
        self.assertEqual(workspace.diagnostics[0].energy, z)
        self.assertEqual(workspace.resolvent.dtype, np.complex128)
        direct = solves.open_response(np.diag(levels), W, energies=[z])
        self.assertEqual(direct.diagnostics[0].energy, z)
        self.assertEqual(direct.diagnostics[0].equations[0].precision, "complex128")
        for values in (np.array([z]), np.array([2**53 + 1])):
            with self.assertRaises(ValueError):
                to_delay_energies(values)
            with self.assertRaises(ValueError):
                solves.open_response(np.diag(levels), W, energies=values, delay=True)
            with self.assertRaises(ValueError):
                solves.reactions(
                    levels, W, energies=values, workspace=workspace, derivative=True
                )

    def test_compound_and_saved_simulation_use_requested_energies(self):
        compound = translated_compound()
        energies = 1 + GAMMA * np.array([1, -1, 0])
        workspace = compound.channel_workspace(energies)
        simulation = TimeDelayStatisticsSimulation(
            compound=compound, energies=energies, realizs=1, coupling_multipliers=(1.0,)
        )
        with patch.dict(MATRIX_BUILDERS, GUE=identity):
            pair = next(
                compound.channel_stream(
                    [1], energies=energies, workspace=workspace, derivative=True
                )
            )
            np.testing.assert_array_equal(pair.energies, energies)
            S = solves.amplitudes(pair, workspace=workspace)
            np.testing.assert_array_equal(
                S, np.array([-1j, 1j, -1])[:, None, None] * np.eye(4)
            )
            simulation.execute()
        with tempfile.TemporaryDirectory() as directory:
            saved = TimeDelayStatisticsSimulation.load(simulation.save(directory))
            np.testing.assert_array_equal(saved.energies, energies)
            for i, histogram in enumerate(saved.results[1.0].raw_buffers):
                self.assertEqual(histogram.energy, energies[i])
                self.assertEqual(histogram.energy_index, i)
                self.assertEqual(histogram.mean_time_delay, (1, 1, 2)[i] / GAMMA)
                plot = TimeDelayHistogramPlot(data=histogram, context=saved.manifest)
                plot.set_derived_attributes()
                self.assertIn(f"$E = {energies[i]}$", plot.axes.title)
