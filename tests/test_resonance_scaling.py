import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg.lapack import zgeev

from rmtpy import solves
from rmtpy.families import resonances


def families(scale):
    amplitude = np.sqrt(scale)
    yield "diagonal", np.zeros((4, 4), dtype=np.float32), amplitude * np.eye(4)
    yield "coupled", scale * np.diag([-1.0, 1.0]), amplitude * np.ones((2, 1))


def misplaced_roots(matrix, **options):
    norm = np.linalg.norm(matrix, np.inf)
    if not 2.0**-400 <= norm <= 2.0**400:
        matrix = matrix / norm
    return zgeev(matrix, **options)


class ResonanceScaling(unittest.TestCase):
    def check_solution(self, result, scale, h, w):
        self.assertTrue(result.valid, result.reason)
        self.assertEqual(result.status, 0)
        channels = w.shape[1]
        if channels == 4:
            centers = np.zeros(4)
            gaps = []
            delay = [2.0, 4.0, 2.0, 2.0]
        else:
            centers = np.array([-1, 1]) * np.sqrt(0.75)
            gaps = [np.sqrt(3)]
            delay = [40 / 13, 2.0, 40 / 13, 40 / 13]
        self.assertEqual(result.multiplicity, channels)
        self.assertTrue(result.visible.all())
        np.testing.assert_allclose(result.poles.real / scale, centers, rtol=2e-14)
        np.testing.assert_allclose(result.poles.imag / scale, -0.5, rtol=2e-14)
        np.testing.assert_allclose(result.widths / scale, 1, rtol=2e-14)
        np.testing.assert_allclose(result.gaps() / scale, gaps, rtol=2e-14)
        np.testing.assert_allclose(
            result.column("projected_width") / scale, 1, rtol=2e-14
        )
        np.testing.assert_allclose(
            result.column("trace_width") / scale, len(h), rtol=2e-14
        )
        physical = h - 0.5j * (w @ w.T)
        np.testing.assert_allclose(
            result.column("scale"), np.linalg.norm(physical, np.inf), rtol=2e-14
        )
        self.assertTrue(np.all(result.column("residual") / scale < 2e-14))
        self.assertTrue(np.all(result.column("forward_error") / scale < 1e-13))
        resonances._validate_solution(result, len(h) * scale)
        probes = scale * np.array([-0.5, 0, 0.5, 0.5])
        average = result.delay(probes, channel_count=channels)
        full = result.trace(probes)
        np.testing.assert_allclose(scale * average, delay, rtol=2e-14)
        np.testing.assert_allclose(scale * full, channels * np.array(delay), rtol=2e-14)
        gram = solves.open_response(h, w, energies=probes, delay=True).gram
        np.testing.assert_allclose(full, gram.trace(axis1=1, axis2=2).real, rtol=2e-14)

    def test_physical_units_against_direct_response(self):
        for scale in (2.0**-600, 1.0, 2.0**500):
            for name, h, w in families(scale):
                with self.subTest(family=name, scale=scale):
                    self.check_solution(resonances.solve(h, w), scale, h, w)

    def test_backend_loses_scale_with_success_status(self):
        for scale in (2.0**-600, 2.0**500):
            for name, h, w in families(scale):
                with (
                    self.subTest(family=name, scale=scale),
                    patch.object(
                        resonances, "zgeev", side_effect=misplaced_roots
                    ) as backend,
                ):
                    result = resonances.solve(h, w)
                    self.assertEqual(backend.call_count, 1)
                    self.check_solution(result, scale, h, w)

    def test_physical_residual_rejects_corrupted_roots_or_vectors(self):
        def corrupt(matrix, **options):
            solved = zgeev(matrix, **options)
            if field == 0:
                solved[0][:] *= 0.875
            else:
                solved[field][:] = solved[field][:, ::-1]
            return solved

        for scale in (2.0**-600, 1.0, 2.0**500):
            h = scale * np.diag([-1.0, 1.0])
            w = np.sqrt(scale) * np.ones((2, 1))
            for field in range(3):
                with (
                    self.subTest(scale=scale, field=field),
                    patch.object(resonances, "zgeev", side_effect=corrupt),
                ):
                    result = resonances.solve(h, w)
                    self.assertEqual((result.status, result.reason), (0, "residual"))
                    self.assertTrue(np.isnan(result.poles).all())

    def test_status_precedes_restoring_units(self):
        with patch.object(resonances, "zgeev", return_value=(None, None, None, 17)):
            result = resonances.solve(np.zeros((2, 2)), np.eye(2) * 2.0**250)
        self.assertEqual((result.status, result.reason), (17, "solver_status"))

    def test_zero_operator_and_weak_opening(self):
        zero = resonances.solve(np.zeros((2, 2)), np.zeros((2, 1)))
        self.assertTrue(zero.valid)
        self.assertEqual(zero.multiplicity, 2)
        np.testing.assert_array_equal(zero.poles, 0)
        np.testing.assert_array_equal(zero.trace([0.0]), 0)
        resonances._validate_solution(zero, 0.0)
        for scale in (1.0, 2.0**500):
            h = scale * np.diag([0.0, 1.0])
            result = resonances.solve(h, np.eye(2) * 2.0**-300)
            self.assertTrue(result.valid, result.reason)
            np.testing.assert_array_equal(result.poles.real, h.diagonal())
            np.testing.assert_array_equal(result.poles.imag, -(2.0**-601))
            np.testing.assert_array_equal(result.widths, 2.0**-600)
            np.testing.assert_array_equal(result.trace([0.0]), 2.0**602)
            resonances._validate_solution(result, 2.0**-599)

    def test_unrepresentable_loss_is_not_dark(self):
        for h, w in (
            (np.eye(2), np.eye(2) * 2.0**-537),
            (np.diag([1.0, 2.0**900]), np.eye(2) * 2.0**-500),
        ):
            with self.subTest(energy=h[1, 1]):
                result = resonances.solve(h, w)
                self.assertEqual(result.reason, "range")
                self.assertTrue(np.isnan(result.poles).all())

        w = np.diag([1.0, np.finfo(float).smallest_subnormal])
        result = resonances.solve(np.eye(2), w, multiplier=0.5)
        self.assertEqual(result.reason, "range")
