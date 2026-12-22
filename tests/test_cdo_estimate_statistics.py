import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import rel_entr, xlogy

from rmtpy import universal
from rmtpy.families.state_statistics import joint_statistics, score
from rmtpy.theory.states import populations


def dense_loss(psi, q):
    rho = np.outer(psi, psi.conj())
    delta = rho - np.diag(q)
    distance = np.abs(np.linalg.eigvalsh(delta)).sum() / 2
    hs = np.trace(delta @ delta).real
    kl = -np.trace(rho @ np.diag(np.log(q))).real
    return distance, hs, kl


class StateLosses(unittest.TestCase):
    def test_scalar_checks_and_derivatives(self):
        rng = np.random.default_rng(20)
        for D in (2, 4, 8):
            psi = rng.standard_normal(D) + 1j * rng.standard_normal(D)
            psi /= np.linalg.norm(psi)
            for beta, frame in ((1, "GOE"), (2, "GUE")):
                F = np.array([0, 0.4, 0.7])
                q = populations(
                    F, dimension=D, initial_index=0, partner=None, frame=frame
                )
                expected = np.stack([dense_loss(psi, diagonal) for diagonal in q.T]).T
                params = dict(
                    dimension=D,
                    dyson_index=beta,
                    cdo_form_factor=F,
                    survival_prob=np.full(3, abs(psi[0]) ** 2),
                )
                for f, values in zip(
                    (
                        universal.cdo_trace_distance,
                        universal.cdo_hilbert_schmidt_divergence,
                        universal.cdo_kullback_leibler_divergence,
                    ),
                    expected,
                    strict=True,
                ):
                    assert_allclose(f(**params), values, rtol=0, atol=3e-14)
                lo, hi = [
                    dense_loss(np.sqrt([p, 1 - p] + [0] * (D - 2)), q[:, 1])
                    for p in (0.2, 0.8)
                ]
                assert_allclose(
                    (np.subtract(hi, lo) / 0.6)[1:],
                    [-2 * (q[0, 1] - q[1, 1]), np.log(q[1, 1] / q[0, 1])],
                    atol=2e-14,
                )

    def test_coherent_projectors_and_empirical_optimum(self):
        psi = np.array([[1, 1j], [1, -1j], [0, np.sqrt(2)]]) / np.sqrt(2)
        rows = abs(psi[:, :, None]) ** 2
        q = np.array([0.7, 0.3])
        values = score(rows, prediction=q[:, None])
        observed = np.array([dense_loss(v, q) for v in psi])
        p = rows.mean(axis=0)[:, 0]
        for key, expected in zip(("hs", "kl"), observed.T[1:], strict=True):
            assert_allclose(values[key], expected.mean(), atol=2e-15)
            assert_allclose(
                values[key] - values[key + "_baseline"],
                values[key + "_excess"],
                atol=2e-15,
            )
        self.assertAlmostEqual(values["hs_excess"][0], np.sum((p - q) ** 2))
        self.assertAlmostEqual(values["kl_excess"][0], np.sum(rel_entr(p, q)))
        self.assertAlmostEqual(values["hs"][0], 0.7133333333333334)
        self.assertAlmostEqual(np.mean(np.sum((rows[:, :, 0] - q) ** 2, axis=1)), 0.38)
        optimum = score(rows, prediction=rows.mean(axis=0))
        assert_array_equal(optimum["hs_excess"], 0)
        assert_array_equal(optimum["kl_excess"], 0)
        mixed = score(rows[:2], prediction=np.full((2, 1), 0.5))
        assert_allclose(mixed["distance"], 0, atol=1e-15)
        self.assertAlmostEqual(dense_loss(psi[0], np.array([0.5, 0.5]))[0], 0.5)
        pair = np.outer(psi[0], psi[0].conj()) - np.outer(psi[1], psi[1].conj())
        self.assertAlmostEqual(abs(np.linalg.eigvalsh(pair)).sum() / 2, 1)

    def test_support_near_equality_and_impossible_inputs(self):
        q = np.array([[1.0], [0.0]])
        p = np.array([[[1.0], [1e-31]]])
        infinite = score(p, prediction=q)
        self.assertTrue(np.isinf(infinite["kl"][0]))
        self.assertTrue(np.isinf(infinite["kl_excess"][0]))
        self.assertTrue(np.isfinite(infinite["hs"][0]))
        equal = score(q[None], prediction=q)
        self.assertEqual(equal["kl"][0], 0)
        self.assertTrue(np.isnan(equal["kl_ratio"][0]))
        d = 2**-34
        tiny = score(np.array([[[0.5 + d], [0.5 - d]]]), prediction=q * 0.0 + 0.5)
        self.assertAlmostEqual(tiny["kl_excess"][0] / (2 * d**2), 1)
        for bad in ([1, -1e-20], [0.5, 0.6], [0, np.nan], [1.1, 0]):
            with self.assertRaises(ValueError):
                score(p, prediction=np.array(bad)[:, None])

    def test_all_loss_errors_include_tail_and_refit(self):
        q = np.array([0.6, 2 / 15, 2 / 15, 2 / 15])
        for tail in (-6, 1):
            rows = (q + np.outer([1, 1, 2, 2, tail], [0.012, -0.012, 0, 0]))[:, :, None]
            result = joint_statistics(
                rows,
                initial=0,
                partner=None,
                state_ids=range(5),
                fixed=np.array([[1.0], [0.0]]),
                predict=lambda *_: q[:, None],
            )
            for name in (
                "hs",
                "kl",
                "hs_baseline",
                "kl_baseline",
                "hs_excess",
                "kl_excess",
                "hs_ratio",
                "kl_ratio",
                "distance",
            ):
                deleted = np.stack(
                    [
                        score(np.delete(rows, k, axis=0), prediction=q[:, None])[name]
                        for k in range(5)
                    ]
                )
                assert_allclose(
                    result[name + "_se"], 2 * deleted.std(axis=0), atol=2e-15, rtol=0
                )
            expected = -np.sum(xlogy(rows[:, :, 0], q), axis=1)
            self.assertAlmostEqual(result["kl_se"][0], expected.std(ddof=1) / np.sqrt(5))
