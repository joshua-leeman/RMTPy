from dataclasses import replace
from decimal import Decimal, localcontext
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, solves
from rmtpy.ensembles import GUE, Poisson
from rmtpy.inference.connected import covariance
from rmtpy.inference.transmission import deficit, kernel_variance
from tests.test_transmission_measurement import experiment


def literal_deficit(s):
    x = [Decimal(float(v)) for v in s]
    n = len(x)
    primary = sum(a * b for a, b in permutations(x, 2)) / (n * (n - 1))
    return 1 - primary, 1 - (sum(x) / n) ** 2


def exact(s):
    with localcontext() as context:
        context.prec = 800
        n = len(s)
        points = literal_deficit(s)
        errors = []
        deleted = [literal_deficit(np.delete(s, i)) for i in range(n)]
        for values in zip(*deleted, strict=True):
            center = sum(values) / n
            errors.append((sum((v - center) ** 2 for v in values) * (n - 1) / n).sqrt())
        return np.array([points, errors], float)


def direct_covariance(x, y):
    n = len(x)
    centered = np.sum((x - x.mean()) * (y - y.mean()).conjugate())
    return np.array([centered / (n - 1), centered / n])


def infer(run, **options):
    return api.estimate(
        run, statistic=dict(kind="transmission", **options), uncertainty="delete_draw"
    )


class TransmissionInference(TestCase):
    def setUp(self):
        self.store = Path(self.enterContext(TemporaryDirectory()))
        self.e = GUE(num_majoranas=6, seed=231)
        self.w = np.array(
            [
                [0.5, 0.125 + 0.25j],
                [0.375j, 0.625],
                [-0.5 + 0.25j, 0.25j],
                [0.125, -0.25 + 0.5j],
            ]
        )

    def save(self, count=5, stream=0, **options):
        plan = experiment(
            self.e, self.w, sequence=replace(self.e.sequence, stream=stream), **options
        )
        return api.save(
            api.sample(plan, indices=range(1, count + 1), workers=1), store=self.store
        )

    def test_support_unavailable_uncertainty_and_true_zero(self):
        single, se = deficit([0.5 + 0.25j])
        self.assertTrue(np.isnan(single[0]))
        self.assertEqual(single[1], 11 / 16)
        self.assertTrue(np.isnan(se).all())
        signs, se = deficit([1, -1])
        assert_array_equal(signs, [2.0, 1.0])
        self.assertTrue(np.isnan(se[0]))
        self.assertEqual(se[1], 0.0)
        assert_array_equal(deficit([1.0, 1.0])[0], 0.0)
        assert_array_equal(deficit([1.0, 1.0, 1.0]), 0.0)
        for n in (1, 2, 3):
            run = self.save(n, pairs=((0, 0, 0, 0),))
            estimate = infer(run, contrast=(1, 2))
            result = api.load(api.attach(run, estimate), store=self.store)
            for name in result.values:
                self.assertEqual(
                    result.point_status(name).shape, result.values[name].shape
                )
            self.assertEqual(
                result.point_status("T")[0, 0, 0, 0],
                "insufficient_draws" if n == 1 else "ok",
            )
            expected = ("insufficient_draws", "insufficient_deletions", "ok")[n - 1]
            self.assertEqual(result.point_status("cov_se")[0, 0, 0, 0, 0], expected)
            self.assertEqual(result.point_status("delta_T_se")[0, 0, 0], expected)
            if n > 1:
                assert_array_equal(result.values["delta_T"], 0.0)
            if n > 2:
                assert_array_equal(result.values["delta_T_se"], 0.0)

    def test_weak_signals_at_both_endpoints_and_dominant_draw(self):
        tiny = 2.0**-420
        for values in (
            [1, 1, 1, np.nextafter(1.0, 0.0)],
            [1, -1, tiny, -2 * tiny],
            [1, tiny, tiny, tiny],
            [tiny, 2 * tiny, 3 * tiny, 4 * tiny],
            [1, 1, 1, -1, 1, 1],
        ):
            s = np.asarray(values)
            assert_allclose(deficit(s), exact(s), rtol=5e-15, atol=0.0)
        primary, error = deficit([1, 1, 1, np.nextafter(1.0, 0.0)])
        assert_array_equal(primary, 2.0**-54)
        self.assertEqual(error[0], 2.0**-54)

    def test_ordered_centered_product_and_common_mask(self):
        y = np.array([1, -1, 1, -1])
        assert_array_equal(covariance(1j * y, y)[0], [4j / 3, 1j])
        assert_array_equal(covariance(y, 1j * y)[0], [-4j / 3, -1j])
        x = np.array([0.3 + 0.1j, 0.5j, np.nan, 0.4 - 0.25j, -0.3j, 0.4])
        y = np.array([0.41j, 0.75, 0.21j, 0.12 - 0.5j, np.nan, -0.4])
        mask = np.isfinite(x) & np.isfinite(y)
        points, errors = covariance(x, y, valid=mask)
        reverse = covariance(y, x, valid=mask)
        assert_array_equal(points, reverse[0].conj())
        assert_array_equal(errors, reverse[1])
        a, b = x[mask], y[mask]
        assert_allclose(points, direct_covariance(a, b))
        deleted = np.array(
            [direct_covariance(np.delete(a, i), np.delete(b, i)) for i in range(len(a))]
        )
        assert_allclose(
            errors,
            np.stack((deleted.real.std(0), deleted.imag.std(0)), -1)
            * np.sqrt(len(a) - 1),
        )
        with self.assertRaises(ValueError):
            covariance(x, y)
        with self.assertRaises(ValueError):
            covariance(a, b[:-1])

    def test_reopened_ordered_slots_flux_and_joint_deletions(self):
        pairs = ((0, 1, 1, 0), (1, 0, 0, 1), (0, 0, 0, 0), (0, 1, 1, 0))
        run = self.save(18, pairs=pairs, columns=(0, 1))
        with patch.object(solves, "amplitudes", side_effect=AssertionError):
            stored = api.attach(run, infer(run, contrast=(3, 1)))
            result = api.load(stored, store=self.store)
        v = result.values
        assert_array_equal(v["cov"][..., 0], v["cov"][..., 1].conj())
        assert_array_equal(v["cov"][..., 0], v["cov"][..., 3])
        assert_array_equal(v["cov"][..., 2].imag, 0.0)
        self.assertAlmostEqual(v["delta_T"][0, 1, 0], 0.2577206327103157)
        self.assertAlmostEqual(v["delta_T_se"][0, 1, 0], 0.06824791703473086)
        self.assertAlmostEqual(v["escape_se"][0, 3, 1], 0.03465823747006383)
        self.assertGreater(
            abs(
                np.linalg.norm(v["T_se"][0, 3, 1]) / (2 * np.pi) - v["escape_se"][0, 3, 1]
            ),
            0.005,
        )
        assert_allclose(
            v["T"][1, ..., 0] - v["flux"][1, ..., 0],
            abs(v["mean"][..., 3]) ** 2,
            atol=2e-16,
        )
        assert_allclose(v["width_se"], v["escape_se"] * v["spacing"])
        assert_allclose(v["mean_sd"], np.sqrt(18) * v["mean_se"])
        self.assertEqual(result.point_status("phase")[0, 0, 2], "zero_mean")

    def test_unmeasured_pairs_columns_and_paired_density_reference(self):
        run = self.save(3, energies=(0.0, 9.0))
        for request in (dict(columns=(1,)), dict(pairs=((1, 0, 0, 0),))):
            with self.assertRaisesRegex(ValueError, "Unmeasured"):
                infer(run, **request)
        result = infer(run)
        self.assertTrue(np.isfinite(result.values["escape"]).all())
        assert_array_equal(
            result.point_status("width")[..., 1], "outside_density_support"
        )
        self.e = Poisson(num_majoranas=6, eigvec_ensemble_flag="GSE", seed=231)
        paired = infer(self.save(3, energies=(0.0,)))
        self.assertEqual(paired.details["multiplicity"], 2)
        self.assertEqual(
            paired.values["spacing"][0], 2 * self.e.spectral_radius / self.e.dimension
        )

    def test_pairing_independence_and_conditional_reference(self):
        run = self.save(7)
        ref = self.save(5, stream=1)
        joint = infer(run, contrast=(3, 1))
        fixed = infer(run, contrast=(3, 1), conditional=True)
        assert_array_equal(joint.values["delta_T"], fixed.values["delta_T"])
        assert_array_equal(fixed.values["delta_T_se"], joint.values["T_se"][:, 3])
        self.assertGreater(
            np.max(abs(joint.values["delta_T_se"] - fixed.values["delta_T_se"])), 0.001
        )
        independent = infer(run, contrast=(3, 1), reference=ref)
        saved = api.load(api.attach(run, independent), store=self.store)
        self.assertEqual(saved.reference_ids, (ref.id,))
        self.assertEqual(saved.details["pairing"], "independent")
        assert_allclose(
            saved.values["delta_T_se"],
            np.hypot(joint.values["T_se"][:, 3], infer(ref).values["T_se"][:, 1]),
        )
        with self.assertRaisesRegex(ValueError, "matched"):
            infer(run, contrast=(3, 1), reference=self.save(6))

    def test_partial_failures_recompute_joint_membership(self):
        original = solves._solve
        count = 0

        def fail_first(factor, rhs, probe, name):
            nonlocal count
            count += 1
            if count <= 2:
                raise np.linalg.LinAlgError("injected")
            return original(factor, rhs, probe, name)

        with patch.object(solves, "_solve", side_effect=fail_first):
            run = self.save(3, energies=(0.31,), multipliers=(0.5, 1.0))
        result = infer(run, contrast=(1, 0))
        saved = api.load(api.attach(run, result), store=self.store)
        assert_array_equal(saved.values["retained"][:, 0], [2, 3])
        assert_array_equal(saved.values["delta_retained"], [2])
        self.assertTrue(np.isfinite(saved.values["delta_T"]).all())
        assert_array_equal(saved.point_status("delta_T_se")[0], "insufficient_deletions")
        a, b = run.amplitudes[1:, :, 0, 0].T
        assert_allclose(saved.values["delta_T"][:, 0, 0], deficit(b)[0] - deficit(a)[0])

    def test_kernel_variance_overlapping_and_disjoint_pairs(self):
        self.assertEqual(kernel_variance([1, -1, 1])[1], "insufficient_draws")
        for x in (
            np.array([1, -1, 1, -1]),
            np.array([0.21j, 0.18, 0.23 + 0.3j, -0.7j, 0.42 + 0.01j, 0.93]),
        ):
            n = len(x)

            def h(i, j, x=x):
                return 1 - (x[i] * x[j].conjugate()).real

            repeated = np.mean([h(i, j) ** 2 for i, j in permutations(range(n), 2)])
            shared = np.mean([h(i, j) * h(i, k) for i, j, k in permutations(range(n), 3)])
            disjoint = np.mean(
                [h(i, j) * h(k, f) for i, j, k, f in permutations(range(n), 4)]
            )
            variance = (2 * (repeated - disjoint) + 4 * (n - 2) * (shared - disjoint)) / (
                n * (n - 1)
            )
            actual, reason = kernel_variance(x)
            self.assertAlmostEqual(variance, actual, places=14)
            self.assertEqual(reason, "negative_variance" if variance < 0 else "ok")

    def test_all_probes_fail_without_discarding_numerical_parent(self):
        with patch.object(
            solves, "_solve", side_effect=np.linalg.LinAlgError("injected")
        ):
            run = self.save(3, energies=(0.12,), multipliers=(1.0,))
        result = infer(run)
        saved = api.load(api.attach(run, result), store=self.store)
        self.assertEqual(saved.retained, 0)
        assert_array_equal(saved.values["retained"], 0)
        assert_array_equal(saved.point_status("T"), "no_usable_draws")
        assert_array_equal(saved.point_status("phase"), "no_usable_draws")
        self.assertTrue(np.isfinite(saved.values["spacing"]).all())
