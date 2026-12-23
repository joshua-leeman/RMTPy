from fractions import Fraction
from math import hypot, sqrt, tau
from unittest import TestCase

import numpy as np

from rmtpy.families import correlations, enhancement
from rmtpy.inference import grouped
from rmtpy.inference.connected import covariance
from tests.test_ordered_inference import fixture


def panel(a, b, *off_diagonals, rotated=False):
    samples = np.empty((len(a), len(off_diagonals), 1, 2, 2, 2), complex)
    samples[..., 0, 0] = a[:, None, None, None]
    samples[..., 1, 1] = b[:, None, None, None]
    for i, z in enumerate(off_diagonals):
        samples[:, i, ..., 0, 1] = z[:, None, None]
        samples[:, i, ..., 1, 0] = (1j * z if rotated else z)[:, None, None]
    run = fixture(samples)
    run.plan.directions = ((0, 1),)
    run.plan.contact_record = "identical"
    run.plan.binding.update(shift=0.0, energies=(0.0,))
    return run


def variance(z):
    n = len(z)
    total = Fraction()
    for component in (z.real, z.imag):
        x = list(map(Fraction, component))
        mean = sum(x) / n
        total += sum((v - mean) ** 2 for v in x)
    return total / (n - 1)


def grouped_estimates(statistic, n, groups):
    indices = np.arange(n)
    full = statistic(indices)
    weights, pseudo = [], []
    for group in range(min(n, groups)):
        retained = indices[indices % groups != group]
        weight = Fraction(n - len(retained), n)
        weights.append(weight)
        pseudo.append((full - (1 - weight) * statistic(retained)) / weight)
    center = sum(w * p for w, p in zip(weights, pseudo, strict=True))
    spread = sum(w * (p - center) ** 2 for w, p in zip(weights, pseudo, strict=True))
    return full, center, pseudo, sqrt(spread / (len(weights) - 1))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=0, equal_nan=False)


class PairedPrecision(TestCase):
    def test_conjugated_row_and_rotated_direction(self):
        r = np.repeat([-0.5, 0.5], 3)
        for rotated in (False, True):
            for delta in (0.0, 2.0**-8, 2.0**-28, 2.0**-80, 2.0**-500):
                with self.subTest(rotated=rotated, delta=delta):
                    z = r + 0.5j * delta
                    changed = z.copy()
                    changed[0] = changed[0].conjugate()
                    b = (0.5 + 0.5j if rotated else 0.5j) * r
                    run = panel(0.5j * r, b, z, changed, rotated=rotated)
                    pair = (0, 1, 1, 0) if rotated else (0, 1, 0, 1)
                    c = correlations.estimate(run, pairs=(pair,), contrast=(1, 0)).values
                    u = delta**2
                    sign = -1j if rotated else 1
                    check(c["difference"], sign * u / 6)
                    part = "imag_se" if rotated else "real_se"
                    check(c["difference_" + part], u / 6)
                    check(c[part][1], u / 6)
                    check(c["normal_plugin_" + part][1], u / 8)
                    f = enhancement.estimate(run, contrast=(1, 0)).values
                    factor = sqrt(2) if rotated else 1
                    full = -factor * 5 * u / (4 * (9 + 5 * u))
                    deletion = -factor * 3 * u / (4 * (4 + 3 * u))
                    corrected = 3 * full - 4 * deletion / 3
                    check(f["difference_plugin"], full)
                    check(f["difference"], corrected)
                    check(f["difference_se"], 2 * abs(deletion) / 3)
                    check(f["bias"][1], full - corrected)
                    check(f["difference_deleted"][:, 0], [0, deletion, deletion])

    def test_weighted_cancellation_across_groups(self):
        r = np.repeat([-0.25, 0.25], 3)
        for power in (28, 80, 240):
            with self.subTest(power=power):
                delta = 2.0**-power
                u = Fraction(delta) ** 2
                left = r * (1 + 1j * delta * np.tile([3, 0, 0], 2))
                right = r * (1 + 1j * delta * np.tile([1, 2, 2], 2))
                run = panel(r, (1 + 1j) * r, right, left)
                result = enhancement.estimate(run, contrast=(1, 0)).values
                full = 1 / (1 + 3 * u)
                first = 1 - 1 / (1 + 4 * u)
                others = 1 / (1 + 9 * u / 2) - 1 / (1 + 5 * u / 2)
                contrast = -2 * (first + 2 * others) / 3
                bias = 2 * ((1 + 2 / (1 + 9 * u / 2)) / 3 - full)
                check(result["bias"][1], sqrt(2) * bias)
                check(result["difference_plugin"], 0)
                check(result["difference"], sqrt(2) * contrast)
                check(result["difference_se"], sqrt(2) * 2 * abs(first - others) / 3)
                swapped = enhancement.estimate(run, contrast=(0, 1)).values
                fixed = enhancement.estimate(
                    run, contrast=(1, 0), conditional=True
                ).values
                np.testing.assert_equal(swapped["difference"], -result["difference"])
                np.testing.assert_equal(swapped["difference_se"], result["difference_se"])
                np.testing.assert_equal(fixed["difference"], result["difference"])
                np.testing.assert_equal(fixed["difference_se"], result["se"][1])

    def test_exact_zero_after_reassigning_distinct_groups(self):
        r = np.repeat([-0.25, 0.25], 3)
        x = r * (1 + 1j * np.tile([1, 2, 4], 2))
        y = x[[1, 2, 0, 4, 5, 3]]
        run = panel(r, (1 + 1j) * r, x, y)
        result = enhancement.estimate(run, contrast=(1, 0)).values
        check(result["difference"], 0)
        check(result["difference_plugin"], 0)
        self.assertGreater(result["difference_se"].item(), 0)

    def test_unequal_and_singleton_groups(self):
        r = np.arange(-3, 4) / 16
        z = r + 1j * 2.0**-80
        z[1] = z[1].conjugate()
        run = panel(r, r, r, z)
        for groups in (3, 4, 7, 9):
            with self.subTest(groups=groups):
                settings = dict(groups=groups, contrast=(1, 0))
                c = correlations.estimate(run, **settings).values
                f = enhancement.estimate(run, **settings).values
                delta, _, pseudo, se = grouped_estimates(
                    lambda i: variance(z[i]) - variance(r[i]), len(r), groups
                )
                check(c["difference"], float(delta))
                check(c["difference_real_se"], se)
                check(
                    c["difference_real_pseudovalues"][:7, 0, 0], list(map(float, pseudo))
                )
                plugin, corrected, pseudo, se = grouped_estimates(
                    lambda i: variance(r[i]) / variance(z[i]) - 1, len(r), groups
                )
                check(f["difference_plugin"], float(plugin))
                check(f["difference"], float(corrected))
                check(f["difference_se"], se)
                check(f["difference_pseudovalues"][:7, 0], list(map(float, pseudo)))
                check(f["bias"][1], float(plugin - corrected))
                if groups >= len(r):
                    _, errors = covariance(z, z)
                    check(c["real_se"][1], errors[0, 0])
                    check(c["normal_plugin_real_se"][1], errors[1, 0])

    def test_independent_and_fixed_reference_errors(self):
        r = np.repeat([-0.25, 0.25], 3)
        delta = 2.0**-80
        target, reference = [
            panel(r, r, r + 1j * factor * delta * (np.arange(6) == 0))
            for factor in (2, 1)
        ]
        reference.membership = tuple((231, 1, i + 1) for i in range(len(r)))
        reference.id = "2" * 64
        for family, key in ((correlations, "real_se"), (enhancement, "se")):
            with self.subTest(family=family.__name__):
                options = dict(reference=reference, contrast=(0, 0))
                independent = family.estimate(target, **options)
                fixed = family.estimate(target, conditional=True, **options)
                self.assertEqual(independent.details["pairing"], "independent")
                u = delta**2
                if family is correlations:
                    point, target_se, reference_se = u / 2, 4 * u / 6, u / 6
                else:
                    point, target_se, reference_se = -8 * u, 8 * u, 2 * u
                check(independent.values["difference"], point)
                check(fixed.values["difference"], point)
                check(
                    independent.values["difference_" + key],
                    hypot(target_se, reference_se),
                )
                check(fixed.values["difference_" + key], target_se)

    def test_covariance_of_normal_and_anomalous_components(self):
        r = np.repeat([-0.25, 0.25], 3)
        delta = 2.0**-120
        z = r + 1j * delta * (np.arange(6) == 0)
        result = correlations.statistics(z, (1 + 1j) * r)
        for prefix, sign in (("", 1), ("anomalous_", -1)):
            for plugin in (False, True):
                key = prefix
                if plugin:
                    key = (prefix or "normal_") + "plugin_"
                error = delta / (24 if plugin else 18)
                check(result[key + "real_se"], error)
                check(result[key + "imag_se"], error)
                check(result[key + "real_imag_covariance"], sign * error**2)

    def test_residual_bias_before_rounding(self):
        delta = 2.0**-80
        x = np.array([-2 + 1j * delta, -2, -2, 1])
        y = np.array([-1, 0, 0, 1])
        result = correlations.statistics(x, y)
        self.assertEqual(result["residual"], result["residual_plugin"])
        check(result["residual_bias"], -2 * delta**2 / 9)
        self.assertTrue(np.isnan(result["residual_se"]))

    def test_measured_scale_errors_and_covariance(self):
        r = np.repeat([-0.25, 0.25], 3)
        delta = 2.0**-80
        t = r + 1j * delta * np.tile([1, 0, 0], 2)
        result = enhancement.estimate(panel(t, 1j * t, r)).values
        u = delta**2
        check(result["se"], 8 * u / 3)
        labels = result["labels"][:, 0, 0]
        scale_labels = result["T_labels"][:, 0]

        def cross(field):
            return grouped.covariance(
                result[field][:, 0, 0],
                result["mean_T_" + field][:, 0],
                labels,
                scale_labels,
            )

        check(cross("pseudovalues"), 0)
        check(cross("deviations"), -8 * u**2 / 27)
        for suffix, error in (("", u / 9), ("_plugin", u / 6)):
            check(result["T" + suffix + "_se"], error)
            check(result["mean_T" + suffix + "_se"], error)
            check(result["sum_T" + suffix + "_se"], 2 * error)
            check(result["width" + suffix + "_se"], 2 * error / tau)
            check(result["mean_T" + suffix + "_covariance"], -error * 8 * u / 3)

    def test_small_denominator_and_representability(self):
        r = np.repeat([-0.25, 0.25], 3)
        for power in (0, 510, 600):
            with self.subTest(power=power):
                scale = 2.0**-power
                result = enhancement.statistics(scale * r, scale * r, scale * r)
                check(
                    [result["plugin"], result["F"], result["se"], result["bias"]],
                    [1, 1, 0, 0],
                )
        z = (r + 1j * 2.0**-80 * (np.arange(6) == 0)) * 2.0**-510
        f = enhancement.estimate(panel(r, r, r * 2.0**-510, z), contrast=(1, 0)).values
        check(f["difference_se"], 2.0**861)
        self.assertTrue((f["denominator"] > 0).all())
        first_row = np.arange(6) == 0
        z = r + 1j * 2.0**-530 * first_row
        c = correlations.estimate(panel(r, r, r, z), contrast=(1, 0))
        for key in ("difference", "difference_real_se"):
            self.assertEqual(c.values[key].item(), 2.0**-1060 / 6)

        z = r + 1j * 2.0**-550 * first_row
        c = correlations.estimate(panel(r, r, r, z), contrast=(1, 0))
        for key, reason in (("difference", "change"), ("difference_real_se", "error")):
            self.assertTrue(np.isnan(c.values[key].item()))
            self.assertEqual(c.point_status(key).item(), "unrepresentable_" + reason)
        self.assertEqual(c.point_status("real_se")[1].item(), "unrepresentable_error")
        ratio = enhancement.estimate(panel(r, r, r, z), contrast=(1, 0))
        self.assertEqual(
            ratio.point_status("difference").item(), "unrepresentable_change"
        )
        self.assertEqual(
            ratio.point_status("difference_se").item(), "unrepresentable_error"
        )
        self.assertEqual(ratio.point_status("bias")[1].item(), "unrepresentable_bias")

    def test_grouped_errors_of_distinct_and_plugin_contractions(self):
        r = np.repeat([-0.25, 0.25], 4)
        delta = 2.0**-80
        x = r + 1j * delta * np.array([-1, 0, 0, 0, 1, 0, 0, 0])
        result = correlations.statistics(x, r, groups=4)
        scale = (0.25 * delta) ** 2
        check(result["intensity_se"], 0)
        for field in ("gaussian", "residual"):
            check(result[field + "_se"], scale / 15)
            check(result[field + "_plugin_se"], 6 * scale / 25)

    def test_vanishing_bias_with_distinct_irrational_deletions(self):
        r = np.repeat([-0.125, 0.125], 3)
        a = r * np.tile([2, 3, 4], 2)
        result = enhancement.statistics(a, (1 + 1j) * a, r)
        check(result["pseudovalues"], sqrt(2) * np.array([4, 9, 16]))
        check(result["F"], 29 * sqrt(2) / 3)
        check(result["bias"], 0)
        left = r * np.tile([1, 2, 1], 2)
        right = r * np.tile([1, 2, 2], 2)
        run = panel(r, (1 + 1j) * r, right, left)
        contrast = enhancement.estimate(run, contrast=(1, 0)).values
        check(contrast["F"], 3 * sqrt(2) / 10)
        check(contrast["difference_plugin"], sqrt(2) / 6)
        check(contrast["difference"], 0)
        check(contrast["difference_se"], sqrt(0.26))
