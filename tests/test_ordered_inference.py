from itertools import permutations
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from rmtpy import api
from rmtpy.ensembles import GUE
from rmtpy.families import correlations, enhancement
from rmtpy.inference.connected import covariance
from rmtpy.inference.grouped import covariance as grouped_covariance
from rmtpy.inference.grouped import jackknife


def physical(
    root, kind="correlations", *, indices=None, seed=231, ensemble=GUE, **settings
):
    h = ensemble(num_majoranas=8, seed=seed)
    parameters = dict(
        contacts=np.eye(h.dimension, 3),
        fields=("amplitudes",),
        coordinate="raw",
        multipliers=(0.5, 1.0),
        pairs=((0, 1, 1, 2), (1, 2, 0, 1), (0, 1, 0, 1)),
        directions=((0, 1), (1, 0)),
        gaps=(0.0, 0.375, 1.0) if kind == "correlations" else (0.0,),
        units="energy",
    )
    plan = api.plan(h, kind, sequence=h.sequence, measurements=parameters | settings)
    return api.save(
        api.sample(plan, indices=range(1, 11) if indices is None else indices, workers=1),
        store=root,
    )


def analysis(run, kind=None, **settings):
    return api.estimate(
        run,
        statistic=dict(kind=kind or run.plan.experiment, **settings),
        uncertainty="delete_group",
    )


def fixture(samples, *, multipliers=None):
    n, m, k, _, c, _ = samples.shape
    generation = GUE(num_majoranas=8, seed=231).sequence.generation
    slots = tuple(np.ndindex((c, c)))
    plan = SimpleNamespace(
        generation=generation,
        gaps=tuple(float(i) for i in range(k)),
        units="energy",
        center=0.0,
        loss=0.0,
        multipliers=tuple(float(i + 1) for i in range(m))
        if multipliers is None
        else tuple(multipliers),
        slots=slots,
        contacts=SimpleNamespace(
            channels=c, norms=np.ones(c), labels=tuple(map(str, range(c)))
        ),
        binding={"spacing": 1.0},
        measurement_id="0" * 64,
        directions=((0, 1), (2, 3), (1, 0)),
        pairs=((0, 1, 0, 1),),
    )
    return SimpleNamespace(
        id="1" * 64,
        plan=plan,
        valid=np.ones(n, dtype=bool),
        membership=tuple((231, 0, i + 1) for i in range(n)),
        amplitudes=samples.reshape(n, m, k, 2, c * c),
    )


class OrderedInference(TestCase):
    def test_small_samples_improper_offset_and_quartets(self):
        rng = np.random.default_rng(993)
        x = 0.3 + 0.2j + rng.normal(size=9) * 0.2
        y = 0.5 * x + 0.1j * rng.normal(size=9)
        for n in range(1, 10):
            z = correlations.statistics(x[:n], y[:n])
            self.assertEqual(np.isfinite(z["residual"]), n >= 4)
            self.assertEqual(np.isfinite(z["residual_se"]), n >= 6)
            self.assertEqual(np.isfinite(z["residual_plugin"]), n >= 2)
            if n >= 4:
                i, j, k, final = np.array(list(permutations(range(n), 4))).T
                p, q = x * y.conj(), x * y
                two = (p[i] * p[j].conj() + q[i] * q[j].conj()).real.mean()
                four = (x[i] * x[j].conj() * y[k] * y[final].conj()).real.mean()
                np.testing.assert_allclose(
                    [z["two"], z["four"]], [two, four], rtol=1.0e-13
                )

    def test_common_support_recomputed_and_exact_connected(self):
        x = 0.5 + np.arange(11) * 2.0**-53
        y = x[::-1].astype(complex) * 1j
        x[1] = np.nan
        y[7] = np.nan
        valid = np.isfinite(x * y)
        z = correlations.statistics(x, y)
        np.testing.assert_array_equal(z["labels"][valid], np.arange(9) % 3)
        self.assertEqual(z["retained"], 9)
        self.assertEqual(z["normal"], covariance(x, y, valid=valid)[0][0])
        self.assertEqual(
            z["residual"], correlations.statistics(x[valid], y[valid])["residual"]
        )
        self.assertGreater(z["imag_se"], 0)
        self.assertEqual(z["real_se"], 0)

    def test_scaled_ratio_and_influential_group(self):
        x = np.arange(6) / 8
        y = (5 - np.arange(6)) / 8
        z = enhancement.statistics(x, y, (x == 0) / 8)
        self.assertAlmostEqual(z["plugin"], 21)
        self.assertEqual(z["influential_group"], 0)
        self.assertEqual(z["minimum_denominator"], 0)
        self.assertTrue(np.isnan([z["se"], z["F"]]).all())
        for factor in (1.0e-80, 1.0e-155, 1.0e-200):
            r = enhancement.statistics(factor * x, factor * y, factor * x)
            np.testing.assert_allclose([r["plugin"], r["F"]], 1.0)
        np.testing.assert_allclose(
            enhancement.ratio(
                [1.0e-310, 1.0e303], [1.0e-310, 1.0e303], [1.0e-310, 1.0e303]
            ),
            1.0,
        )
        self.assertTrue(np.isnan(enhancement.ratio(1, 1, 0)))
        self.assertTrue(np.isnan(enhancement.statistics(x, y, 1.0e-155 * x)["plugin"]))

    def test_rotation_zero_numerator_and_se_overflow(self):
        a = np.tile([0.4, -0.4], 6)
        ratio = enhancement.statistics(np.cos(a), np.cos(a), np.sin(a))
        np.testing.assert_array_equal([ratio["F"], ratio["se"], ratio["plugin"]], 0.0)
        _, point, error = jackknife(
            1.0e308, np.repeat([0.0, 1.75e308], 3), np.ones(6, int)
        )
        self.assertTrue(np.isfinite(point))
        self.assertTrue(np.isnan(error))

    def test_unavailable_errors_and_failure_reasons(self):
        s = np.zeros((6, 1, 1, 2, 2, 2), complex)
        s[..., 0, 0] = np.arange(6)[:, None, None, None] / 8
        s[..., 1, 1] = 5 / 8 - s[..., 0, 0]
        s[0, ..., 0, 1] = 0.125
        run = fixture(s)
        for family in (correlations, enhancement):
            for n in range(7):
                sample = fixture(s[:n])
                sample.plan.directions = ((0, 1),)
                result = family.estimate(sample)
                for key, array in result.values.items():
                    self.assertEqual(result.point_status(key).shape, array.shape)
        f = enhancement.estimate(run, directions=((0, 1),))
        np.testing.assert_equal(f.point_status("F"), "zero_deleted_denominator")
        self.assertEqual(f.point_status("deleted")[0, 0, 0], "zero_deleted_denominator")
        np.testing.assert_equal(f.point_status("plugin"), "ok")
        np.testing.assert_allclose(f.values["denominator_fractions"].sum(axis=0), 1.0)
        np.testing.assert_allclose(f.values["largest_fraction"], 13 / 15)

    def test_paired_contrast_common_mask_with_missing_centers(self):
        samples = (
            np.random.default_rng(2).normal(size=(10, 2, 1, 2, 4, 4)).astype(complex)
        )
        samples[0, 0] = np.nan
        samples[-1, 1] = np.nan
        for family in (enhancement, correlations):
            full = family.estimate(fixture(samples), contrast=(1, 0))
            subset = family.estimate(fixture(samples[1:-1]), contrast=(1, 0))
            for key in full.values:
                if key.startswith("difference") and not key.endswith("labels"):
                    np.testing.assert_equal(full.values[key], subset.values[key])
            np.testing.assert_equal(full.values["difference_retained"], 8)

    def test_covariance_strengths_channels_and_scale(self):
        with TemporaryDirectory() as root:
            run = physical(root)
            f = analysis(run, "enhancement", contrast=(1, 0)).values
            z = analysis(run).values
        labels = f["labels"][:, 0, 0]
        p = f["pseudovalues"]
        cross = grouped_covariance(p[:, 0, 0], p[:, 1, 0], labels, labels)
        self.assertAlmostEqual(
            f["difference_se"][0] ** 2, (f["se"][:, 0] ** 2).sum() - 2 * cross
        )
        self.assertNotEqual(grouped_covariance(p[:, 0, 0], p[:, 0, 1], labels, labels), 0)
        self.assertNotEqual(f["mean_T_covariance"][0, 0], 0)
        with self.assertRaises(ValueError):
            grouped_covariance(p[:, 0, 0], p[:, 0, 1], labels, labels[::-1])
        np.testing.assert_allclose(z["normal"][:, 0, 2].real, f["denominator"][:, 0])

    def test_references_equal_independent_and_partial(self):
        with TemporaryDirectory() as root:
            run = physical(root)
            other = physical(root, seed=42)
            overlap = physical(root, indices=range(3, 8))
            for kind in ("correlations", "enhancement"):
                paired = analysis(run, kind, contrast=(1, 1))
                independent = analysis(run, kind, contrast=(1, 1), reference=other)
                fixed = analysis(
                    run, kind, contrast=(1, 1), reference=other, conditional=True
                )
                self.assertEqual(independent.reference_ids, (other.id,))
                self.assertTrue(fixed.details["conditional"])
                with self.assertRaises(ValueError):
                    analysis(run, kind, contrast=(1, 0), reference=overlap)
                key = "difference_" + ("se" if kind == "enhancement" else "real_se")
                np.testing.assert_equal(paired.values[key], 0)
                self.assertTrue((independent.values[key] > fixed.values[key]).all())
                for result in (paired, independent, fixed):
                    reopened = api.load(api.attach(run, result), store=root)
                    np.testing.assert_equal(result.values[key], reopened.values[key])
                    for field in result.payload:
                        self.assertEqual(
                            result.point_status(field).shape, result.payload[field].shape
                        )
