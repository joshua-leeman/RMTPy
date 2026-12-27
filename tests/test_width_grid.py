from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from rmtpy import api, ensemble_grid, sampling, solves
from rmtpy.families import widths
from tests.test_partial_widths_statistics import width_plan
from tests.test_width_inference import W


class WidthGrids(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.stat = dict(
            kind="widths",
            state=0,
            channel=0,
            edges=[0.0, 0.1, 0.4, 1.0, 2.0, 4.0],
            scale="mean",
        )

    def calculate(self, plan=None, n=7, **options):
        result = api.ensemble(
            plan or width_plan(),
            count=n,
            statistic=self.stat | options,
            store=self.store,
            scratch=self.work,
        )
        self.assertEqual(result, api.load(result.id, store=self.store))
        self.assertFalse(list(self.work.iterdir()))
        return result

    def example(self, data, scale, edge=1.0, **options):
        a = np.asarray(data, float)
        if a.ndim == 1:
            a = a[:, None]
        samples = np.zeros((len(a), 1, 2, 2))
        samples[:, 0, : a.shape[1], 0] = a
        with patch.object(widths, "intensities", side_effect=samples):
            return self.calculate(
                width_plan(10 * np.eye(4, 2)),
                n=len(a),
                scale=scale,
                state=list(range(a.shape[1])),
                edges=[0.0, edge],
                **options,
            )

    def test_refit_at_whole_draw_omissions(self):
        x = [[1, 1], [2, 2], [3, 4], [7, 8]]
        for scale, variance in (("mean", 1 / 64), (3.5, 11 / 192)):
            c = self.example(x, scale).values["density"]
            self.assertEqual(c["estimate"], [5 / 8])
            assert_allclose(c["se"][0] ** 2, variance, rtol=2e-15, atol=0)
        a = self.example([1, 2, 4, 8], "mean").values["density"]
        b = self.example([1, 2, 4, 8], 15 / 4).values["density"]
        self.assertEqual(a["estimate"], b["estimate"])
        self.assertNotEqual(a["se"], b["se"])

    def test_single_rounding_of_pooled_scale(self):
        e = 2.0**-52
        v = self.example([[1, 1 + e], [1, 1 + 2 * e], [2, 2]], "mean")
        self.assertEqual(v.values["density"]["se"], [0.0])
        v = self.example([[2.0**-1074, 0], [2, 2], [2, 2]], "mean")
        self.assertEqual(v.values["density"]["se_status"], ["ok"])
        v = self.example([[0, 1], [1, 1]], "mean", 2.0**-1025)
        self.assertEqual(v.values["density"]["se"], [2.0**1023])
        fitted = self.example([[0, 1], [1, 1]], "mean", 2.0**-1025, theory="finite_frame")
        self.assertEqual(fitted.values["difference"]["se"], [2.0**1023])

    def test_partial_and_total_paired_errors(self):
        p = width_plan(W, multipliers=(0.5, 1.5))
        obs = api.sample(p, indices=range(1, 10), workers=1).rows
        x = np.array([row.intensity[1, 0].sum() for row in obs])
        y = np.array([row.intensity[0, 1, 1] for row in obs])
        c = self.calculate(
            p,
            n=9,
            channel="total",
            strength=1,
            contrast=dict(state=1, channel=1, strength=0),
        )
        v = c.values["contrast_mean"]
        assert_allclose(v["estimate"], (x - y).mean(), rtol=2e-14)
        assert_allclose(v["se"], (x - y).std(ddof=1) / 3, rtol=2e-14)
        self.assertNotAlmostEqual(v["se"][0], (x - y[::-1]).std(ddof=1) / 3)

    def test_theory_refits_and_compatibility(self):
        for law in ("finite_frame", "porter_thomas"):
            fixed = self.calculate(scale="raw")
            model = dict(quantity="density", law=law)
            with patch.object(sampling, "draw", side_effect=AssertionError):
                comparison = api.predict(fixed, model=model, reference=None)
                key = api.attach(fixed, comparison)
                self.assertEqual(api.load(key, store=self.store), comparison)
            fitted = self.calculate(theory=law)
            self.assertTrue(any(x > 0 for x in fitted.values["prediction"]["se"]))
            with self.assertRaises(ValueError):
                api.predict(fitted, model=model, reference=None)
        nonorthogonal = self.calculate(width_plan(W), theory="finite_frame")
        self.assertEqual(
            nonorthogonal.values["prediction"]["status"], ["nonorthogonal_contacts"] * 5
        )
        self.assertTrue(
            all(x is not None for x in nonorthogonal.values["density"]["estimate"])
        )

    def test_losses_and_zero_widths(self):
        single = self.calculate(n=1)
        self.assertEqual(single.values["density"]["se"], [None] * 5)
        zero = width_plan(multipliers=(0.0,))
        raw = self.calculate(zero, scale="raw")
        self.assertEqual(raw.values["counts"]["estimate"], [7, 0, 0, 0, 0])
        fitted = self.calculate(zero)
        self.assertEqual(fitted.values["density"]["status"], ["zero_mean"] * 5)
        singular = self.example([0.0, 0.0, 1.0], "mean")
        self.assertEqual(singular.values["density"]["se_status"], ["zero_deleted_mean"])
        with patch.object(
            solves,
            "eigensystem",
            return_value=solves.Eigensystem(np.full(4, np.nan), None, 1, "solver_status"),
        ):
            failed = self.calculate(n=4)
        self.assertEqual(failed.metadata["retained"], 0)
        self.assertEqual(failed.values["counts"]["estimate"], [None] * 5)

    def test_selection_errors_before_work(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for options in (
                dict(edges=[0.0, 0.0]),
                dict(state=[1, 1]),
                dict(state=True),
                dict(state=2),
                dict(channel=2),
                dict(scale=-1),
                dict(contrast=dict(state=[0, 1], channel=0)),
                dict(theory="other"),
            ):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    self.calculate(**options)

    def test_corrupted_scale_and_density(self):
        result = self.calculate(scale=1.0)
        for field in ("scale", "density", "counts"):
            v = deepcopy(result.values)
            v[field]["estimate"][0] = -1.0
            with self.assertRaises(ValueError):
                ensemble_grid.validate(dict(metadata=result.metadata, values=v))
