import csv
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, solves
from rmtpy.families import width_statistics, widths
from tests.test_partial_widths_statistics import estimate, width_plan
from tests.test_width_recovery import guarded

EDGES = np.array([0.0, 0.1, 0.4, 1.0, 2.0, 4.0])
EXPONENTS = (0, -300, 300)


def moments(x, y=None):
    with localcontext() as context:
        context.prec = 100
        data = [Decimal(v) for v in x]
        if y is not None:
            data = [u - Decimal(v) for u, v in zip(data, y, strict=True)]
        n = len(data)
        mean = sum(data) / n
        variance = sum((v - mean) ** 2 for v in data) / (n - 1)
        return [float(mean), float(variance.sqrt()), float((variance / n).sqrt())]


def check_moments(view, x, paired=None):
    prefix = "" if paired is None else "contrast_"
    for name, target in zip(
        ("mean", "mean_spread", "mean_se"), moments(x, paired), strict=True
    ):
        assert_array_equal(view.point_status(prefix + name), ["ok"])
        assert_allclose(view.values[prefix + name], target, atol=0, rtol=2e-12)
    if paired is None and view.details["scale"] == "mean":
        assert_array_equal(view.values["scale_se"], view.values["mean_se"])


class WidthPrecision(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def save(self, plan, n):
        return api.save(
            api.sample(plan, indices=range(1, n + 1), workers=1), store=self.root
        )

    def controlled(self, data, *, multiplier=1.0):
        plan = width_plan(states=(0,), multipliers=(multiplier,))
        values = np.asarray(data, dtype=float)[:, None, None, :]
        with patch.object(widths, "intensities", side_effect=values):
            return self.save(plan, len(values))

    def test_reopened_coordinate_channels_scale_as_amplitude_squared(self):
        plan = width_plan(multipliers=tuple(2.0**p for p in EXPONENTS))
        key = self.save(plan, 18).id
        with guarded():
            run = api.load(key, store=self.root)
            assert_array_equal(run.membership, [(231, 0, i) for i in range(1, 19)])
            for i, p in enumerate(EXPONENTS):
                cfg = dict(
                    state=0,
                    channel=0,
                    strength=i,
                    edges=EDGES,
                    contrast=dict(state=0, channel=1, strength=i),
                )
                view = estimate(run, **cfg)
                raw = run.intensity[:, i, 0, :]
                assert_array_equal(raw, np.ldexp(run.intensity[:, 0, 0, :], 2 * p))
                check_moments(view, raw[:, 0])
                check_moments(view, raw[:, 0], raw[:, 1])
                assert_array_equal(view.values["counts"], [2, 5, 3, 5, 3])
                if i == 0:
                    unit = view
                for name in (
                    "density",
                    "density_se",
                    "contrast_density",
                    "contrast_density_se",
                ):
                    assert_array_equal(view.values[name], unit.values[name])
                reopened = api.load(api.attach(run, view), store=self.root)
                self.assertEqual(view.details, reopened.details)
                for name, values in view.values.items():
                    assert_array_equal(reopened.values[name], values)
                    assert_array_equal(
                        reopened.point_status(name), view.point_status(name)
                    )

    def test_nearly_equal_channels_and_signed_paired_draws(self):
        for p in EXPONENTS:
            common = np.ldexp(np.full(4, 0.25), 2 * p)
            nearby = common + np.spacing(common) * [1, -1, 2, -3]
            run = self.controlled(np.column_stack([common, nearby]), multiplier=2.0**p)
            view = estimate(
                run, state=0, channel=0, edges=EDGES, contrast=dict(state=0, channel=1)
            )
            check_moments(view, common, nearby)
            assert_array_equal(view.values["mean_se"], [0.0])
            assert_array_equal(view.point_status("mean_se"), ["ok"])
            self.assertGreater(view.values["contrast_mean_se"][0], 0)
        for data, multiplier in (
            ([[0.5, 0], [2.0**-60, 0], [0, 0.5]], 1.0),
            ([[2.0**100, 1], [2.0**100, 2]], 2.0**50),
        ):
            run = self.controlled(data, multiplier=multiplier)
            view = estimate(
                run, state=0, channel=0, edges=EDGES, contrast=dict(state=0, channel=1)
            )
            x, y = np.array(data).T
            check_moments(view, x, y)

    def test_raw_density_and_theory_deletions_recover_inverse_units(self):
        plan = width_plan(multipliers=tuple(2.0**p for p in EXPONENTS))
        run = self.save(plan, 18)
        for i, p in enumerate(EXPONENTS):
            cfg = dict(
                state=0, channel=0, strength=i, scale="raw", edges=np.ldexp(EDGES, 2 * p)
            )
            view = estimate(run, **cfg)
            curve = api.predict(run, model=dict(cfg, law="finite_frame"), reference=None)
            if i == 0:
                unit = view.values["density_se"]
                self.assertGreater(unit[0], 0)
            for values, name in (
                (view.values, "density_se"),
                (curve.values, "difference_se"),
            ):
                assert_allclose(np.ldexp(values[name], 2 * p), unit, atol=0, rtol=2e-12)
            assert_array_equal(curve.values["density_se"], 0)

    def test_one_draw_failed_draw_and_zero_widths(self):
        failed = solves.Eigensystem(np.full(4, np.nan), None, 17, "solver_status")
        original = solves.eigensystem

        def fail_second(matrix, *, vectors):
            return failed if solve.call_count == 2 else original(matrix, vectors=vectors)

        with patch.object(solves, "eigensystem", side_effect=fail_second) as solve:
            run = self.save(width_plan(), 2)
        single = estimate(run, state=0, channel=0, edges=EDGES)
        self.assertEqual(single.retained, 1)
        self.assertEqual(single.details["invalid_by_reason"], {"solver_status": 1})
        assert_array_equal(single.point_status("mean"), ["ok"])
        for name in ("mean_spread", "mean_se", "scale_se", "density_se"):
            assert_array_equal(single.point_status(name), "insufficient_draws")
        run = self.save(width_plan(multipliers=(0.0,)), 3)
        zero = estimate(run, state=0, channel=0, edges=EDGES)
        self.assertEqual(zero.details["zeros"], 3)
        assert_array_equal(zero.point_status("density_se"), "zero_mean")
        check_moments(zero, np.zeros(3))
        raw = estimate(run, state=0, channel=0, edges=EDGES, scale="raw")
        assert_array_equal(raw.values["counts"], [3, 0, 0, 0, 0])
        assert_array_equal(raw.values["density_se"], 0)

    def test_mean_and_deletions_survive_sum_overflow(self):
        data = np.array([1e308, 1.2e308, 1.4e308])
        run = self.controlled(np.column_stack((data, np.zeros(3))), multiplier=1.3e154)
        view = estimate(run, state=0, channel=0, edges=[0, 0.95, 1.05, 2])
        check_moments(view, data)
        assert_array_equal(view.values["counts"], [1, 1, 1])
        assert_array_equal(view.values["density_se"], 0)
        assert_array_equal(view.point_status("density_se"), "ok")
        tiny = np.finfo(float).smallest_subnormal
        deleted = width_statistics._deleted_means(np.array([1e308, tiny, tiny]))
        assert_array_equal(deleted, [tiny, 5e307, 5e307])

    def test_out_of_range_fields_are_individually_unavailable(self):
        run = self.controlled([[1.5e308, 0], [0, 1.5e308]], multiplier=1.3e154)
        view = estimate(
            run,
            state=0,
            channel=0,
            edges=EDGES,
            scale="raw",
            contrast=dict(state=0, channel=1),
        )
        key = api.attach(run, view)
        with guarded(render=True):
            saved = api.load(key, store=self.root)
            assert_array_equal(
                saved.point_status("contrast_mean_spread"), ["unrepresentable"]
            )
            assert_allclose(saved.values["contrast_mean_se"], 1.5e308, rtol=2e-12, atol=0)
            assert_array_equal(saved.point_status("contrast_mean_se"), ["ok"])
            path = self.root / "errors.csv"
            api.export(saved, selection="values_and_errors", destination=path)
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    self.assertEqual(row["contrast_mean_spread"], "")
                    self.assertEqual(
                        row["contrast_mean_spread_status"], "unrepresentable"
                    )
                    self.assertEqual(
                        float(row["contrast_mean_se"]),
                        saved.values["contrast_mean_se"][0],
                    )
        tiny = np.finfo(float).smallest_subnormal
        run = self.controlled([[tiny, 0], [0, 0], [0, 0]])
        view = estimate(run, state=0, channel=0, edges=EDGES)
        self.assertEqual(view.details["reason"], "unrepresentable_mean")
        for name in ("mean", "mean_se", "scale_se"):
            assert_array_equal(view.point_status(name), ["unrepresentable"])
        assert_array_equal(view.values["mean_spread"], [tiny])
        raw = estimate(run, state=0, channel=0, edges=[0, tiny, 1], scale="raw")
        assert_array_equal(raw.values["counts"], [2, 1])
        assert_array_equal(raw.point_status("density"), ["unrepresentable", "ok"])
        assert_array_equal(raw.point_status("density_se"), ["unrepresentable", "ok"])
        api.load(api.attach(run, raw), store=self.root)
