import csv
import json
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling, solves
from rmtpy.families import correlations, enhancement, transmission
from rmtpy.sweep_plots import display
from tests.test_ordered_inference import analysis, fixture, physical


def variance(values):
    n = len(values)
    squares = sum(
        (Fraction(x) - Fraction(y)) ** 2
        for component in (values.real, values.imag)
        for x, y in combinations(component, 2)
    )
    return squares / (n * (n - 1))


def point(samples, kind):
    aa, bb, ab = samples.T
    v = variance(ab)
    if kind == "correlations":
        return Decimal(v.numerator) / v.denominator
    squared = variance(aa) * variance(bb) / v**2
    return (Decimal(squared.numerator) / squared.denominator).sqrt()


def deletions(samples, kind, groups):
    full = point(samples, kind)
    n = len(samples)
    labels = np.arange(n) % groups
    weights, pseudo = [], []
    for g in range(groups):
        retained = samples[labels != g]
        size = n - len(retained)
        weights.append(Decimal(size) / n)
        pseudo.append((n * full - len(retained) * point(retained, kind)) / size)
    center = sum(w * p for w, p in zip(weights, pseudo, strict=True))
    deviations = [
        (p - center) * (w / (groups - 1)).sqrt()
        for w, p in zip(weights, pseudo, strict=True)
    ]
    return center if kind == "enhancement" else full, deviations


def reference(left, right, kind, *, groups=3, independent=False, conditional=False):
    with localcontext(prec=120):
        a, x = deletions(left, kind, groups)
        b, y = deletions(right, kind, groups)
        if conditional:
            values = x
        elif independent:
            values = x + y
        else:
            values = [i - j for i, j in zip(x, y, strict=True)]
        return float(a - b), float(sum(z**2 for z in values).sqrt())


def slots(run, m, a=1, b=2):
    indices = [run.plan.slots.index(slot) for slot in ((a, a), (b, b), (a, b))]
    return run.amplitudes[:, m, 0, 0][:, indices]


def paired_fields(kind):
    return (
        "difference",
        "difference_real_se" if kind == "correlations" else "difference_se",
    )


def check_values(result, expected):
    for field, target in zip(paired_fields(result.kind), expected, strict=True):
        np.testing.assert_equal(result.point_status(field), "ok")
        np.testing.assert_allclose(result.values[field], target, rtol=5e-10, atol=0)


class PairedReuse(TestCase):
    def test_pooled_reopen_contrasts_and_views(self):
        settings = dict(
            gaps=(0.0,),
            multipliers=(1.0, 1.0 + 2**-52),
            pairs=((1, 2, 1, 2),),
            directions=((1, 2),),
        )
        with TemporaryDirectory() as folder:
            store = Path(folder)
            odd = physical(store, indices=range(1, 10, 2), **settings)
            even = physical(store, indices=range(2, 10, 2), **settings)
            with (
                patch.object(sampling, "draw", side_effect=AssertionError),
                patch.object(transmission, "measure", side_effect=AssertionError),
                patch.object(solves, "eigensystem", side_effect=AssertionError),
                patch.object(solves, "amplitudes", side_effect=AssertionError),
            ):
                parent = api.save(api.pool((even, odd)), store=store)
                run = api.load(parent.id, store=store)
                self.assertEqual(run.parents, (even.id, odd.id))
                self.assertEqual(run.membership, tuple((231, 0, i) for i in range(1, 10)))
                np.testing.assert_equal(run.amplitudes[::2], odd.amplitudes)
                np.testing.assert_equal(run.amplitudes[1::2], even.amplitudes)
                for kind in ("correlations", "enhancement"):
                    with self.subTest(kind=kind):
                        expected = reference(slots(run, 1), slots(run, 0), kind)
                        measure = analysis(run, kind, contrast=(1, 0))
                        key = api.attach(run, measure)
                        result = api.load(key, store=store)
                        self.assertEqual((result.id, result.parent_id), (key, parent.id))
                        self.assertEqual(
                            result.calculation_digest, measure.calculation_digest
                        )
                        self.assertEqual(result.membership, run.membership)
                        np.testing.assert_equal(
                            result.values["difference_labels"].ravel(), np.arange(9) % 3
                        )
                        check_values(measure, expected)
                        check_values(result, expected)
                        self.check_exports(store, result)

    def check_exports(self, store, result):
        path = store / (result.kind + ".csv")
        api.export(result, selection="all_series", destination=path)
        with path.open() as stream:
            rows = {row["field"]: row for row in csv.DictReader(stream)}
        for name in paired_fields(result.kind):
            row = rows[name]
            self.assertEqual(
                (row["parent"], row["result"]), (result.parent_id, result.id)
            )
            self.assertEqual(row["status"], "ok")
            self.assertEqual(complex(row["value"]), result.values[name].item())
        options = (
            dict(opening=1)
            if result.kind == "correlations"
            else dict(horizontal="transmission")
        )
        data = display(result, **options)
        if result.kind == "correlations":
            np.testing.assert_equal(
                data["normal_y"], 3 * result.values["normal"][1, :, 0].real
            )
            np.testing.assert_equal(
                data["normal_y_se"], 3 * result.values["real_se"][1, :, 0]
            )
        else:
            np.testing.assert_equal(data["F_y"], result.values["F"][:, 0])
            np.testing.assert_equal(data["F_x"], result.values["mean_T"])
            np.testing.assert_equal(data["F_y_se"], result.values["se"][:, 0])
        path = store / (result.kind + "-display.csv")
        api.export(result, selection="display", destination=path, **options)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(data["fields"]) * len(result.times))
            for row in rows:
                name, i = row["field"], int(row["point"])
                self.assertEqual(row["result"], result.id)
                self.assertEqual(
                    json.loads(row["support"]),
                    [[list(k), j % 3] for j, k in enumerate(result.membership)],
                )
                self.assertEqual(float(row["displayed_se"]), data[name + "_y_se"][i])
                self.assertEqual(float(row["displayed"]), data[name + "_y"][i])

    def test_independent_stream_and_fixed_reference(self):
        with TemporaryDirectory() as store:
            run = physical(
                store,
                indices=range(1, 10),
                gaps=(0.0,),
                pairs=((1, 2, 1, 2),),
                directions=((1, 2),),
            )
            plan = replace(run.plan, sequence=replace(run.plan.sequence, stream=1))
            other = api.save(
                api.sample(plan, indices=range(1, 8), workers=1), store=store
            )
            for kind in ("correlations", "enhancement"):
                for fixed in (True, False):
                    expected = reference(
                        slots(run, 1),
                        slots(other, 0),
                        kind,
                        independent=True,
                        conditional=fixed,
                    )
                    measure = analysis(
                        run, kind, contrast=(1, 0), reference=other, conditional=fixed
                    )
                    result = api.load(api.attach(run, measure), store=store)
                    self.assertEqual(result.reference_ids, (other.id,))
                    self.assertEqual(result.details["pairing"], "independent")
                    np.testing.assert_equal(
                        result.values["difference_sizes"].ravel(), [3, 3, 3]
                    )
                    np.testing.assert_equal(
                        result.values["reference_sizes"].ravel(), [3, 2, 2]
                    )
                    check_values(result, expected)

    def test_unequal_group_deletions_use_joint_support(self):
        data = np.zeros((9, 2, 1, 2, 2, 2), complex)
        r = np.arange(-4, 5)[:, None, None, None] / 16
        data[..., 0, 0] = 0.5j * r
        data[..., 1, 1] = (0.5 + 0.5j) * r
        data[..., 0, 1] = r + 1j * 2**-31
        data[0, 1, ..., 0, 1] = data[0, 1, ..., 0, 1].conj()
        data[1, 0, ..., 0, 1] = np.nan
        data[7, 1, ..., 0, 1] = np.nan
        run = fixture(data)
        run.plan.directions = ((0, 1),)
        labels = np.array([0, -1, 1, 2, 0, 1, 2, -1, 0])
        left, right = (slots(run, m, 0, 1)[labels >= 0] for m in (1, 0))
        for family in (correlations, enhancement):
            for fixed in (True, False):
                result = family.estimate(run, contrast=(1, 0), conditional=fixed)
                with self.subTest(kind=result.kind, conditional=fixed):
                    expected = reference(left, right, result.kind, conditional=fixed)
                    np.testing.assert_equal(result.values["retained"], 8)
                    for name in ("difference", "reference"):
                        np.testing.assert_equal(
                            result.values[name + "_labels"].ravel(), labels
                        )
                        np.testing.assert_equal(
                            result.values[name + "_sizes"].ravel(), [3, 2, 2]
                        )
                    check_values(result, expected)

    def test_no_joint_support_is_not_a_zero_contrast(self):
        data = np.random.default_rng(12).normal(size=(8, 2, 1, 2, 2, 2)).astype(complex)
        data[:4, 0, ..., 0, 1] = np.nan
        data[4:, 1, ..., 0, 1] = np.nan
        run = fixture(data)
        run.plan.directions = ((0, 1),)
        for family in (correlations, enhancement):
            for fixed in (True, False):
                result = family.estimate(run, contrast=(1, 0), conditional=fixed)
                np.testing.assert_equal(result.values["retained"], 4)
                np.testing.assert_equal(result.values["difference_retained"], 0)
                np.testing.assert_equal(result.values["difference_labels"], -1)
                for key in paired_fields(result.kind):
                    self.assertTrue(np.isnan(result.values[key]).all())
                    np.testing.assert_equal(result.point_status(key), "no_usable_draws")

    def test_each_statistic_requires_its_own_slots(self):
        data = (
            np.random.default_rng(53).normal(size=(10, 2, 1, 2, 2, 2)).astype(complex) / 8
        )
        data[:, :, :, 1] = data[:, :, :, 0]
        data[0, 1, ..., 1, 1] = np.nan
        data[4, 0, ..., 0, 1] = np.nan
        run = fixture(data)
        c = correlations.estimate(run, contrast=(1, 0))
        f = enhancement.estimate(run, directions=((0, 1),), contrast=(1, 0))
        np.testing.assert_equal(c.values["retained"].ravel(), [9, 10])
        np.testing.assert_equal(f.values["retained"].ravel(), [9, 9])
        for result, missing in ((c, [4]), (f, [0, 4])):
            rows = np.delete(np.arange(10), missing)
            left, right = (slots(run, m, 0, 1)[rows] for m in (1, 0))
            np.testing.assert_equal(result.values["difference_retained"], len(rows))
            check_values(result, reference(left, right, result.kind))
        np.testing.assert_equal(
            np.isfinite(f.values["mean_T_covariance"]).ravel(), [False, True]
        )
        np.testing.assert_equal(display(f)["F_visible"], [True, True])
        np.testing.assert_equal(
            display(f, horizontal="transmission")["F_visible"], [False, True]
        )

    def test_failed_deletion_preserves_the_paired_plugin(self):
        data = np.zeros((6, 2, 1, 2, 2, 2), complex)
        r = np.arange(6)[:, None, None, None] / 16
        data[..., 0, 0] = r
        data[..., 1, 1] = 0.5 - r
        data[:, 0, ..., 0, 1] = r[:, 0]
        data[0, 1, ..., 0, 1] = 0.125
        run = fixture(data)
        for fixed in (False, True):
            f = enhancement.estimate(
                run, directions=((0, 1),), contrast=(1, 0), conditional=fixed
            )
            np.testing.assert_equal(f.values["difference_plugin"], 4.25)
            np.testing.assert_equal(f.point_status("difference_plugin"), "ok")
            self.assertEqual(f.point_status("F")[1, 0], "zero_deleted_denominator")
            self.assertEqual(
                f.point_status("deleted")[0, 1, 0], "zero_deleted_denominator"
            )
            for key in paired_fields(f.kind):
                self.assertTrue(np.isnan(f.values[key]).all())
                self.assertIn(
                    f.point_status(key).item(),
                    ("zero_deleted_denominator", "unavailable_deletions"),
                )
