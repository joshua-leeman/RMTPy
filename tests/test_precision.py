import math
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, precision, sampling, solves
from rmtpy.families import spectra
from tests.cdo_support import state_plan
from tests.test_ensemble_level import experiment as level
from tests.test_ensemble_results import specification
from tests.test_ensemble_transmission import experiment as transmission
from tests.test_indexed_spectrum import GUE_INPUT, indexed_plan


def bounded(**settings):
    return (
        dict(units="1", method="hoeffding", numerical_error=1e-10, assume_complete=True)
        | settings
    )


class Precision(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = root / "store"
        self.scratch = root / "work"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = state_plan("GUE", times=[-0.25, 0, 0.25], initial=1)
        self.power = indexed_plan(GUE_INPUT)

    def measure(self, plan, request, count=7, **settings):
        r = api.ensemble(
            plan,
            store=self.store,
            scratch=self.scratch,
            count=count,
            precision=request,
            **settings,
        )
        self.assertEqual(api.load(r.id, store=self.store), r)
        self.assertEqual(api.assess(r, precision=request), r.metadata["precision"])
        return r

    def test_no_margin_required(self):
        p = specification("delays")
        a = api.ensemble(p, count=7, store=self.store)
        self.assertNotIn("precision", a.metadata)
        b = self.measure(p, dict(units="1/E"))
        self.assertNotEqual(a.id, b.id)
        self.assertEqual(a.values, b.values)
        point = b.metadata["precision"]["points"][0]
        self.assertIsNone(point["target"])
        self.assertIsNone(point["half_width"])
        self.assertEqual(point["se"], b.values["se"])
        self.assertEqual(point["reason"], "no_applicable_calibration")

    def test_absolute_relative_and_quarter_difference(self):
        a = self.measure(
            self.plan,
            bounded(quantity="survival", positions=[2, 0, 1], difference=[0.4, 0.2, 1]),
            statistic=dict(kind="populations"),
        )
        self.assertEqual(
            [p["target"] for p in a.metadata["precision"]["points"]], [0.1, 0.05, 0.25]
        )
        b = api.assess(
            a,
            precision=bounded(
                quantity="survival", scale=[0, -2, 1e-321], relative=0.125, near_zero=0.5
            ),
        )
        self.assertEqual([p["target"] for p in b["points"]], [0.0625, 0.25, 0.0625])
        c = api.assess(
            a, precision=bounded(quantity="populations_1", difference=0.4, half_width=0.7)
        )
        self.assertTrue(
            all(p["precision"] == "met" and p["target"] == 0.7 for p in c["points"])
        )
        self.assertEqual(
            [p["estimate"] for p in c["points"]], a.values["survival"]["estimate"]
        )

    def test_signed_contrast_width_and_sizing(self):
        stat = dict(kind="populations", contrasts=[[0, 1], [1, 0]])
        r = self.measure(
            self.plan,
            bounded(quantity="delta_survival", scope="simultaneous", difference=0.4),
            statistic=stat,
        )
        report = r.metadata["precision"]
        a, b = report["points"]
        self.assertTrue(report["supported"])
        self.assertEqual(a["estimate"], -b["estimate"])
        self.assertEqual(a["se"], b["se"])
        self.assertEqual(a["lower"], -b["upper"])
        self.assertEqual(a["upper"], -b["lower"])
        self.assertAlmostEqual(a["half_width"], 2 * math.sqrt(math.log(80) / 14) + 1e-10)
        self.assertAlmostEqual(a["full_width"], a["upper"] - a["lower"])
        self.assertAlmostEqual(a["shortfall"], a["half_width"] - 0.1)
        self.assertEqual(a["precision"], "shortfall")
        self.assertEqual(a["required_count"], 877)
        self.assertGreater(
            a["half_width"],
            api.assess(r, precision=bounded(quantity="delta_survival"))["points"][0][
                "half_width"
            ],
        )

    def test_integer_inversion(self):
        with localcontext() as ctx:
            ctx.prec = 855
            for k in (1, 3, 75):
                for width in (1, 2):
                    for level in (0.5, 0.95, 0.99999):
                        for target in (1.0, 0.2, 1e-10 + 1e-25, 2.0**-300, 5e-324):
                            r = bounded(
                                level=level,
                                scope="simultaneous",
                                positions=list(range(k)),
                                numerical_error=0 if target < 1e-10 else 1e-10,
                            )
                            _, n = precision.bounded(r, width, 31, target)
                            term = (Decimal(2 * k) / (1 - Decimal(level))).ln() * width**2
                            available = Decimal(target) - Decimal(r["numerical_error"])
                            self.assertLessEqual(term, 2 * n * available**2)
                            self.assertGreater(term, 2 * (n - 1) * available**2)
        a = self.measure(
            self.power, bounded(half_width=1e-12), observable="ordinary", time=0.0
        )
        self.assertIsNone(a.metadata["precision"]["points"][0]["required_count"])

    def test_power_and_ordered_grid(self):
        stat = dict(kind="power", times=[0, 0.5, -0.5], contrasts=[[1, 0], [0, 1]])
        r = self.measure(self.power, bounded(quantity="ordinary"), statistic=stat)
        s = self.measure(
            self.power, bounded(quantity="deficit"), observable="ordinary", time=0.5
        )
        self.assertEqual(s.values["estimate"], r.values["ordinary"]["estimate"][1])
        self.assertEqual(s.values["se"], s.metadata["precision"]["points"][0]["se"])
        for name in ("deficit", "ordinary", "delta_ordinary"):
            result = api.assess(r, precision=bounded(quantity=name))
            self.assertTrue(result["supported"])
        for key in ("connected", "ordinary_spread", "plugin"):
            self.assertFalse(api.assess(r, precision=bounded(quantity=key))["supported"])
        window = stat | dict(window=dict(kind="gaussian", center=0, width=0.7))
        w = self.measure(self.power, bounded(quantity="ordinary"), statistic=window)
        self.assertEqual(
            w.metadata["precision"]["points"][0]["reason"], "unjustified_range"
        )

    def test_reference_and_scale_are_distinct(self):
        ref = dict(
            source="fixed control", value=-0.4089278707034598, radius=0.001, units="1"
        )
        request = dict(units="1", difference=0.2, reference=ref, discrepancy=0.03)
        for direction, expected in [
            ((0, 1), -0.29052398171567273),
            ((1, 0), -0.37648975949788194),
        ]:
            r = self.measure(
                specification("enhancement"),
                request,
                count=31,
                direction=direction,
                groups=5,
            )
            p = r.metadata["precision"]["points"][0]
            self.assertAlmostEqual(p["estimate"], expected, delta=2e-12)
            self.assertEqual(p["residual"], p["estimate"] - ref["value"])
            self.assertEqual(p["absolute_residual"], abs(p["residual"]))
            self.assertEqual(p["target"], 0.05)
            self.assertEqual(p["reference_radius"], 0.001)
            self.assertNotIn("significant", p)
            self.assertNotIn("agreement", p)
            self.assertEqual(p["precision"], "unsupported")

    def test_estimators_and_occupied_groups(self):
        for p, kw in (
            (transmission(), dict(contrast=(0, 1))),
            (level(), {}),
            (level(), dict(observable="sum_T")),
        ):
            parent = self.measure(p, dict(units="1", quantity="plugin"), **kw)
            plugin = parent.metadata["precision"]["points"][0]
            self.assertEqual(plugin["se"], parent.values["plugin_se"])
            self.assertEqual(plugin["estimate"], parent.values["plugin"])
            self.assertEqual(
                api.assess(parent, precision=bounded())["points"][0]["reason"],
                "unjustified_range",
            )
        for groups in (3, 100):
            p = self.measure(
                specification("enhancement"),
                dict(units="1", quantity="plugin", method="student"),
                count=3,
                groups=groups,
            )
            x = p.metadata["precision"]["points"][0]
            self.assertEqual(x["df"], 2)
            self.assertEqual(x["se"], p.values["se"])

    def test_single_zero_and_partial_support(self):
        r = self.measure(self.power, bounded(), count=1, observable="ordinary", time=0.0)
        self.assertIsNone(r.values["se"])
        self.assertTrue(r.metadata["precision"]["supported"])
        self.assertFalse(api.assess(r, precision=dict(units="1"))["supported"])
        original = spectra.eigensystem
        for keep in range(3):
            calls = iter(range(3))

            def solve(matrix, *, vectors, keep=keep, calls=calls):
                if next(calls) < keep:
                    return original(matrix, vectors=vectors)
                return solves.Eigensystem(
                    np.full(len(matrix), np.nan), None, 1, "solver_status"
                )

            with patch.object(spectra, "eigensystem", side_effect=solve):
                y = self.measure(
                    self.power, bounded(), count=3, observable="ordinary", time=0.0
                )
            x = y.metadata["precision"]["points"][0]
            self.assertEqual(x["retained"], keep)
            self.assertEqual(x["estimate"], 1.0 if keep else None)
            self.assertEqual(x["reason"], "incomplete_support" if keep else "unavailable")

    def test_phase_veto_and_simultaneous_claim(self):
        plan = replace(self.plan, times=(0.0, 1e15))
        point = bounded(quantity="survival")
        a = self.measure(plan, point, statistic=dict(kind="populations"))
        x, y = a.metadata["precision"]["points"]
        self.assertIsNone(x["reason"])
        self.assertEqual(y["reason"], "unavailable")
        self.assertEqual(y["status"], "phase_unresolved")
        b = api.assess(a, precision=point | dict(scope="simultaneous"))
        self.assertEqual(b["points"][0]["reason"], "incomplete_grid")
        self.assertTrue(all(p["lower"] is None for p in b["points"]))

    def test_stopping_and_inapplicable_evidence(self):
        for options in [
            dict(stopping="observed width"),
            dict(assume_complete=False),
            dict(population="selected cases"),
        ]:
            a = self.measure(
                self.power, bounded(**options), observable="ordinary", time=0.5
            )
            self.assertFalse(a.metadata["precision"]["supported"])
            self.assertIsNotNone(a.values["estimate"])
        r = self.measure(
            self.plan,
            bounded(quantity="survival"),
            statistic=dict(
                kind="populations",
                law="measured",
                states=[1, 2, 3],
                reference=[4, 5, 6, 7],
            ),
        )
        self.assertFalse(r.metadata["precision"]["supported"])

    def test_malformed_before_draw(self):
        wrong = [
            dict(units="E"),
            dict(positions=[0, 0]),
            dict(positions=[3]),
            dict(positions=[True]),
            dict(positions=[]),
            dict(positions="0"),
            dict(method="guess"),
            dict(quantity="missing"),
            dict(level=1.0),
            dict(scope="continuum"),
            dict(difference=0),
            dict(difference=5e-324),
            dict(difference=math.inf),
            dict(difference=True),
            dict(near_zero=1),
            dict(relative=0.1),
            dict(relative=0.1, scale=0, near_zero=0),
            dict(relative=100, scale=1e308, near_zero=1),
            dict(half_width=-1),
            dict(half_width=[1, 2]),
            dict(discrepancy=0.1),
            dict(reference=dict(source="x", value=0, units="E", radius=0)),
            dict(reference=dict(source="x", value=0, units="1")),
            dict(evidence={}),
            dict(assume_complete=True),
            dict(unknown=True),
        ]
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for kw in wrong:
                with self.subTest(kw=kw), self.assertRaises(ValueError):
                    self.measure(
                        self.plan,
                        dict(units="1", quantity="survival") | kw,
                        statistic=dict(kind="populations"),
                    )
            with self.assertRaises(ValueError):
                api.ensemble(
                    self.power,
                    store=self.store,
                    count=1,
                    observable="ordinary",
                    time=1.0,
                    precision=bounded(),
                )
        self.assertFalse(list(self.store.iterdir()))
        self.assertFalse(list(self.scratch.iterdir()))

    def test_fractional_target_cannot_round_up(self):
        for args in [
            dict(difference=3 * 5e-324),
            dict(relative=0.75, scale=5e-324, near_zero=5e-324),
        ]:
            with (
                patch.object(sampling, "draw", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                self.measure(self.power, bounded(**args), observable="ordinary", time=0.5)
        y = self.measure(
            self.power, bounded(difference=7 * 5e-324), observable="ordinary", time=0.5
        )
        self.assertEqual(y.metadata["precision"]["points"][0]["target"], 5e-324)
