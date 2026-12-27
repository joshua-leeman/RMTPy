import csv
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, delay_grid, sampling, solves
from rmtpy.delay_adjustment import Panel, _adjust, _modal, transmission_plan
from rmtpy.ensembles import GUE
from rmtpy.families.delays import unpack
from tests.delay_views import plan


def trial(q, z, *, paired=True, conditional=False, estimator="distinct", measured=False):
    p = plan()
    settings = dict(
        kind="delays",
        observable="adjusted",
        model="mean",
        coordinate="raw",
        estimator=estimator,
        transmission="joint" if paired else "independent",
        spacing={} if measured else 0.5,
        edges=[0.25, 1.0, 2.0, 3.0, 5.0],
        conditional=conditional,
    )
    rows = [
        dict(index=i + 1, Q=[[[float(x), float(x)], [1, 1]]], spacing=[np.pi / x])
        for i, x in enumerate(q)
    ]
    for i, x in enumerate(z):
        if not paired:
            rows.append(dict(index=len(q) + i + 1))
        rows[i if paired else len(q) + i]["S"] = [
            [[complex(x).real, complex(x).imag]] * 2
        ]
    return Panel(p, settings, rows, [(0, 0)])


class DelayAdjustment(TestCase):
    def setUp(self):
        t = Path(self.enterContext(TemporaryDirectory()))
        self.store = t / "store"
        self.scratch = t / "scratch"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = plan(energies=(0.0, 0.125), multipliers=(0.5, 1.0))
        self.stat = dict(
            kind="delays",
            observable="adjusted",
            model="mean",
            transmission="joint",
            estimator="distinct",
            paired=[1, 0],
            edges=[0.5, 1.0, 2.0, 4.0, 16.0],
        )

    def calculate(self, *, p=None, count=7, **extra):
        return api.ensemble(
            p or self.plan,
            count=count,
            statistic=self.stat | extra,
            store=self.store,
            scratch=self.scratch,
            checkpoint_every=3,
        )

    def test_frozen_measured_and_independent_denominator(self):
        q, z = [1.0, 1.0, 3.0, 3.0], [0.0, 0.0, 1.0, 1.0]
        joint = trial(q, z)
        cell, result = joint.fit()
        self.assertEqual(result["T_0"].point, Fraction(5, 6))
        self.assertEqual(
            trial(q, z, estimator="plugin").fit()[1]["T_0"].point, Fraction(3, 4)
        )
        self.assertAlmostEqual(float(result["mean"].point), 12 / 5)
        self.assertAlmostEqual(float(result["mean"].variance), 121 / 48)
        self.assertAlmostEqual(float(cell.fields["mean"].estimate().variance), 12 / 25)
        independent = trial(q, z, paired=False).fit()[1]["mean"]
        self.assertAlmostEqual(float(independent.variance), 123 / 100)
        leaves = [joint.evaluate(i, i)[0][0].fields["mean"].point() for i in range(4)]
        np.testing.assert_allclose(
            list(map(float, leaves)), [7 / 2, 7 / 2, 5 / 3, 5 / 3], rtol=2e-12, atol=0
        )
        self.assertEqual(result["bins"][2].variance, Fraction(1, 12))
        joint.edges = np.array([0.25, 1.0, 1.25, 3.0, 5.0])
        cell, result = joint.fit()
        self.assertEqual(result["bins"][2].variance, Fraction(1, 3))
        self.assertEqual(cell.bins[2].estimate().variance, Fraction(1, 12))

    def test_zero_deleted_denominator_withholds_error(self):
        _, results = trial([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1j]).fit()
        for value in (results["mean"], results["reference"], *results["bins"]):
            self.assertIsNotNone(value.point)
            self.assertIsNone(value.variance)
        self.assertIsNotNone(results["T_0"].variance)

    def test_conditional_spread_uses_fixed_target(self):
        data = trial(
            [1.0, 3.0], [0.0, 0.0], estimator="plugin", conditional=True, measured=True
        ).fit()[1]
        self.assertEqual(data["difference"].point, 0)
        self.assertEqual(data["difference"].spread, 2)
        self.assertEqual(data["difference"].variance, 1)

    def test_exact_split_in_a_repeated_eigenspace(self):
        data = _modal([1.0, 1.0, 0.0, 0.0], "diagonal")
        t = [Fraction(1), 1 - Fraction(1, 2**56)]
        self.assertEqual(float(t[0]), float(t[1]))
        q, reasons = _adjust([data], t, "diagonal")
        np.testing.assert_array_equal(reasons, 3)
        self.assertTrue(np.isnan(q).all())
        q, reasons = _adjust([data], t, "mean")
        np.testing.assert_array_equal(reasons, 0)
        np.testing.assert_array_equal(q, 1.0)

    def test_joint_single_draw_and_native_transmission_agree(self):
        for dtype in ("complex64", "complex128"):
            g = GUE(num_majoranas=6, seed=231, dtype=dtype)
            w = np.eye(g.dimension, 2, dtype=complex) * [0.5, 1.0]
            w[2, 0] = 0.1j
            p = plan(
                source=g,
                energies=(-0.25, 0.0, 0.0625),
                contacts=w,
                multipliers=(0.5, 1.0),
            )
            with (
                patch.object(sampling, "draw", wraps=sampling.draw) as draws,
                patch.object(
                    solves, "eigensystem", wraps=solves.eigensystem
                ) as decomposition,
            ):
                obj = self.calculate(p=p)
            self.assertEqual(draws.call_count, 7)
            self.assertEqual(decomposition.call_count, 14 if dtype == "complex64" else 7)
            scatter = api.ensemble(
                transmission_plan(p),
                count=7,
                statistic=dict(kind="transmission"),
                scratch=self.scratch,
                store=self.store,
            )
            self.assertEqual(
                obj.metadata["input_digest"], scatter.metadata["input_digest"]
            )
            for m, a in np.ndindex(2, 2):
                key = f"m{m}_T_{a}"
                for field in ("estimate", "se", "retained"):
                    self.assertEqual(obj.values[key][field], scatter.values[key][field])
            for i, row in enumerate(
                api.sample(p, indices=range(1, 8), workers=1).rows, 1
            ):
                H = api.draw(p.sequence, index=i).matrix.astype(complex)
                for m, e in np.ndindex(2, 3):
                    B = p.contacts.matrix.astype(complex) * p.multipliers[m]
                    X = np.linalg.solve(
                        p.energies[e] * np.eye(len(H)) - H + 0.5j * B @ B.conj().T, B
                    )
                    np.testing.assert_allclose(
                        unpack(row.packed[m, e]), X.conj().T @ X, rtol=2e-10, atol=2e-11
                    )

    def test_independent_csv_and_measured_reference(self):
        result = self.calculate(
            indices=[1, 3, 5, 7],
            reference=[2, 4, 6],
            transmission="independent",
            model="diagonal",
        )
        path = self.scratch / "independent.csv"
        api.export(result, selection="values_and_errors", destination=path)
        with path.open() as f:
            rows = {r["quantity"]: r for r in csv.DictReader(f)}
        for k in ("m0_mean", "m0_e0_density", "paired"):
            self.assertEqual(
                [
                    rows[k][i]
                    for i in (
                        "count",
                        "retained",
                        "reference_count",
                        "reference_retained",
                    )
                ],
                ["4", "4", "3", "3"],
            )
        self.assertEqual(rows["m1_T_1"]["count"], "3")
        key = "m0_e0_density"
        with self.assertRaises(ValueError):
            api.predict(
                result, model=dict(law="equation16", quantity=key), reference=None
            )
        curve = api.predict(
            result, model=dict(law="equation16_semicircle", quantity=key), reference=None
        )
        self.assertEqual(api.load(api.attach(result, curve), store=self.store), curve)

    def test_refit_reselects_joint_over_both_strengths(self):
        settings = delay_grid.request(self.plan, 7, self.stat)
        rows = []
        for i in range(1, 8):
            q = [[float(i)] * 2, [1, 1]]
            s = [[i / 10, 0.0]] * 2
            rows.append(
                dict(
                    index=i,
                    Q=[q, q, None if i == 1 else q, q],
                    S=[None if i == 3 else s, s, s, s],
                )
            )
        paired = Panel(self.plan, settings, rows, [(1, 0), (0, 0)])
        self.assertEqual([r["index"] for r in paired.s], [2, 4, 5, 6, 7])
        self.assertEqual(paired.q, paired.s)
        moment, value = paired.fit()
        self.assertEqual(moment.count, 5)
        self.assertEqual(value.fields(), (0.0, 0.0, 5))
        self.assertNotEqual(
            Panel(self.plan, settings, rows, [(1, 0)]).fit()[1]["T_0"].point,
            paired.fits[0][0][0].point,
        )

    def test_singleton_and_zero_transmission(self):
        a = self.calculate(count=1)
        self.assertEqual(a.values["m0_T_0"]["estimate"], [None, None])
        b = self.calculate(count=1, estimator="plugin")
        self.assertEqual(b.values["m0_T_0"]["se"], [None, None])
        self.assertEqual(b.values["m0_mean"]["se"], [None, None])
        z = self.calculate(p=plan(multipliers=(0.0, 1.0)))
        self.assertEqual(z.values["m0_T_0"]["estimate"], [0.0])
        self.assertEqual(z.values["m0_mean"]["retained"], [0])
        self.assertEqual(z.values["paired"]["retained"], [0])

    def test_fitted_reference_spread_does_not_depend_on_transmission_batch(self):
        source = GUE(num_majoranas=6, seed=7122, max_spectral_polynomial_degree=2)
        self.stat.pop("paired")
        values = []
        for tile in (1, 3):
            p = plan(
                source=source,
                energies=(-0.0625, 0.0, 0.0625),
                contacts=np.eye(source.dimension, 2) * [0.5, 1.0],
                multipliers=(0.5,),
                tile=tile,
            )
            result = self.calculate(p=p, coordinate="fit", degree=1)
            self.assertEqual(result.metadata["statistic"]["transmission_tile"], 1)
            self.assertEqual(transmission_plan(p).tile, 1)
            values.append(result.values["m0_reference_spread"]["estimate"][1])
        self.assertGreater(values[0], 0.0)
        self.assertEqual(*values)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            self.calculate(transmission_tile=3)
