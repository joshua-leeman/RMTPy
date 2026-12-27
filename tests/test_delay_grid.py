from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling
from rmtpy.delay_moments import Pooled
from rmtpy.ensembles import GUE
from rmtpy.families.delays import unpack
from tests.delay_views import plan
from tests.test_delay_response import fixed, measure


class DelayGrid(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = root / "results"
        self.work = root / "temporary"
        self.store.mkdir()
        self.work.mkdir()
        self.plan = plan(multipliers=(0.5, 1.0), energies=(-0.25, 0.0, 0.25))
        self.edges = [0.05, 0.25, 2.0, 32.0]

    def sample(self, observable, *, p=None, n=5, **args):
        spec = dict(kind="delays", observable=observable, **args)
        if observable not in ("trace", "contrast"):
            spec.setdefault("edges", self.edges)
        return api.ensemble(
            p or self.plan,
            count=n,
            statistic=spec,
            store=self.store,
            scratch=self.work,
            checkpoint_every=2,
        )

    def test_diagonal_bare_energies_and_poles(self):
        values = []
        w = np.diag([1.0, 2.0])
        for h in range(4):
            H = np.diag([0.0, float(h)])
            q = unpack(measure(fixed(H, w, [0.0])).packed)[0, 0]
            values.append(q.trace().real / 2)
            poles = np.linalg.eigvals(H - 0.5j * w @ w.T)
            self.assertAlmostEqual(values[-1], (1.0 / poles).imag.sum(), places=14)
        self.assertEqual(values[:2], [5 / 2, 12 / 5])
        self.assertNotEqual(values[0], 5.0)

    def test_compact_trace_matches_original_selector(self):
        p = plan()
        former = api.ensemble(p, count=5, store=self.store, scratch=self.work)
        out = self.sample("trace", p=p)
        for f in ("estimate", "se"):
            self.assertEqual(out.values["m0_mean"][f], [former.values[f]])
        self.assertEqual(out.values["m0_mean"]["units"], "1/E")
        self.assertEqual(out, api.load(out.id, store=self.store))

    def test_signed_pair_and_channel_order(self):
        a = self.sample("contrast", channels=[0, 1], paired=[1, 0])
        b = self.sample("contrast", channels=[1, 0], paired=[1, 0])
        c = self.sample("contrast", channels=[0, 1], paired=[0, 1])
        self.assertEqual(a.values["paired"]["retained"], [5] * 3)
        for other in b, c:
            np.testing.assert_array_equal(
                a.values["paired"]["estimate"],
                -np.array(other.values["paired"]["estimate"]),
            )
            self.assertEqual(a.values["paired"]["se"], other.values["paired"]["se"])
        self.assertEqual(a.values["m0_mean"], c.values["m0_mean"])

    def test_incident_probabilities_and_coherent_mean(self):
        g = GUE(num_majoranas=6, seed=492)
        p = plan(source=g)
        a, b = ([0.6, 0.8j], [0.6, -0.8j])
        x = self.sample("incident", p=p, incident=a)
        y = self.sample("incident_mean", p=p, incident=a)
        z = self.sample("incident_mean", p=p, incident=b)
        expected = []
        for row in api.sample(p, indices=range(1, 6), workers=1).rows:
            expected.append(np.vdot(a, unpack(row.packed[0, 0]) @ a).real)
        for out in x, y:
            self.assertAlmostEqual(
                out.values["m0_mean"]["estimate"][0], np.mean(expected)
            )
            self.assertAlmostEqual(
                out.values["m0_mean"]["se"][0], np.std(expected, ddof=1) / np.sqrt(5)
            )
        self.assertNotEqual(z.values["m0_mean"], y.values["m0_mean"])
        self.assertAlmostEqual(x.metadata["diagnostics"]["points"][0]["weight"], 5.0)
        self.assertEqual(sum(y.metadata["diagnostics"]["points"][0]["histogram"]), 5)

    def test_mapped_and_raw_support_zero_and_one(self):
        p = plan(multipliers=(0.0, 1.0))
        out = self.sample("proper", p=p, n=1)
        self.assertEqual(out.values["m0_mean"]["estimate"], [0.0])
        self.assertEqual(out.values["m0_mean"]["se"], [None])
        self.assertEqual(out.values["m0_e0_mass"]["estimate"], [1.0, 0.0, 0.0, 0.0, 0.0])
        out = self.sample(
            "adjusted", p=p, transmission=[[[0.0, 0.0]], [[0.25, 0.5]]], paired=[1, 0]
        )
        self.assertEqual(out.values["m0_mean"]["estimate"], [None])
        self.assertEqual(out.values["m0_mean"]["retained"], [0])
        self.assertEqual(out.values["paired"]["estimate"], [None])
        self.assertEqual(out.values["m1_mean"]["retained"], [5])
        mapped = self.sample("proper", p=p, coordinate="fit", degree=1)
        self.assertEqual(mapped.values["m1_e0_density"]["units"], "state")
        self.assertEqual(mapped.values["m1_mean"]["units"], "1/state")

    def test_weighted_paired_omissions(self):
        z = Pooled()
        samples = np.array(
            [[4, 2, 1, 2], [7, 1, 0, 2], [5, 2, 3, 1], [0, 2, 0, 1]], float
        )
        for a, b, c, d in samples:
            z.add((a, b), (c, d))
        replicas = []
        for i in range(4):
            a, b, c, d = np.delete(samples, i, axis=0).sum(axis=0)
            replicas.append(a / b - c / d)
        value = z.estimate()
        self.assertAlmostEqual(value.fields()[1], np.std(replicas) * np.sqrt(3))
        self.assertEqual(
            value.fields(), Pooled.restore(z.record(), 4).estimate().fields()
        )
        self.assertNotEqual(value.fields()[1], z.estimate(conditional=True).fields()[1])
        u = Pooled()
        for x in [0.0, 2**-600]:
            u.add((x, 1))
        self.assertEqual(u.estimate().fields()[:2], (2**-601, 2**-601))

    def test_measured_clock_and_conditional_reference(self):
        p = plan()
        spacing = [[0.5], [0.6], [0.7], [0.8], [0.9]]
        a = self.sample("proper", p=p, spacing=spacing)
        b = self.sample("proper", p=p, spacing=spacing, conditional=True)
        self.assertEqual(
            a.values["m0_difference"]["estimate"], b.values["m0_difference"]["estimate"]
        )
        self.assertEqual(b.values["m0_difference"]["se"], b.values["m0_mean"]["se"])
        self.assertNotEqual(
            a.values["m0_difference"]["se"], b.values["m0_difference"]["se"]
        )
        self.assertEqual(set(a.metadata["statistic"]["spacing"]), {"digest"})

    def test_density_approximation_and_jacobian(self):
        p = plan()
        a = self.sample(
            "adjusted", p=p, transmission=[[[0.2, 0.8]]], model="diagonal", spacing=1.0
        )
        key = "m0_e0_density"
        obj = api.predict(a, model=dict(law="equation16", quantity=key), reference=None)
        self.assertIn("mean T", obj.model["source"])
        b = self.sample("proper", p=p, edges=[x * 0.5 for x in self.edges], spacing=1.0)
        from rmtpy.theory.delays import time_delay_pdf

        target = time_delay_pdf(
            np.asarray(b.values[key]["x"]),
            num_open_channels=2,
            heisenberg_time=2 * np.pi,
            transmission=0.5,
        )
        np.testing.assert_allclose(obj.value, 0.5 * target, atol=0, rtol=2e-12)
        log = api.predict(
            a, model=dict(law="equation16", quantity="m0_e0_log_density"), reference=None
        )
        np.testing.assert_array_equal(
            log.value, np.asarray(a.values[key]["x"]) * obj.value
        )
        with self.assertRaises(ValueError):
            api.attach(b, obj)
        with self.assertRaises(ValueError):
            api.predict(
                b, model=dict(law="equation16", quantity="m0_mean"), reference=None
            )

    def test_invalid_input_and_missing_explicit_scratch(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for observable, kwargs in (
                ("trace", dict(paired=[0, 0])),
                ("contrast", dict(channels=[True, 0])),
                ("proper", dict(edges=[0.0, 1.0])),
                ("proper", dict(spacing=-1.0)),
                ("incident", dict(incident=[0.0, 0.5])),
                ("incident_mean", dict(transmission="semicircle")),
                ("adjusted", dict(transmission="joint")),
                (
                    "adjusted",
                    dict(
                        transmission="independent",
                        indices=[1, 2, 3],
                        reference=[3, 4, 5],
                        estimator="plugin",
                    ),
                ),
                ("adjusted", dict(model="other", transmission="semicircle")),
                ("adjusted", dict(transmission=[[[0.5]]])),
                ("proper", dict(coordinate="fit", degree=30)),
            ):
                with (
                    self.subTest(observable=observable, kwargs=kwargs),
                    self.assertRaises(ValueError),
                ):
                    self.sample(observable, **kwargs)
            with self.assertRaises(ValueError):
                api.ensemble(
                    self.plan,
                    store=self.store,
                    count=5,
                    statistic=dict(kind="delays", observable="trace"),
                )
