from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from rmtpy import api, ensemble_grid, sampling
from rmtpy.ensembles import GUE
from rmtpy.families import pole_statistics as stats
from rmtpy.families import resonances
from tests.resonance_support import plan
from tests.support import build_compound
from tests.test_open_powers import FLAT, estimate
from tests.test_width_inference import W


class PoleGrids(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.plan = plan(build_compound(), (0.0, 0.25, 1.0))
        self.s = dict(
            kind="open_powers", times=[0.0, 1.0e-8, 0.1, 0.3, 1.0e19], window=None
        )

    def calculate(self, request, n=7):
        result = api.ensemble(
            self.plan, count=n, statistic=request, store=self.store, scratch=self.work
        )
        self.assertFalse(list(self.work.iterdir()))
        self.assertEqual(result, api.load(result.id, store=self.store))
        return result

    def test_tiling_and_closed_limit(self):
        x = np.r_[np.arange(257) * 0.125, [1.0e19, 0.1]]
        a = self.calculate(self.s | dict(times=x, tile=3))
        b = self.calculate(self.s | dict(times=x, tile=128))
        for key, c in a.values.items():
            self.assertEqual(c["status"], b.values[key]["status"])
            self.assertEqual(c["status"][-2], "phase_unresolved")
            for name in ("estimate", "se"):
                assert_allclose(
                    np.array(c[name], float),
                    np.array(b.values[key][name], float),
                    rtol=2.0e-12,
                    atol=0,
                )
        self.assertEqual(
            a.values["opening0_centers_ordinary"], a.values["opening0_poles_ordinary"]
        )
        self.assertEqual(a.values["opening0_contrast"]["estimate"][:257], [0.0] * 257)

    def test_paired_opening_intersection(self):
        original = resonances._measure_columns

        def fail(draw, p):
            for j, solution in enumerate(original(draw, p)):
                yield (
                    resonances._failed(p.dimension, "solver_status", 1)
                    if (draw.index, j) in ((1, 0), (4, 1))
                    else solution
                )

        with patch.object(resonances, "_measure_columns", fail):
            r = self.calculate(self.s, n=4)
        self.assertEqual(r.metadata["retained"], 2)
        self.assertEqual(r.values["opening0_poles_ordinary"]["retained"], [3] * 5)
        self.assertEqual(
            r.values["opening1_poles_ordinary_difference"]["retained"], [2] * 5
        )
        self.assertEqual(
            r.values["opening1_poles_connected_difference"]["se"], [None] * 5
        )
        self.assertEqual(r.values["opening2_poles_ordinary"]["retained"], [4] * 5)
        self.assertEqual(
            r.metadata["diagnostics"]["opening_failures"],
            [[[1, "solver_status"]], [[4, "solver_status"]], []],
        )

    def test_zero_support_and_nonlinear_damping(self):
        with patch.object(
            resonances, "_diagonalize", return_value=resonances._failed(2, "trace")
        ):
            r = self.calculate(self.s, n=2)
            self.assertEqual(
                r.values["opening2_poles_ordinary"]["status"], ["no_eligible_draws"] * 5
            )
            v = self.calculate(dict(kind="visible_delay", opening=1, energies=[0.0]), n=2)
            self.assertEqual(v.values["delay"]["status"], ["no_visible_trace"])
        mapped = self.calculate(self.s | dict(coordinate="ensemble"))
        self.assertEqual(
            mapped.values["opening1_poles_ordinary"]["status"][0],
            "nonlinear_width_map_unavailable",
        )
        self.assertEqual(mapped.values["opening1_centers_ordinary"]["status"][0], "ok")

    def test_small_center_change_for_flat_weight(self):
        rows = []
        for h in (np.diag([-1.0, 1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])):
            a = [resonances.solve(h, np.ones((2, 1)), multiplier=m) for m in (0.0, 1.0)]
            rows.append(
                SimpleNamespace(
                    poles=np.stack([p.poles for p in a]),
                    evidence=np.stack([p.evidence for p in a]),
                )
            )
        run = SimpleNamespace(
            id="test",
            valid=np.ones(2, bool),
            membership=(1, 2),
            plan=plan(build_compound(), (0.0, 1.0)),
            rows=rows,
        )
        t = 2.0**-30
        for window in (None, FLAT, dict(kind="gaussian", center=0.0, width=1.0e10)):
            v = estimate(run, times=[t], window=window).values
            for key in ("ordinary_difference", "ordinary_difference_se"):
                assert_allclose(v[key][1, 0, 0], t * t / 8, rtol=2.0e-14, atol=0)

    def test_complex_histogram_and_local_loss(self):
        cfg = dict(
            kind="complex_histogram",
            opening=0,
            edges=[-1.0, 0.0, 1.0],
            width_edges=[1.0e-5, 0.1, 1.0, 10.0],
        )
        a = self.calculate(cfg)
        self.assertGreater(a.metadata["diagnostics"]["zero_width_count"], 0)
        self.assertEqual(a.values["conditional_mean"]["estimate"], [None, None])
        b = self.calculate(cfg | dict(opening=2))
        self.assertEqual(b.values["conditional_mean"]["se"], [0.0, 0.0])
        self.assertEqual(sum(b.values["width1_counts"]["estimate"]), 12)
        model = SimpleNamespace(
            spectral_density=SimpleNamespace(weight_pdf=lambda x: np.full_like(x, 0.125)),
            dimension=2,
        )
        args = (model, np.array([0.0]), np.array([2.0**-1074]))
        values, valid = stats.local_widths(*args)
        self.assertFalse(valid.any())
        values, valid = stats.local_widths(*args, scale=lambda x: np.full_like(x, 0.25))
        self.assertEqual(values[0], 2.0**-1074)

    def test_visible_delay_and_omission_at_small_scale(self):
        e = GUE(num_majoranas=6, seed=231, dtype="float64")
        self.plan = api.plan(
            e,
            "resonances",
            sequence=e.sequence,
            measurements=dict(
                fields=("poles",), coordinate="raw", contacts=W, multipliers=[2.0**-300]
            ),
        )
        trace = self.calculate(dict(kind="visible_delay", opening=0, energies=[0.0]), 4)
        assert_allclose(
            trace.values["delay"]["se"], [1.4928844353882956e-182], rtol=2.0e-10, atol=0
        )
        c = self.calculate(
            dict(kind="delay_correlation", opening=0, center=0.0, separations=[0.0]), 4
        )
        assert_allclose(
            c.values["correlation"]["estimate"], [0.100634366853454], rtol=2.0e-10, atol=0
        )
        assert_allclose(
            c.values["correlation"]["se"], [0.092686865128533], rtol=2.0e-10, atol=0
        )
        with patch.object(resonances, "solve", side_effect=AssertionError):
            ref = api.predict(
                trace, model=dict(law="closed_density", quantity="delay"), reference=None
            )
            key = api.attach(trace, ref)
            self.assertEqual(ref, api.load(key, store=self.store))
            with self.assertRaises(ValueError):
                api.attach(c, ref)

    def test_power_preflight(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for bad in (
                self.s | dict(times=[-1.0]),
                self.s | dict(single=0),
                self.s | dict(tile=False),
                self.s | dict(coordinate="fit"),
                self.s | dict(coordinate="affine", affine=[0.0, 0.0]),
                dict(kind="visible_delay", opening=0, energies=[2**53 + 1]),
                dict(kind="delay_correlation", opening=1, separations=[1e20]),
                dict(
                    kind="complex_histogram",
                    opening=1,
                    edges=[-1.0, 1.0],
                    width_edges=[0.0, 1.0],
                ),
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    self.calculate(bad)

    def test_mismatched_openings_and_units(self):
        r = self.calculate(self.s)
        for field in ("paired", "argument_divisor", "phase_unresolved"):
            m = deepcopy(r.metadata)
            m["diagnostics"]["openings"][0][field] = (
                [0] if field == "phase_unresolved" else 3
            )
            with self.assertRaises(ValueError):
                ensemble_grid.validate(dict(metadata=m, values=r.values))
        v = deepcopy(r.values)
        v["opening1_centers_ordinary"]["axis"] = "E"
        with self.assertRaises(ValueError):
            ensemble_grid.validate(dict(metadata=r.metadata, values=v))
