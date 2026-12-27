from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, ensemble, ensemble_grid, ensemble_store, sampling, solves
from rmtpy.delay_adjustment import Panel
from rmtpy.records import environment
from tests.delay_views import plan


class DelayGridRecovery(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.p = plan(energies=(0.0, 0.125), multipliers=(0.5, 1.0))
        self.fixed = dict(
            kind="delays",
            observable="proper",
            edges=[0.25, 1.0, 2.0, 16.0],
            paired=[1, 0],
        )
        self.joint = self.fixed | dict(
            observable="adjusted",
            transmission="joint",
            model="mean",
            estimator="distinct",
        )
        self.independent = self.joint | dict(
            transmission="independent", indices=[1, 2, 3], reference=[4, 5, 6]
        )

    def calculate(self, s, **kwargs):
        return api.ensemble(
            self.p,
            count=6,
            store=self.store,
            scratch=self.work,
            statistic=s,
            checkpoint_every=3,
            **kwargs,
        )

    def failure(self):
        return solves.Eigensystem(
            np.full(self.p.dimension, np.nan), None, 2, "solver_status"
        )

    def test_partial_failure_replays_original_indices(self):
        checkpoint = ensemble._checkpoint

        def stop(state, space):
            checkpoint(state, space)
            if state.completed == 3:
                raise KeyboardInterrupt

        for s in (self.fixed, self.joint, self.independent):
            with (
                patch.object(ensemble, "_checkpoint", stop),
                patch.object(solves, "eigensystem", return_value=self.failure()),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.calculate(s)
            with patch.object(sampling, "draw", wraps=sampling.draw) as draws:
                out = self.calculate(s, resume=True)
            self.assertEqual([d.kwargs["index"] for d in draws.call_args_list], [4, 5, 6])
            self.assertEqual(
                out.metadata["failures"], [[i, ["solver_status"]] for i in range(1, 4)]
            )
            self.assertEqual(
                out.values["paired"]["retained"], [0 if s == self.independent else 3] * 2
            )
            self.assertEqual(out, api.load(out.id, store=self.store))

    def test_no_usable_probes(self):
        for s in (self.fixed, self.joint, self.independent):
            with patch.object(solves, "eigensystem", return_value=self.failure()):
                out = self.calculate(s)
            for key in ("m0_mean", "m1_mean", "paired"):
                self.assertEqual(out.values[key]["estimate"], [None, None])
                self.assertEqual(out.values[key]["se"], [None, None])
            self.assertEqual(out, api.load(out.id, store=self.store))

    def test_refit_restart_reuses_entire_measurement(self):
        for s in (
            self.joint | dict(coordinate="fit", degree=1),
            self.independent | dict(spacing=[[0.1 * i, 0.25] for i in range(1, 7)]),
        ):
            expected = self.calculate(s)
            with (
                patch.object(Panel, "fit", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.calculate(s)
            with (
                patch.object(sampling, "draw", side_effect=AssertionError),
                patch.object(solves, "eigensystem", side_effect=AssertionError),
            ):
                self.assertEqual(expected, self.calculate(s, resume=True, max_attempts=0))

    def test_recomputed_receipt_cannot_override_spacing_or_support(self):
        s = self.joint | dict(spacing=[[1.0, 2.0]] * 6)
        env = environment()
        spec = ensemble_grid.specification(self.p, 6, s, dict(env))

        def new():
            g = ensemble_grid.GridReduction(spec, self.p)
            g.summary.bind(s)
            return g

        g = new()
        g.accept(ensemble._measure(self.p, s, g.work, 1, env))
        for k, value in (("spacing", 1.5), ("S", None), ("Q", None)):
            data = deepcopy(g.snapshot())
            row = data["summary"]["rows"][0]
            row[k][0] = value
            r = data["receipts"][0]
            r[2] = ensemble_store.identity([1, *r[:2], row])
            with self.assertRaises(ValueError):
                new().restore(data)
        new().restore(deepcopy(g.snapshot()))

    def test_checks_capacity_before_draw(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for s in (self.fixed, self.joint, self.independent):
                for kwargs in (dict(max_bytes=4096), dict(max_inodes=2)):
                    with self.assertRaises(ensemble_store.CapacityError):
                        self.calculate(s, **kwargs)
                with (
                    patch.object(ensemble_grid.psutil, "virtual_memory") as memory,
                    self.assertRaises(MemoryError),
                ):
                    memory.return_value.available = 1
                    self.calculate(s)

    def test_contradictory_public_support(self):
        for s in (self.fixed, self.joint, self.independent):
            out = self.calculate(s)
            for key in ("m0_mean", "m1_e0_mass", "paired"):
                data = deepcopy(out.values)
                data[key]["retained"][0] = 0
                with self.assertRaises(ValueError):
                    ensemble_grid.validate(dict(metadata=out.metadata, values=data))

    def test_separate_solve_rejections_remain_indexed(self):
        from rmtpy.ensembles import GUE

        self.p = plan(
            source=GUE(num_majoranas=6, dtype="complex64", seed=231),
            multipliers=(0.5, 1.0),
        )
        solve = solves.eigensystem
        calls = 0

        def first(h, *, vectors):
            nonlocal calls
            calls += 1
            return self.failure() if calls in (1, 4) else solve(h, vectors=vectors)

        with (
            patch.object(solves, "eigensystem", first),
            patch.object(Panel, "fit", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate(self.joint)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            out = self.calculate(self.joint, resume=True)
        self.assertEqual(out.metadata["failures"], [[2, ["solver_status"]]])
        d = out.metadata["diagnostics"]
        self.assertEqual(d["secondary_failures"], [[1, ["solver_status"]]])
        self.assertEqual(d["probes"]["S"][0]["excluded"], [[1, "eigensystem"]])
        self.assertEqual(d["probes"]["Q"][0]["excluded"], [[2, "eigensystem"]])
        self.assertEqual(out.values["paired"]["retained"], [4])
        self.assertEqual(out.values["m0_T_0"]["retained"], [4])
        self.assertEqual(out.values["m1_mean"]["retained"], [4])
        missing = deepcopy(out.metadata)
        missing["diagnostics"]["secondary_failures"] = []
        with self.assertRaises(ValueError):
            ensemble_grid.validate(dict(metadata=missing, values=out.values))

    def test_widened_identity_cannot_mix_solver_prefixes(self):
        from rmtpy.ensembles import GUE
        from rmtpy.records import DelayPlan

        self.p = plan(source=GUE(num_majoranas=6, dtype="complex64", seed=231))
        with patch.object(DelayPlan, "widened", False):
            old = self.p.measurement_id
            rows = api.sample(self.p, indices=[1], workers=1)
            former = ensemble._specification(self.p, 3, None, None, dict(environment()))
        self.assertNotEqual(old, self.p.measurement_id)
        fresh = ensemble._specification(self.p, 3, None, None, dict(environment()))
        with self.assertRaises(ValueError):
            ensemble.Reduction(fresh).restore(ensemble.Reduction(former).snapshot())
        with self.assertRaises(ValueError):
            sampling.validate_sample(rows)
        current = api.sample(self.p, indices=[1], workers=1)
        self.assertEqual(rows.rows[0].fingerprint, current.rows[0].fingerprint)
