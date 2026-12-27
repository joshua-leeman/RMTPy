from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import (
    api,
    channel_grid,
    ensemble,
    ensemble_grid,
    ensemble_store,
    sampling,
    solves,
)
from rmtpy.records import environment
from rmtpy.transmission_moments import Quadratic
from tests.test_ordered_grid import ordered_plan
from tests.test_transmission_grid import channel_plan


class ChannelRecovery(TestCase):
    def setUp(self):
        t = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.scratch = t / "store", t / "work"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plans = channel_plan(), ordered_plan(), ordered_plan("enhancement")

    def calculate(self, p, **options):
        return api.ensemble(
            p,
            statistic=dict(kind=p.experiment, contrast=[1, 0]),
            store=self.store,
            scratch=self.scratch,
            count=6,
            checkpoint_every=3,
            **options,
        )

    def test_solver_failure_survives_partial_resume(self):
        checkpoint = ensemble._checkpoint

        def halt(state, space):
            checkpoint(state, space)
            if state.completed == 3:
                raise KeyboardInterrupt

        for p in self.plans:
            failure = solves.Eigensystem(
                np.full(p.dimension, np.nan), None, 2, "solver_status"
            )
            with (
                patch.object(ensemble, "_checkpoint", halt),
                patch.object(solves, "eigensystem", return_value=failure),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.calculate(p)
            with patch.object(sampling, "draw", wraps=sampling.draw) as draws:
                out = self.calculate(p, resume=True)
            self.assertEqual([c.kwargs["index"] for c in draws.call_args_list], [4, 5, 6])
            self.assertEqual(
                out.metadata["failures"], [[i, ["solver_status"]] for i in (1, 2, 3)]
            )
            self.assertEqual(out.metadata["retained"], 3)
            self.assertTrue(
                all(
                    probe["excluded"] == [[i, "eigensystem"] for i in (1, 2, 3)]
                    for probe in out.metadata["diagnostics"]["probes"]
                )
            )

    def test_empty_disjoint_reference_cannot_be_replaced_with_zero(self):
        for p, key in zip(
            self.plans, ("delta_T_0", "difference_0_real", "difference_0"), strict=True
        ):
            s = channel_grid.request(
                p,
                6,
                dict(
                    kind=p.experiment,
                    indices=[1, 2, 3],
                    reference=[4, 5, 6],
                    contrast=[1, 0],
                ),
            )
            summary = channel_grid.ChannelSummary(p, s)
            for i in range(1, 7):
                row = ensemble._measure(p, s, "local", i, environment()).observations[0]
                if i > 3:
                    evidence = row.evidence.copy()
                    evidence[..., 0] = 10
                    row = replace(row, evidence=evidence)
                summary.accept(row)
            values, d = summary.estimates()
            m = dict(statistic=s, count=6, failures=[], diagnostics=d)
            channel_grid.validate(p, m, values)
            self.assertIsNone(values[key]["estimate"][0])
            values[key]["estimate"][0] = 0.0
            values[key]["status"][0] = "ok"
            with self.assertRaises(ValueError):
                channel_grid.validate(p, m, values)

    def test_duplicate_order_and_impossible_moments(self):
        for p in self.plans:
            s = dict(kind=p.experiment)
            spec = ensemble_grid.specification(p, 6, s, dict(environment()))
            state = ensemble_grid.GridReduction(spec, p)
            a, b = (ensemble._measure(p, s, state.work, i, environment()) for i in (1, 2))
            with self.assertRaises(ValueError):
                state.accept(b)
            state.accept(a)
            state.accept(a)
            self.assertEqual(state.completed, 1)
            changed = replace(
                a, observations=(replace(a.observations[0], fingerprint="0" * 64),)
            )
            with self.assertRaises(ValueError):
                state.accept(replace(changed, checksum=sampling._checksum(changed)))
            snapshot = deepcopy(state.snapshot())
            summary = snapshot["summary"]
            data = summary["data"]
            if p.experiment == "transmission":
                data[0][len(p.slots)] = Quadratic.single(1, (0, 0, 1)).record()
            else:
                data[-1][1][0][0][2] = -1
            summary["checksum"] = ensemble_store.identity([summary["probes"], data])
            with self.assertRaises(ValueError):
                ensemble_grid.GridReduction(spec, p).restore(snapshot)
            state.accept(b)
            copy = ensemble_grid.GridReduction(spec, p)
            copy.restore(deepcopy(state.snapshot()))
            self.assertEqual(copy.snapshot(), state.snapshot())

    def test_capacity_refusals_precede_generation(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for p in self.plans:
                for kwargs in (dict(max_bytes=4096), dict(max_inodes=2)):
                    with self.assertRaises(ensemble_store.CapacityError):
                        self.calculate(p, **kwargs)
                with (
                    patch.object(ensemble_grid.psutil, "virtual_memory") as memory,
                    self.assertRaises(MemoryError),
                ):
                    memory.return_value.available = 1
                    self.calculate(p)

    def test_no_usable_draws_are_preserved(self):
        for p in self.plans:
            failure = solves.Eigensystem(np.full(p.dimension, np.nan), None, 0, "shape")
            with patch.object(solves, "eigensystem", return_value=failure):
                obj = self.calculate(p)
            self.assertEqual(api.load(obj.id, store=self.store), obj)
            for name, curve in obj.values.items():
                if name not in ("spacing", "density"):
                    self.assertTrue(
                        all(v is None for v in curve["estimate"] + curve["se"])
                    )
