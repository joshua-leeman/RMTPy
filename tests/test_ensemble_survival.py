import csv
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from rmtpy import api, sampling, solves, survival
from rmtpy.families import states
from tests.cdo_support import state_plan


class EnsembleSurvival(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = root / "results"
        self.scratch = root / "scratch"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = state_plan("GUE", times=[-0.75], initial=1)

    def measure(self, plan=None, count=4, **settings):
        return api.ensemble(
            plan or self.plan,
            count=count,
            observable="survival",
            store=self.store,
            **settings,
        )

    def test_selection_precedes_sampling(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for plan in (
                replace(self.plan, times=(0.0, 1.0)),
                replace(self.plan, times=(math.inf,)),
                replace(self.plan, times=(math.nan,)),
                replace(self.plan, fields=("populations",)),
                replace(self.plan, coordinate="ensemble"),
                replace(self.plan, initial=False),
                replace(self.plan, initial=-1),
                replace(self.plan, initial=4),
                replace(self.plan, initial=1.0),
                replace(self.plan, evolution="other"),
                type(self.plan)(self.plan.sequence),
            ):
                with self.assertRaises(ValueError):
                    self.measure(plan)
            for settings in (
                dict(channel=0),
                dict(groups=3),
                dict(direction=(0, 1)),
                dict(contrast=(0, 1)),
            ):
                with self.assertRaises(ValueError):
                    self.measure(**settings)
            for observable in (None, "sum_T", "populations"):
                with self.assertRaises(ValueError):
                    api.ensemble(
                        self.plan, count=1, store=self.store, observable=observable
                    )
            with patch.object(survival.psutil, "virtual_memory") as memory:
                memory.return_value.available = 1
                with self.assertRaises(MemoryError):
                    self.measure()
        self.assertFalse(list(self.store.iterdir()))

    def test_physical_basis_same_result_with_two_workers(self):
        result = self.measure()
        self.assertEqual(
            result, self.measure(workers=2, scratch=self.scratch, checkpoint_every=2)
        )
        self.assertEqual(result.metadata["initial"], 1)
        self.assertEqual(result.metadata["time"], -0.75)
        self.assertEqual(result.metadata["time_unit"], "1/E")
        self.assertEqual(result.metadata["units"], "1")
        self.assertEqual(result.metadata["measurement_id"], self.plan.measurement_id)
        self.assertEqual(result.metadata["retained"], 4)
        self.assertEqual(set(result.values), {"estimate", "se"})
        self.assertFalse(list(self.scratch.iterdir()))
        self.assertEqual(len(list(self.store.iterdir())), 1)
        for plan in (
            replace(self.plan, times=(0.75,)),
            replace(self.plan, initial=2),
            replace(self.plan, evolution="mixed"),
        ):
            self.assertNotEqual(self.measure(plan).id, result.id)

    def test_failed_solves_keep_original_indices(self):
        original = states.eigensystem
        for retained in (0, 1, 2):
            calls = iter(range(1, 5))

            def solve(matrix, *, vectors, keep=retained, indices=calls):
                if next(indices) in (2, 4)[:keep]:
                    return original(matrix, vectors=vectors)
                return solves.Eigensystem(
                    np.full(len(matrix), np.nan), None, 1, "solver_status"
                )

            with (
                patch.object(states, "eigensystem", side_effect=solve) as attempts,
                patch.object(states, "amplitudes", wraps=states.amplitudes) as evolutions,
            ):
                result = self.measure(scratch=self.scratch, checkpoint_every=1)
            self.assertEqual(attempts.call_count, 4)
            self.assertEqual(evolutions.call_count, retained)
            self.assertEqual(
                result.metadata["failures"],
                [
                    [i, ["solver_status"]]
                    for i in range(1, 5)
                    if i not in (2, 4)[:retained]
                ],
            )
            self.assertEqual(
                result.metadata["status"],
                ("no_support", "one_observation", "ok")[retained],
            )
            self.assertEqual(result.values["estimate"] is None, retained == 0)
            self.assertEqual(result.values["se"] is None, retained < 2)

    def test_refuse_mismatched_receipts_even_with_fresh_checksum(self):
        original = sampling._worker
        for fault in (
            "worker",
            "key",
            "leakage",
            "norm",
            "residual",
            "frame",
            "checksum",
        ):

            def alter(plan, assignment, mode=fault):
                receipt = original(plan, assignment)
                (row,) = receipt.observations
                if mode == "checksum":
                    return replace(receipt, checksum="a" * 64)
                if mode == "worker":
                    receipt = replace(receipt, worker=99)
                else:
                    row = replace(
                        row,
                        **{
                            "key": dict(key_digest="0" * 64),
                            "norm": dict(norm_error=np.array([0.1])),
                            "leakage": dict(leakage=np.array([0.1])),
                            "frame": dict(frame_digest="0" * 64),
                            "residual": dict(residual=None),
                        }[mode],
                    )
                    receipt = replace(receipt, observations=(row,))
                return replace(receipt, checksum=sampling._checksum(receipt))

            with patch.object(sampling, "_worker", alter), self.assertRaises(ValueError):
                self.measure()
        self.assertFalse(list(self.store.iterdir()))

    def test_collective_trace_and_phase_remain_separate(self):
        original = states.measure
        for trace, phase in ((True, False), (True, True), (False, True)):

            def altered(*args, high=trace, late=phase, **kwargs):
                row = original(*args, **kwargs)
                if high and row.index == 1:
                    p = np.zeros_like(row.populations)
                    p[1] = np.nextafter(1.0, 2.0)
                    row = replace(row, populations=p, norm_error=p.sum(axis=0) - 1)
                if late and row.index == 2:
                    row = replace(row, residual=2.0**-24)
                return row

            with patch.object(states, "measure", altered):
                result = self.measure()
            self.assertEqual(result.metadata["failures"], [])
            self.assertEqual(result.metadata["retained"], 4)
            self.assertEqual(
                result.metadata["unresolved"],
                ["trace_unresolved"] * trace + ["phase_unresolved"] * phase,
            )
            self.assertEqual(result.values, dict(estimate=None, se=None))
            axes = Figure().subplots()
            self.assertFalse(api.plot(result, predictions=[], axes=axes))
            self.assertIn("unavailable", axes.get_title())

    def test_phase_uses_physical_residual_and_doublet_splitting(self):
        original = states.measure

        def residual(*args, **kwargs):
            return replace(original(*args, **kwargs), residual=2.0**-24)

        with patch.object(states, "measure", residual):
            result = self.measure(state_plan("Poisson", frame="GSE", times=[1.0]))
        self.assertEqual(result.metadata["status"], "ok")
        self.assertEqual(result.metadata["residual_role"], "auxiliary frame")
        self.assertEqual(result.metadata["diagnostics"]["residual_times_time"], 2.0**-24)

        def split(*args, **kwargs):
            row = original(*args, **kwargs)
            return replace(
                row, energies=np.array([-1.0, -1.0 + 2.0**-24, 1.0, 1.0]), residual=0.0
            )

        with patch.object(states, "measure", split):
            result = self.measure(state_plan("GSE", times=[1.0]))
        self.assertEqual(result.metadata["diagnostics"]["max_split_phase"], 2.0**-24)
        self.assertEqual(result.metadata["unresolved"], ["phase_unresolved"])
        self.assertIsNone(result.values["estimate"])

    def test_unrepresentable_deletion_error_is_not_zero(self):
        original = states.measure

        def near(*args, **kwargs):
            row = original(*args, **kwargs)
            p = np.zeros_like(row.populations)
            p[1] = 1.0
            p[0] = (row.index - 1) * math.ulp(0.0)
            return replace(row, populations=p, norm_error=p.sum(axis=0) - 1)

        with patch.object(states, "measure", near):
            result = self.measure(count=2)
        self.assertEqual(result.metadata["status"], "range")
        self.assertEqual(result.values, dict(estimate=1.0, se=None))

    def test_fixed_comparison_and_export_after_scratch_removal(self):
        result = self.measure(replace(self.plan, times=(0.0,)), scratch=self.scratch)
        self.scratch.rmdir()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            saved = api.load(result.id, store=self.store)
            self.assertEqual(saved.values, dict(estimate=1.0, se=0.0))
            model = dict(
                law="fixed",
                value=1.0,
                source="Exact origin",
                **{
                    k: saved.metadata[k]
                    for k in (
                        "observable",
                        "initial",
                        "time",
                        "time_unit",
                        "units",
                        "measurement_id",
                    )
                },
            )
            prediction = api.predict(saved, model=model, reference=None)
            key = api.attach(saved, prediction)
            self.assertEqual(api.load(key, store=self.store), prediction)
            for item in (saved, prediction):
                destination = self.store / (item.id + ".csv")
                api.export(item, selection="values_and_errors", destination=destination)
                with destination.open() as f:
                    (record,) = csv.DictReader(f)
                self.assertEqual(record["observable"], "survival")
                self.assertEqual(record["initial"], "1")
                self.assertEqual(record["time_unit"], "1/E")
            for change in (
                dict(time=1.0),
                dict(initial=0),
                dict(units="E"),
                dict(observable="T"),
                dict(time_unit="E"),
                dict(measurement_id="0" * 64),
            ):
                with self.assertRaises(ValueError):
                    api.predict(saved, model=model | change, reference=None)
