import csv
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from rmtpy import api, ensemble_store, sampling, solves, survival
from rmtpy.families import states
from tests.cdo_support import state_plan


class EnsembleSurvivalChange(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = root / "results"
        self.scratch = root / "scratch"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = state_plan("GUE", times=[0.0, -0.75], initial=1)

    def measure(self, plan=None, count=4, **settings):
        return api.ensemble(
            plan or self.plan,
            count=count,
            observable="delta_survival",
            store=self.store,
            **settings,
        )

    def test_selection_precedes_sampling(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for times in (
                (True, 0.5),
                (-1, np.bool_(False)),
                (0, math.inf),
                (None, 0),
                ((0, 1),),
            ):
                with self.assertRaises(ValueError):
                    state_plan(times=times)
            for order in (
                (1, 1),
                (False, 1),
                (1.0, 0),
                (1, 2),
                (),
                (1,),
                [1, 0, 1],
                "10",
                True,
            ):
                with self.assertRaises(ValueError):
                    self.measure(contrast=order)
            for plan in (
                replace(self.plan, times=(0.0, 1.0, 2.0)),
                replace(self.plan, times=(0.0, math.nan)),
                replace(self.plan, times=(False, 0.0)),
                replace(self.plan, times=(0.0, math.inf)),
                replace(self.plan, times=(0.0,)),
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
                dict(contrast=(0, 0)),
            ):
                with self.assertRaises(ValueError):
                    self.measure(**settings)
            for observable in (None, "survival", "sum_T", "populations"):
                with self.assertRaises(ValueError):
                    api.ensemble(
                        self.plan, count=1, store=self.store, observable=observable
                    )
            with patch.object(survival.psutil, "virtual_memory") as memory:
                memory.return_value.available = 1
                with self.assertRaises(MemoryError):
                    self.measure()
        self.assertFalse(list(self.store.iterdir()))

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

    def test_one_solve_per_pair_and_signed_order(self):
        with (
            patch.object(sampling, "draw", wraps=sampling.draw) as draw,
            patch.object(states, "eigensystem", wraps=states.eigensystem) as solve,
            patch.object(states, "amplitudes", wraps=states.amplitudes) as evolve,
        ):
            forward = self.measure()
        self.assertEqual(
            (draw.call_count, solve.call_count, evolve.call_count), (4, 4, 4)
        )
        self.assertTrue(all(c.kwargs["vectors"] for c in solve.call_args_list))
        self.assertTrue(
            all(c.kwargs["times"] == self.plan.times for c in evolve.call_args_list)
        )
        self.assertLess(forward.values["estimate"], 0)
        self.assertGreater(forward.values["se"], 0)
        self.assertEqual(forward.metadata["contrast"], [1, 0])
        self.assertEqual(forward.metadata["times"], [0.0, -0.75])
        self.assertEqual(
            forward,
            self.measure(
                contrast=[1, 0], workers=2, scratch=self.scratch, checkpoint_every=2
            ),
        )
        reverse = self.measure(contrast=(0, 1))
        swapped = self.measure(replace(self.plan, times=self.plan.times[::-1]))
        self.assertEqual(len({forward.id, reverse.id, swapped.id}), 3)
        self.assertEqual(
            reverse.values,
            dict(estimate=-forward.values["estimate"], se=forward.values["se"]),
        )
        self.assertEqual(swapped.values, reverse.values)
        self.assertEqual(reverse.metadata["coordinates"], forward.metadata["coordinates"])
        self.assertEqual(
            swapped.metadata["coordinates"], forward.metadata["coordinates"][::-1]
        )

    def test_identical_times_require_two_qualified_endpoints(self):
        for t in (0.0, -0.75, 1e9):
            plan = replace(self.plan, times=(t, t))
            forward = self.measure(plan)
            reverse = self.measure(plan, contrast=(0, 1))
            self.assertNotEqual(forward.id, reverse.id)
            self.assertEqual(forward.values, reverse.values)
            if t == 1e9:
                self.assertEqual(
                    forward.metadata["unresolved"],
                    [dict(position=i, reasons=["phase_unresolved"]) for i in (0, 1)],
                )
                self.assertEqual(forward.values, dict(estimate=None, se=None))
            else:
                self.assertEqual(forward.values, dict(estimate=0.0, se=0.0))

    def test_each_trace_veto_and_both_reasons(self):
        original = states.measure
        for j in (0, 1):
            for late in (False, True):
                times = [0.375, 0.75]
                if late:
                    times[j] = 1e9

                def altered(*args, position=j, **kwargs):
                    row = original(*args, **kwargs)
                    if row.index != 3:
                        return row
                    p = row.populations.copy()
                    p[:, position] = 0
                    p[1, position] = math.nextafter(1.0, 2.0)
                    return replace(row, populations=p, norm_error=p.sum(axis=0) - 1)

                with patch.object(states, "measure", altered):
                    result = self.measure(
                        replace(self.plan, times=tuple(times)), contrast=(0, 1)
                    )
                reasons = ["trace_unresolved"] + ["phase_unresolved"] * late
                self.assertEqual(
                    result.metadata["unresolved"], [dict(position=j, reasons=reasons)]
                )
                self.assertEqual(result.metadata["retained"], 4)
                self.assertEqual(result.metadata["failures"], [])
                self.assertEqual(result.values, dict(estimate=None, se=None))
                axes = Figure().subplots()
                self.assertFalse(api.plot(result, axes=axes, predictions=[]))
                self.assertIn("t" + "AB"[j], axes.get_title())
                for reason in reasons:
                    self.assertIn(reason.replace("_", " "), axes.get_title())

    def test_complete_resume_reuses_both_columns(self):
        with (
            patch.object(ensemble_store, "_publish", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.measure(scratch=self.scratch)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            settings = dict(scratch=self.scratch, resume=True, max_attempts=0)
            with self.assertRaises(ValueError):
                self.measure(contrast=(0, 1), **settings)
            actual = self.measure(**settings)
        self.assertFalse(list(self.scratch.iterdir()))
        self.assertEqual(actual, self.measure())

    def test_prediction_binds_selection_and_preserves_zero(self):
        obj = self.measure(
            replace(self.plan, times=(-0.5, -0.5)), contrast=(0, 1), scratch=self.scratch
        )
        self.scratch.rmdir()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            result = api.load(obj.id, store=self.store)
            keys = (
                "measurement_id",
                "observable",
                "initial",
                "times",
                "time_unit",
                "units",
                "contrast",
            )
            model = dict(
                law="fixed",
                source="Equal times",
                value=0.0,
                **{k: result.metadata[k] for k in keys},
            )
            prediction = api.predict(result, model=model, reference=None)
            self.assertEqual(
                api.load(api.attach(result, prediction), store=self.store), prediction
            )
            for change in (
                dict(times=[0.5, 0.5]),
                dict(contrast=[1, 0]),
                dict(contrast=[False, 1]),
                dict(initial=0),
                dict(units="E"),
                dict(time_unit="s"),
                dict(observable="survival"),
                dict(measurement_id="0" * 64),
            ):
                with self.assertRaises(ValueError):
                    api.predict(result, model=model | change, reference=None)
            axes = Figure().subplots()
            bar, _ = api.plot(result, axes=axes, predictions=[prediction])
            self.assertIn("P(tA) − P(tB)", axes.get_ylabel())
            self.assertIn("1/E", axes.get_xlabel())
            self.assertTrue(bar.has_yerr)
            for item in (result, prediction):
                path = self.store / (item.id + ".csv")
                api.export(item, selection="values_and_errors", destination=path)
                with path.open() as file:
                    (row,) = csv.DictReader(file)
                self.assertEqual(row["contrast"], "[0, 1]")
                self.assertEqual(row["times"], "[-0.5, -0.5]")
                if item == result:
                    self.assertEqual(row["se"], "0.0")
