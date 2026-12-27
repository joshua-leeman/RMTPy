import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble, ensemble_execution, ensemble_timing, sampling
from tests.cdo_support import state_plan
from tests.test_ensemble_results import specification


class EnsembleExecution(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "results", root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.p = specification("delays")
        self.opts = dict(store=self.store, scratch=self.work, count=7)

    def test_default_combined_and_measured_adaptation(self):
        a = api.ensemble(self.p, **self.opts)
        self.assertEqual(a.execution["policy"], (32, 30.0, False))
        saved = []
        write = ensemble._checkpoint

        def record(state, space):
            saved.append(state.completed)
            write(state, space)

        with patch.object(ensemble, "_checkpoint", record):
            b = api.ensemble(
                self.p,
                **self.opts,
                checkpoint_every=3,
                checkpoint_seconds=10.0,
                adaptive=True,
            )
        self.assertEqual(a, b)
        self.assertEqual(saved[:2], [0, 1])
        self.assertEqual(saved[-1], 7)
        self.assertGreater(b.execution["checkpoint_seconds"], 0)
        self.assertTrue(
            all(0 < j - i <= 3 for i, j in zip(saved, saved[1:], strict=False))
        )
        self.assertLessEqual(b.execution["adaptive_count"], 3)
        self.assertEqual(b.execution["checkpoints"], len(saved))

    def test_precision_conflict_both_orders_and_reopen(self):
        req = dict(
            units="1",
            quantity="delta_survival",
            method="hoeffding",
            scope="simultaneous",
            assume_complete=True,
            numerical_error=1e-10,
            difference=0.2,
        )
        schedule = api.plan_ensemble(
            state_plan("GUE", times=(0.25, 0.75), initial=1),
            statistic=dict(kind="populations", contrasts=[[1, 0], [0, 1]]),
            precision=req,
            store=self.store,
            scratch=self.work,
            budget=dict(max_attempts=7),
            adaptive=True,
        )
        obj = api.execute_ensemble(schedule)
        points = obj.metadata["precision"]["points"]
        self.assertEqual(points[0]["estimate"], -points[1]["estimate"])
        self.assertEqual(points[0]["se"], points[1]["se"])
        self.assertEqual(points[0]["precision"], "shortfall")
        self.assertEqual(obj.execution["count_shortfall"], 3499)
        self.assertEqual(obj.execution["attempts"], 7)
        self.work.rmdir()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            saved = api.load(obj.id, store=self.store)
        self.assertEqual(saved, obj)
        self.assertEqual(saved.execution, {})

    def test_workers_threads_and_current_allocation(self):
        settings = {k: os.environ.get(k) for k in ensemble_timing.THREADS}
        records = []
        for w, t in ((1, 1), (2, 1), (1, 2)):
            s = api.plan_ensemble(
                self.p,
                **self.opts,
                workers=w,
                threads=t,
                retention="receipt",
                budget=dict(cores=2, max_attempts=7),
            )
            result = api.execute_ensemble(s)
            report = result.execution
            self.assertEqual(set(report["threads"].values()), {t})
            self.assertEqual(report["workers"], w)
            self.assertGreater(report["peak_memory"], 0)
            self.assertGreater(report["seconds"], 0)
            self.assertEqual(report["core_seconds"], w * t * report["seconds"])
            self.assertEqual(settings, {k: os.environ.get(k) for k in settings})
            self.assertLessEqual(report["peak_bytes"], s.selected["cost"]["peak_bytes"])
            self.assertEqual(report["peak_inodes"], 3)
            if t == 1:
                records.append(report["measurement"])
            if w == 2:
                self.assertGreater(report["peak_worker"], 0)
                again = api.execute_ensemble(s, resume=True, max_attempts=0)
                self.assertEqual(again, result)
                self.assertEqual(again.execution["attempts"], 0)
                self.assertNotIn("measurement", again.execution)
            self.assertTrue(api.cleanup_ensemble(result, scratch=self.work))
        s = api.plan_ensemble(
            self.p, **self.opts, retention="receipt", measurements=records
        )
        self.assertEqual(s.comparison_seconds, sum(r["seconds"] for r in records))

    def test_preflight_budget_and_no_raise_on_resume(self):
        s = api.plan_ensemble(self.p, **self.opts, budget=dict(max_attempts=7))
        with patch.object(ensemble_execution, "_supervise", side_effect=AssertionError):
            for kw in (
                dict(max_attempts=6),
                dict(max_attempts=8, resume=True),
                dict(resume=1),
            ):
                with self.assertRaises(ValueError):
                    api.execute_ensemble(s, **kw)
        with self.assertRaises(ValueError):
            api.plan_ensemble(self.p, count=4, store=self.store, scratch=None)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_deadline_terminates_only_current_operation(self):
        template = api.plan_ensemble(self.p, **self.opts)
        row = dict(
            workload=template.request["workload"],
            count=7,
            workers=1,
            threads=1,
            seconds=0.001,
            peak_memory=1,
            retries=0,
            outcome="0" * 64,
            regime="fresh",
        )
        s = api.plan_ensemble(
            self.p,
            **self.opts,
            measurements=[row],
            budget=dict(seconds=0.02, core_seconds=0.01),
        )
        self.assertEqual(s.selected["seconds_limit"], 0.01)
        with self.assertRaises(TimeoutError):
            api.execute_ensemble(s)
        self.assertEqual(list(self.store.iterdir()), [])

    def test_slow_verification_preserves_result_identity(self):
        obj = api.ensemble(self.p, **self.opts)
        template = api.plan_ensemble(self.p, **self.opts)
        record = dict(
            workload=template.request["workload"],
            count=7,
            workers=1,
            threads=1,
            seconds=1.0,
            peak_memory=1,
            retries=0,
            outcome="0" * 64,
            regime="fresh",
        )
        s = api.plan_ensemble(
            self.p, **self.opts, measurements=[record], budget=dict(seconds=10)
        )
        with (
            patch.object(
                ensemble_execution, "_supervise", return_value=({"id": obj.id}, 1, 1)
            ),
            patch.object(ensemble_execution, "monotonic", side_effect=[0.0, 11.0]),
            self.assertRaises(TimeoutError) as error,
        ):
            api.execute_ensemble(s)
        self.assertEqual(error.exception.result_id, obj.id)
        self.assertEqual(obj, api.load(obj.id, store=self.store))

    def test_retries_charged_to_original_index_and_allocation(self):
        sample = sampling.draw
        calls = []

        def fail(sequence, *, index, frame):
            calls.append(index)
            if index == 1 and len(calls) < 3:
                raise OSError("unfinished")
            return sample(sequence, index=index, frame=frame)

        with patch.object(sampling, "draw", fail):
            obj = api.ensemble(self.p, **self.opts, retries=2, max_attempts=9)
        self.assertEqual(obj.execution["attempts"], 9)
        self.assertEqual(obj.metadata["retries"], [["draw", 1], ["draw", 1]])
        self.assertEqual(calls, [1, 1, 1, 2, 3, 4, 5, 6, 7])
