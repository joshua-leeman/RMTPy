from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api
from tests.test_ensemble_results import specification


class EnsembleTiming(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work, self.store = root / "work", root / "store"
        self.work.mkdir()
        self.store.mkdir()
        self.p = specification("delays")
        self.enterContext(patch("os.process_cpu_count", return_value=4))
        self.key = self.plan().request["workload"]

    def plan(self, **kw):
        return api.plan_ensemble(
            self.p, store=self.store, scratch=self.work, **(dict(count=10) | kw)
        )

    def record(self, w, seconds, **kw):
        return (
            dict(
                workload=self.key,
                workers=w,
                threads=1,
                count=10,
                seconds=seconds,
                outcome="0" * 64,
                regime="fresh",
                retries=0,
                peak_memory=1,
            )
            | kw
        )

    def test_efficiency_time_cost_and_custom_target(self):
        samples = [self.record(1, 14), self.record(2, 10), self.record(4, 7)]
        for settings, target in (
            ({}, 2),
            (dict(objective="cost"), 1),
            (dict(objective="time"), 4),
            (dict(efficiency=0.5), 4),
            (dict(efficiency=0.71), 1),
        ):
            s = self.plan(measurements=samples, **settings)
            self.assertEqual(s.selected["workers"], target)
            self.assertEqual(s.comparison_seconds, 31)
        self.assertEqual(
            self.plan(measurements=samples, workers=4).selected["workers"], 4
        )

    def test_repeated_intervals_and_charge_for_numerical_threads(self):
        samples = [
            self.record(1, 12),
            self.record(2, 4, threads=2),
            self.record(2, 6, threads=2),
            self.record(2, 3, threads=2),
        ]
        s = self.plan(measurements=samples)
        row = s.selected
        self.assertEqual(row["cores"], 4)
        self.assertEqual(row["timing"]["range"], [3, 6])
        self.assertEqual(row["timing"]["efficiency"], 0.75)
        self.assertEqual(row["timing"]["core_seconds"], 16)
        self.assertEqual(row["timing"]["repetitions"], 3)

    def test_slow_or_unpaired_layout_is_not_selected(self):
        a = self.record(1, 1)
        for pair in (
            [a, self.record(2, 2)],
            [self.record(2, 0.01)],
            [a, self.record(2, 0.1, count=5)],
        ):
            self.assertEqual(self.plan(measurements=pair).selected["workers"], 1)

    def test_unmatched_and_malformed_evidence(self):
        a = self.record(1, 1)
        for change in (
            dict(regime="cold"),
            dict(workload="1" * 64),
            dict(outcome="2" * 64),
            dict(seconds=-1),
            dict(retries=1),
            dict(threads=True),
        ):
            with self.assertRaises(ValueError):
                self.plan(measurements=[a, self.record(2, 0.25) | change])
        with self.assertRaises(ValueError):
            self.plan(checkpoint_every=2, measurements=[a])

    def test_startup_cannot_hide_a_feasible_measured_count(self):
        data = [self.record(1, 1), self.record(1, 2, count=20)]
        z = self.plan(measurements=data, budget=dict(seconds=1.2))
        self.assertEqual(z.count, 10)
        z = self.plan(measurements=data, budget=dict(seconds=1.2), count=None)
        self.assertEqual(z.count, 10)

    def test_parallel_smaller_timed_count_and_time_limits(self):
        data = [self.record(1, 8), self.record(2, 5)]
        z = self.plan(
            count=None, measurements=data, budget=dict(seconds=7, max_attempts=14)
        )
        self.assertEqual(z.count, 10)
        self.assertEqual(z.selected["workers"], 2)
        for caps in (dict(core_seconds=5), dict(seconds=4), dict(seconds=0)):
            self.assertIsNone(self.plan(measurements=data, budget=caps).selected)
        self.assertIsNone(self.plan(budget=dict(seconds=9)).selected)
