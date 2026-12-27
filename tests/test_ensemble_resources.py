from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble_resources, ensemble_store, sampling
from tests.test_ensemble_results import specification


class EnsembleResources(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work, self.store = root / "work", root / "store"
        self.work.mkdir()
        self.store.mkdir()
        self.p = specification("delays")

    def schedule(self, **kw):
        return api.plan_ensemble(self.p, store=self.store, scratch=self.work, **kw)

    def test_unknown_capacity_requires_limits(self):
        with (
            patch.object(ensemble_store, "available", return_value=(None, None)),
            patch.object(
                ensemble_resources.psutil, "virtual_memory", side_effect=OSError
            ),
            patch("os.process_cpu_count", return_value=None),
        ):
            s = self.schedule(count=3)
            self.assertIsNone(s.selected)
            self.assertEqual(len(s.limits["unknown"]), 6)
            caps = dict(max_memory=2**31, cores=1, max_bytes=2**20, max_inodes=3)
            self.assertEqual(self.schedule(count=3, budget=caps).count, 3)
            for omit in caps:
                short = {k: v for k, v in caps.items() if k != omit}
                self.assertIsNone(self.schedule(count=3, budget=short).selected)
            self.assertEqual(ensemble_resources.memory_limit(100, 0.5), 50)
            with self.assertRaises(MemoryError):
                ensemble_resources.memory_limit(None, 0.5)

    def test_stricter_detected_capacity_and_changed_limits(self):
        s = self.schedule(count=9, budget=dict(max_bytes=2**25, max_inodes=30))
        with patch.object(ensemble_store, "available", return_value=(2**23, 2)):
            new = self.schedule(count=9, budget=s.limits["budget"])
            self.assertIsNone(new.selected)
            self.assertEqual(new.limits["store"]["max_inodes"], 2)
            with self.assertRaises(ensemble_store.CapacityError):
                api.execute_ensemble(s)
        with patch("os.process_cpu_count", return_value=1):
            self.assertIsNone(
                self.schedule(workers=2, count=9, budget=dict(cores=4)).selected
            )

    def test_all_combined_storage_boundaries(self):
        c = self.schedule(count=21).selected["cost"]
        self.assertEqual(c["peak_inodes"], 3)
        self.assertGreaterEqual(c["peak_bytes"], 2 * c["checkpoint_bytes"] + 4096)
        self.assertGreaterEqual(
            c["peak_bytes"], c["publication_bytes"] + c["checkpoint_bytes"] + 4096
        )
        for k, label in (("max_bytes", "peak_bytes"), ("max_inodes", "peak_inodes")):
            fits = self.schedule(count=21, budget={k: c[label]})
            fails = self.schedule(count=21, budget={k: c[label] - 1})
            self.assertEqual(fits.count, 21)
            self.assertLess(fails.count, 21)

    def test_budget_optimum_matches_enumeration(self):
        for workers in (1, 2):
            limit = self.schedule(count=37, workers=workers).selected["cost"][
                "peak_bytes"
            ]
            costs = [
                self.schedule(count=n, workers=workers).selected["cost"]["peak_bytes"]
                for n in range(workers, 60)
            ]
            expected = max(n for n, v in enumerate(costs, workers) if v <= limit)
            s = self.schedule(
                budget=dict(max_bytes=limit, max_attempts=59), workers=workers
            )
            self.assertEqual(s.count, expected)

    def test_memory_reserve_and_worker_threads(self):
        with patch("os.process_cpu_count", return_value=4):
            for reserve in (0.5, 0.3, 0.25):
                limits = self.schedule(
                    count=8, reserve=reserve, budget=dict(max_memory=1000000)
                ).limits
                self.assertEqual(limits["memory"], int((1 - reserve) * 1000000))
            a = self.schedule(count=5)
            b = self.schedule(count=5, workers=2, threads=2)
            self.assertGreater(b.selected["cost"]["memory"], a.selected["cost"]["memory"])
            for cores in (0, 1, 3):
                self.assertIsNone(
                    self.schedule(
                        workers=2, threads=2, count=5, budget=dict(cores=cores)
                    ).selected
                )

    def test_no_large_group_allocation_or_partial_staging(self):
        bad = specification("enhancement")
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaises(MemoryError):
                api.ensemble(
                    bad,
                    count=3,
                    groups=10**15,
                    store=self.store,
                    scratch=self.work,
                    max_memory=2**30,
                )
            for caps in (dict(max_bytes=8192), dict(max_inodes=2)):
                with self.assertRaises(ensemble_store.CapacityError):
                    api.ensemble(
                        self.p, store=self.store, scratch=self.work, count=3, **caps
                    )
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertEqual(list(self.store.iterdir()), [])

    def test_unknown_memory_for_grid_precision(self):
        from tests.test_ensemble_level import experiment

        prepared = experiment()

        options = dict(
            count=5,
            store=self.store,
            scratch=self.work,
            statistic=dict(kind="transmission"),
            precision=dict(units="1", quantity="m0_T_0", half_width=0.2),
        )
        with patch.object(
            ensemble_resources.psutil, "virtual_memory", side_effect=OSError("unknown")
        ):
            self.assertEqual(api.plan_ensemble(prepared, **options).count, 0)
            s = api.plan_ensemble(prepared, **options, budget=dict(max_memory=2**31))
            self.assertEqual(s.count, 5)
            self.assertIn("max_memory", s.limits["unknown"])

    def test_initial_measurement_capacity_accepts_a_supplied_limit(self):
        from tests.test_indexed_spectrum import GUE_INPUT, RAW_LEVELS

        def prepare(**kw):
            return api.plan(
                GUE_INPUT,
                "spectra",
                sequence=api.Sequence(5),
                measurements=RAW_LEVELS,
                **kw,
            )

        reference = prepare()
        with patch.object(
            ensemble_resources.psutil, "virtual_memory", side_effect=OSError("unknown")
        ):
            with self.assertRaisesRegex(MemoryError, "Unknown"):
                prepare()
            with self.assertRaises(MemoryError):
                prepare(max_memory=1)
            self.assertEqual(prepare(max_memory=2**30).id, reference.id)
        with patch.object(ensemble_resources.psutil, "virtual_memory") as detected:
            detected.return_value.available = 1
            with self.assertRaises(MemoryError):
                prepare(max_memory=2**30)
