import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, probes, solves, store
from rmtpy.sweep_plots import plot_saved
from tests.scattering_support import sweep
from tests.test_indexed_scheduler import fixture, generated_job


class DeferredTheoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_sample(self, family="correlations", indices=(1, 2, 3, 4, 5), **options):
        plan = sweep(
            family,
            multipliers=(0.5,),
            pairs=((0, 0, 1, 1),),
            directions=((0, 1),),
            **options,
        )
        return api.save(api.sample(plan, indices=indices, workers=1), store=self.root)

    def predict(self, run):
        model = dict(law="optical", branch="GUE", inner_order=16)
        return api.predict(run, model=model, reference=None)

    def attach(self, run):
        return api.attach(run, self.predict(run))

    def figures(self, run, curve):
        result = api.estimate(
            run, statistic=dict(kind=run.plan.experiment), uncertainty="delete_group"
        )
        plot_saved(run.store, api.attach(run, result), [curve], show_uncertainty=True)

    def objects(self):
        return {
            p: p.read_bytes() for p in (self.root / "objects").rglob("*") if p.is_file()
        }

    def test_all_families_defer_then_match_inline_without_statistics_or_sampling(self):
        for family in ("correlations", "enhancement"):
            run = self.run_sample(family)
            expected = self.predict(run)
            with (
                patch.object(api, "estimate", side_effect=AssertionError),
                patch.object(api, "sample", side_effect=AssertionError),
                patch.object(solves, "eigensystem", side_effect=AssertionError),
            ):
                saved = api.load(
                    self.attach(api.load(run.id, store=self.root)), store=self.root
                )
                self.assertEqual(saved.calculation_digest, expected.calculation_digest)
                for field, array in expected.values.items():
                    np.testing.assert_array_equal(array, saved.values[field])

    def test_forced_correlation_completion_reuses_mandatory_transmission_references(self):
        run = self.run_sample()
        with patch.object(probes, "bind", side_effect=AssertionError):
            prediction = self.predict(run)
            np.testing.assert_array_equal(
                prediction.values["energies"], run.plan.binding["energies"]
            )
            self.assertEqual(prediction.details["placement_law"], "optical")

    def test_pending_transmission_phase_is_not_a_valid_saved_run(self):
        run = self.run_sample()
        with self.assertRaises((ValueError, TypeError)):
            api.save(self.predict(run), store=self.root)
        self.assertEqual(len(list((self.root / "objects").iterdir())), 1)

    def test_required_transmission_failure_is_not_deferred(self):
        with (
            patch.object(probes.placement, "solve", side_effect=ValueError("no width")),
            patch.object(api, "sample", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "no width"):
                self.run_sample()
            self.assertFalse(self.objects())

    def test_force_recomputes_without_changing_measured_results(self):
        run = self.run_sample()
        first = self.attach(run)
        before = self.objects()
        self.assertEqual(self.attach(run), first)
        self.assertEqual(before, self.objects())
        np.testing.assert_array_equal(
            run.amplitudes, api.load(run.id, store=self.root).amplitudes
        )

    def test_calculation_failure_leaves_pending_or_completed_archives_unchanged(self):
        run = self.run_sample()
        for done in (False, True):
            if done:
                self.attach(run)
            before = self.objects()
            with (
                patch(
                    "rmtpy.theory.sweep._finite", side_effect=RuntimeError("quadrature")
                ),
                self.assertRaisesRegex(RuntimeError, "quadrature"),
            ):
                self.attach(run)
            self.assertEqual(before, self.objects())

    def test_plot_failure_keeps_theory_and_retry_reuses_it(self):
        run = self.run_sample()
        curve = self.attach(run)
        with (
            patch.object(api, "plot", side_effect=RuntimeError("render")),
            self.assertRaisesRegex(RuntimeError, "render"),
        ):
            self.figures(run, curve)
        self.assertEqual(api.load(curve, store=self.root).parent_id, run.id)
        with patch.object(api, "predict", side_effect=AssertionError):
            self.figures(run, curve)
        self.assertTrue(list(self.root.glob("*_plot.png")))

    def test_lock_excludes_simultaneous_completion_and_releases_after_failure(self):
        run = self.run_sample()
        before = self.objects()
        with (
            patch.object(store, "_commit", side_effect=OSError("fault")),
            self.assertRaisesRegex(OSError, "fault"),
        ):
            self.attach(run)
        self.assertEqual(before, self.objects())
        key = self.attach(run)
        with patch.object(store, "_commit", side_effect=AssertionError):
            self.assertEqual(key, self.attach(run))

    def test_valid_undefined_enhancement_counts_as_completed(self):
        run = self.run_sample("enhancement", contacts=np.eye(4, 3) * [0, 1, 1])
        curve = api.load(self.attach(run), store=self.root)
        self.assertFalse(curve.values["valid"].any())
        self.assertTrue(np.isnan(curve.values["F"]).all())
        self.assertTrue(curve.details["reason"])

    def test_aggregation_reuses_theory(self):
        a, b = self.run_sample(), self.run_sample(indices=(6, 7))
        key = self.attach(a)
        pool = api.save(api.pool([b, a]), store=self.root)
        self.assertEqual(api.load(key, store=self.root).parent_id, a.id)
        np.testing.assert_array_equal(
            self.predict(a).values["normal"], self.predict(pool).values["normal"]
        )
        self.assertNotEqual(self.attach(pool), key)

    def test_aggregation_pending_override_and_mixed_execution_policies(self):
        a, b = self.run_sample(), self.run_sample(indices=(6, 7))
        prior = self.predict(a)
        api.attach(a, prior)
        with patch.object(api, "predict", side_effect=AssertionError):
            pool = api.save(api.pool([a, b]), store=self.root)
            with self.assertRaises(ValueError):
                api.attach(pool, prior)
            self.assertEqual(len(pool.rows), 7)

    def test_cluster_workers_skip_and_merge_runs_theory_once_or_defers(self):
        spec = fixture(self.root / "generated", "correlations", realizs=4, tasks=2)
        run = api.load(generated_job(spec).name, store=spec.directory)
        self.assertEqual(len(run.receipts), 2)
        self.assertEqual(len(list((run.store / "objects").iterdir())), 1)
        key = self.attach(run)
        self.assertEqual(api.load(key, store=run.store).parent_id, run.id)

    def test_measurement_figures_are_refreshed_in_place_and_unrelated_files_survive(self):
        run = self.run_sample()
        key = self.attach(run)
        other = self.root / "other.png"
        other.write_bytes(b"kept")
        self.figures(run, key)
        paths = list(self.root.glob("*_plot.png"))
        self.assertEqual(len(paths), 1)
        paths[0].write_bytes(b"old")
        self.figures(run, key)
        self.assertGreater(paths[0].stat().st_size, 1000)
        self.assertEqual(other.read_bytes(), b"kept")

    def test_boolean_validation_and_inconsistent_status_are_rejected(self):
        run = self.run_sample()
        with self.assertRaises(ValueError):
            api.estimate(
                run,
                statistic=dict(kind="correlations", conditional=1, contrast=(0, 0)),
                uncertainty="delete_group",
            )
        curve = self.predict(run)
        with self.assertRaises(ValueError):
            api.attach(
                run,
                replace(
                    curve,
                    details=curve.details | {"measurement_id": "other"},
                    calculation_digest=None,
                ),
            )
