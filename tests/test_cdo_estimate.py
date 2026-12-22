from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from rmtpy.families.states import _cohorts, measure
from tests.cdo_support import SavedStates, state_plan


class StateContracts(SavedStates):
    def test_preparation_grid_component_and_ownership(self):
        times = np.array([1.0, 0.0, -2.0])
        plan = state_plan("Poisson", frame="GSE", times=times)
        times[:] = 0
        self.assertEqual(plan.times, (1.0, 0.0, -2.0))
        for kwargs in (
            dict(initial=-1),
            dict(initial=True),
            dict(initial=4),
            dict(tile=0),
            dict(evolution="float16"),
            dict(times=[np.nan]),
            dict(times=[]),
            dict(coordinate="fit"),
        ):
            with self.assertRaises(ValueError):
                state_plan(**kwargs)
        with self.assertRaises(ValueError):
            measure(api.draw(plan.sequence, index=1), plan=plan)
        item = api.draw(plan.sequence, index=1, frame=True)
        item.matrix[0, 0] += 1
        with self.assertRaises(ValueError):
            measure(item, plan=plan)
        item = api.draw(plan.sequence, index=1, frame=True)
        row = measure(item, plan=plan)
        self.assertIsNotNone(row.frame_fingerprint)
        copied = row.energies.copy()
        item.levels.fill(0)
        assert_array_equal(row.energies, copied)
        self.assertFalse(row.energies.flags.writeable)

    def test_no_implicit_reference_or_substitution(self):
        run = self.save()
        for plan in (
            state_plan(times=[1.2, 0, -0.4, 3, 1.20000000001]),
            state_plan(initial=1),
            state_plan("GUE"),
            state_plan("Poisson", frame="GOE"),
            state_plan(evolution="mixed"),
        ):
            other = self.save(plan)
            with self.assertRaises(ValueError):
                self.predict(run, reference=other)
            with self.assertRaises(ValueError):
                api.pool([run, other])
        spectrum = api.plan(
            run.plan.generation,
            "spectra",
            sequence=run.plan.sequence,
            measurements=dict(fields=["energies"], coordinate="raw"),
        )
        with self.assertRaises(ValueError):
            self.predict(run, reference=self.save(spectrum))
        for options in (
            {"window": "hard"},
            {"coordinate": "ensemble"},
            {"times": run.plan.times},
            {"reference_id": run.id},
        ):
            with self.assertRaises(ValueError):
                self.predict(run, **options)
        other = self.save(indices=(6, 7, 8, 9, 10))
        with self.assertRaises(ValueError):
            api.predict(
                run, model=dict(law="measured", reference_id=run.id), reference=other
            )
        receipts = tuple(replace(r, environment=()) for r in other.receipts)
        with self.assertRaises(ValueError):
            _cohorts(run, replace(other, receipts=receipts))

    def test_pool_extension_and_fresh_attachments_without_sampling(self):
        a = self.save(indices=(1, 2))
        b = api.save(
            api.continue_sequence(a, sequence=a.plan.sequence, count=3), store=self.store
        )
        c = self.save(state_plan(seed=45), indices=(1, 2, 3))
        with (
            patch("rmtpy.sampling.draw", side_effect=AssertionError),
            patch("rmtpy.families.states.eigensystem", side_effect=AssertionError),
        ):
            x = api.save(api.pool([b, a]), store=self.store)
            with self.assertRaises(ValueError):
                api.pool([x, a])
            pooled = api.save(api.pool([x, c]), store=self.store)
            result = self.predict(pooled)
            fresh = api.load(api.attach(pooled, result), store=self.store)
            self.assertEqual(result.membership, fresh.membership)
            for name in result.values:
                assert_array_equal(result.values[name], fresh.values[name])
        direct = api.save(api.pool([c, self.save()]), store=self.store)
        other = self.predict(direct)
        self.assertEqual(other.membership, result.membership)
        assert_array_equal(direct.energies, pooled.energies)
        for name, value in other.values.items():
            assert_array_equal(value, result.values[name])

    def test_one_row_masks_and_unavailable_frame(self):
        one = self.save(indices=(1,))
        values = self.predict(one).values
        assert_allclose(values["populations"], one.rows[0].populations)
        self.assertTrue(np.isnan(values["survival_se"]).all())
        self.assertTrue(np.isnan(values["survival_spread"]).all())
        for frame in ("BdGC", "BdGD"):
            run = self.save(state_plan("Poisson", frame=frame))
            observed = api.estimate(
                run, statistic={"kind": "populations"}, uncertainty="delete_draw"
            )
            self.assertEqual(observed.retained, 5)
            with self.assertRaises(ValueError):
                self.predict(run)
            with self.assertRaises(ValueError):
                self.predict(run, "analytical")

    def test_actual_poisson_frames_and_bulk_invalidity(self):
        for frame in ("GOE", "GUE", "GSE"):
            run = self.save(
                state_plan("Poisson", frame=frame, times=[0, 1e-9, 1, np.pi / 2])
            )
            result = self.predict(run, "analytical")
            m = 2 if frame == "GSE" else 4
            F = 1 / m + (1 - 1 / m) * np.sinc(2 * result.times / np.pi) ** 2
            assert_allclose(result.values["power"], F, atol=1e-15)
            assert_array_equal(result.values["prediction"][:, 0], [1, 0, 0, 0])
            if frame == "GSE":
                assert_array_equal(result.values["prediction"][2], 0)
        run = self.save(state_plan(times=[0.001, 4, 1]))
        result = self.predict(run, "analytical")
        self.assertEqual(result.details["invalid_prediction"], [0, 1])
        self.assertTrue(np.isnan(result.values["hs"][:2]).all())
        self.assertTrue(np.isfinite(result.values["hs_baseline"]).all())
