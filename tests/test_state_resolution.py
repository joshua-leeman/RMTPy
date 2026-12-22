import csv
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from rmtpy.families.state_statistics import joint_statistics, score
from rmtpy.theory.states import populations
from tests.cdo_support import SavedStates, state_plan


class StateResolution(SavedStates):
    def test_norm_error_larger_than_transfer_survives_as_diagnostic_only(self):
        plan = state_plan(
            "Poisson", frame="GUE", precision="float32", times=[0, 1e-4, 2e-4, 1]
        )
        raw = np.zeros((4, 4))
        raw[0] = [1, 1 + 2**-23, 1 - 2**-23, 0.4]
        raw[1] = [0, 1e-9, 1e-9, 0.6]
        with patch(
            "rmtpy.families.states.populations", side_effect=lambda *a, **kw: raw.copy()
        ):
            run = self.save(plan)
        for row in run.rows:
            assert_array_equal(row.populations, raw)
            assert_array_equal(row.norm_error, raw.sum(axis=0) - 1)
        for law in ("measured", "analytical", "fixed"):
            key = api.attach(run, self.predict(run, law))
            result = api.load(key, store=self.store)
            assert_array_equal(result.values["max_norm_error"], abs(raw.sum(axis=0) - 1))
            for name in ("power", "predicted_survival", "prediction"):
                self.assertTrue(np.isfinite(result.values[name]).all())
            for name in (
                "populations",
                "survival",
                "contrast",
                "purity",
                "entropy",
                "hs",
                "hs_baseline",
                "hs_excess",
                "kl",
                "kl_excess",
                "distance",
            ):
                for suffix in ("", "_se"):
                    values = result.values[name + suffix]
                    self.assertTrue(np.isfinite(values[..., [0, 3]]).all())
                    self.assertTrue(np.isnan(values[..., 1:3]).all())
                    assert_array_equal(
                        result.point_status(name + suffix)[..., 1:3], "trace_unresolved"
                    )
            path = self.store / (law + ".csv")
            api.export(result, selection="values_and_errors", destination=path)
            with path.open() as stream:
                rows = [
                    row
                    for row in csv.DictReader(stream)
                    if float(row["time"]) in (1e-4, 2e-4)
                ]
            for row in rows:
                if row["quantity"] in (
                    "hs",
                    "purity",
                    "kl_ratio",
                    "hs_scaled_excess",
                    "contrast",
                ):
                    self.assertEqual((row["value"], row["se"]), ("", ""))
                    self.assertEqual(
                        (row["status"], row["se_status"]), ("trace_unresolved",) * 2
                    )

    def test_native_single_precision_short_loss(self):
        times = [0, -1e-4, 1e-4, 1]
        plan = state_plan("Poisson", frame="GUE", times=times, precision="float32")
        run = self.save(plan, range(1, 9))
        values = self.predict(run).values
        for name in ("hs", "hs_baseline", "kl", "kl_baseline", "entropy", "purity"):
            self.assertTrue((values[name][1:3] > 0).all())
            self.assertTrue(np.isfinite(values[name + "_se"][1:3]).all())
        self.assertTrue((values["purity"] <= 1).all())
        for name in ("hs", "kl"):
            assert_allclose(
                values[name][1:3],
                (values[name + "_baseline"] + values[name + "_excess"])[1:3],
                rtol=5e-6,
                atol=0,
            )
            self.assertTrue(np.isnan(values[name + "_ratio"][0]))
        tails = []
        for row in run.rows:
            draw = api.draw(plan.sequence, index=row.index, frame=True)
            _, V = np.linalg.eigh(draw.matrix.astype(complex))
            amplitudes = V[1:] @ (
                np.expm1(-1j * np.outer(draw.levels.astype(float), times[1:3]))
                * V[0, :, None].conj()
            )
            tails.append(abs(amplitudes) ** 2)
        p = np.mean(tails, axis=0)
        mass = p.sum(axis=0)
        baseline = mass * (2 - mass) - (p**2).sum(axis=0)
        entropy = -(1 - mass) * np.log1p(-mass) - (p * np.log(p)).sum(axis=0)
        assert_allclose(values["hs_baseline"][1:3], baseline, rtol=5e-6, atol=0)
        assert_allclose(values["entropy"][1:3], entropy, rtol=5e-6, atol=0)

    def test_sub_ulp_survival_does_not_erase_an_excess(self):
        for seed in (0, 1):
            p = np.roll(np.array([[1.0], [2.0**-62]]), seed, axis=0)
            q = np.roll(np.array([[1.0], [2.0**-63]]), seed, axis=0)
            result = score(p[None], prediction=q)
            assert_allclose(result["hs_excess"], 2.0**-125, atol=0, rtol=1e-14)
            assert_allclose(
                result["kl_excess"], (2 * np.log(2) - 1) * 2.0**-63, atol=0, rtol=1e-14
            )
            assert_allclose(result["distance"], 2.0**-63, atol=0, rtol=1e-14)
            assert_allclose(
                result["kl"], (1 + 126 * np.log(2)) * 2.0**-63, atol=0, rtol=1e-14
            )

    def test_same_reference_has_one_identity_across_reopen(self):
        run = self.save(state_plan(precision="float32", times=[0.0, 1.0, 1e7]))
        reopened = api.load(run.id, store=self.store)
        for law in ("measured", "fixed"):
            paired = self.predict(run, law)
            explicit = self.predict(run, law, reopened)
            self.assertEqual(paired.calculation_digest, explicit.calculation_digest)
            self.assertEqual(paired.reference_ids, ())
            self.assertEqual(paired.point_status("contrast")[-1], "phase_unresolved")

    def test_nearly_destructive_interference_preserves_affine_errors(self):
        power = np.arange(1, 6) * 1e-19
        rows = np.zeros((5, 4, 1))
        rows[:, 1] = 1

        def frame(ordinary, deficit):
            return populations(
                ordinary,
                deficit=deficit,
                dimension=4,
                initial_index=0,
                frame="GSE",
                partner=2,
            )

        result = joint_statistics(
            rows,
            initial=0,
            partner=2,
            state_ids=range(5),
            powers=np.stack((power, 1 - power), axis=1)[:, :, None],
            reference_ids=range(5),
            predict=frame,
        )
        se = power.std(ddof=1) / np.sqrt(5)
        assert_array_equal(result["deficit"], 1)
        assert_allclose(result["power_se"], se, atol=0, rtol=1e-14)
        assert_allclose(result["deficit_se"], se, atol=0, rtol=1e-14)
        assert_allclose(
            result["prediction_se"][:, 0],
            se * np.array([0.8, 0.4, 0, 0.4]),
            atol=0,
            rtol=1e-14,
        )
        assert_allclose(result["contrast_se"], 0.8 * se, atol=0, rtol=1e-14)
