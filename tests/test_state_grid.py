import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from rmtpy import api, sampling, solves, state_grid
from rmtpy.families import state_statistics, states
from tests.cdo_support import state_plan
from tests.test_ensemble_power import doublets
from tests.test_state_worker_science import deletion_control


class StateGrid(TestCase):
    def setUp(self):
        t = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = t / "store", t / "scratch"
        self.work.mkdir()
        self.store.mkdir()
        self.plan = state_plan("GUE", times=[0.25, 0.7, -1.2, 0.25], initial=1)

    def measure(self, plan=None, count=6, **selection):
        result = api.ensemble(
            plan or self.plan,
            statistic=dict(kind="populations", **selection),
            count=count,
            store=self.store,
            scratch=self.work,
        )
        self.assertEqual(result, api.load(result.id, store=self.store))
        return result

    def rows(self, plan, indices):
        return api.save(api.sample(plan, indices=indices, workers=1), store=self.store)

    def test_rescaled_strata_and_fixed_prediction(self):
        for a, b in (
            ([1, 2, 3, 4], [3, 4, 5, 6]),
            ([1, 2, 3], [4, 5, 6]),
            ([1, 2, 3, 4, 5, 6],) * 2,
        ):
            first = self.rows(self.plan, a)
            second = self.rows(self.plan, b)
            errors = []
            for law in ("measured", "fixed"):
                actual = self.measure(states=a, reference=b, law=law)
                expected = deletion_control(first, second, fixed=law == "fixed")
                for name, values in expected.items():
                    field = "se" if name.endswith("_se") else "estimate"
                    assert_allclose(
                        actual.values[name.removesuffix("_se")][field],
                        values,
                        atol=2e-12,
                        rtol=2e-10,
                        err_msg=name,
                    )
                errors.append(actual.values["contrast"]["se"])
            self.assertGreater(max(abs(np.subtract(*errors))), 1e-4)

    def test_distinct_cross_products_and_nonlinear_order(self):
        rows = (
            np.array([[6, 2, 0, 0], [4, 0, 4, 0], [5, 2, 1, 0], [1, 1, 5, 1]])[:, :, None]
            / 8
        )
        ref = np.array([1 / 2, 1 / 4, 1 / 8, 1 / 8])[:, None]
        joint = state_statistics.joint_statistics(
            rows,
            initial=0,
            partner=None,
            state_ids=range(4),
            predict=lambda *args: ref,
            fixed=(np.ones(1), np.zeros(1)),
        )
        for key, expected in (
            ("purity", 191 / 512),
            ("distance", 3 / 16),
            ("hs_excess", 27 / 512),
        ):
            self.assertEqual(joint[key][0], expected)

        def distinct(x):
            return np.mean(
                [
                    np.sum(a * b)
                    for i, a in enumerate(x)
                    for j, b in enumerate(x)
                    if i != j
                ]
            )

        for key, point, se in state_grid._row_statistics(rows):
            if key == "mean_row_purity":
                self.assertEqual(point[0], 65 / 128)
            elif key == "distinct_purity":
                self.assertEqual(point[0], 21 / 64)
                self.assertAlmostEqual(
                    se[0],
                    math.sqrt(3)
                    * np.std([distinct(np.delete(rows, i, axis=0)) for i in range(4)]),
                    14,
                )

    def test_same_levels_different_projectors_and_tiny_contrast(self):
        t = 2.0**-300
        plan = state_plan("GSE", times=[0.5, 0, -0.5, t, 2.0**-30])
        for axis, factor in ((np.array([[0, 1], [1, 0]]), -0.2), (np.diag([1, -1]), 0.8)):
            with (
                patch.object(sampling, "draw", doublets(axis)),
                patch.object(states, "eigensystem", wraps=states.eigensystem) as solve,
            ):
                r = self.measure(
                    plan,
                    count=4,
                    law="measured",
                    contrasts=[[0, 1], [1, 0], [3, 1], [4, 3]],
                )
                self.assertEqual(solve.call_count, 4)
            d = np.sin(np.arange(1, 5)[:, None] * plan.times) ** 2
            expectation = d.mean(axis=0)
            error = np.hypot.reduce(d - expectation, axis=0) / math.sqrt(12)
            assert_allclose(
                r.values["contrast"]["estimate"], factor * expectation, rtol=2e-12, atol=0
            )
            assert_allclose(
                r.values["contrast"]["se"], abs(factor) * error, rtol=2e-12, atol=0
            )
            self.assertEqual(r.values["hs_excess"]["status"][3], "range")
            self.assertEqual(r.values["survival"]["estimate"][3:], [1.0, 1.0])
            if factor < 0:
                self.assertEqual(r.values["survival"]["estimate"][0], 0.3100649189821175)
                assert_allclose(
                    r.values["mean_row_purity"]["se"][3], 2 * error[3], rtol=2e-12, atol=0
                )
                assert_allclose(
                    r.values["distance"]["estimate"],
                    0.6 * expectation,
                    rtol=2e-12,
                    atol=0,
                )
                assert_allclose(
                    r.values["hs_excess"]["estimate"][0],
                    14 * expectation[0] ** 2 / 25,
                    rtol=2e-12,
                    atol=0,
                )
                self.assertLess(r.values["delta_survival"]["estimate"][2], 0)
            else:
                self.assertEqual(r.values["hs_ratio"]["estimate"], [None] * 5)
                self.assertEqual(r.values["delta_survival"]["estimate"], [0.0] * 4)
            self.assertEqual(
                r.values["power"]["estimate"][0], r.values["power"]["estimate"][2]
            )

    def test_grid_and_scalar_changes_agree_without_extra_solves(self):
        for plan in (
            self.plan,
            state_plan(
                "Poisson",
                frame="GSE",
                times=[-0.85, 0.85],
                initial=1,
                evolution="mixed",
                seed=231,
            ),
        ):
            for tile in (1, 2):
                pair = replace(plan, times=plan.times[:2], tile=tile)
                with (
                    patch.object(
                        states, "eigensystem", wraps=states.eigensystem
                    ) as solve,
                    patch.object(states, "amplitudes", wraps=states.amplitudes) as evolve,
                ):
                    grid = self.measure(
                        pair, count=9, contrasts=[[1, 0], [0, 1]], law="measured"
                    )
                    self.assertEqual(solve.call_count, 9)
                    self.assertEqual(evolve.call_count, 9)
                curve = grid.values["delta_survival"]
                for j, contrast in enumerate(([1, 0], [0, 1])):
                    scalar = api.ensemble(
                        pair,
                        count=9,
                        store=self.store,
                        observable="delta_survival",
                        contrast=contrast,
                    )
                    for field in ("estimate", "se"):
                        self.assertEqual(curve[field][j], scalar.values[field])
                    self.assertEqual(
                        grid.metadata["diagnostics"]["coordinates"],
                        scalar.metadata["coordinates"],
                    )
                self.assertEqual(curve["estimate"][0], -curve["estimate"][1])
                self.assertEqual(curve["se"][0], curve["se"][1])

    def test_qualifications_and_partner(self):
        r = self.measure(state_plan("GSE", times=[0, 0.5, 1e9]), law="measured")
        self.assertEqual(r.values["survival"]["status"], ["ok", "ok", "phase_unresolved"])
        self.assertEqual(r.values["survival"]["estimate"][0], 1)
        self.assertEqual(r.values["predicted_survival"]["estimate"][0], 1)
        self.assertEqual(r.values["prediction_2"]["estimate"][1], 0)
        self.assertGreater(r.values["leakage"]["estimate"][1], 0)
        self.assertEqual(r.values["raw_kl"]["status"][1], "divergent")
        self.assertEqual(r.values["kl"]["status"][1], "unresolved_leakage")
        self.assertIsNone(r.values["kl_ratio"]["estimate"][0])
        self.assertIsNone(r.values["purity"]["estimate"][-1])
        self.assertIsNone(r.values["distinct_purity"]["estimate"][-1])
        self.assertIn("allowed_redistribution_3", r.values)
        self.assertEqual(r.values["redistribution_0"]["estimate"][0], 0)

    def test_sparse_state_or_reference(self):
        actual = states.eigensystem
        for keep in (set(), {1}, {1, 2, 3}, {4, 5, 6}, {1, 4}):
            counter = iter(range(1, 7))

            def solve(h, *, vectors, kept=keep, indices=counter):
                if next(indices) in kept:
                    return actual(h, vectors=vectors)
                return solves.Eigensystem(
                    np.full(len(h), np.nan), None, 1, "solver_status"
                )

            with patch.object(states, "eigensystem", solve):
                r = self.measure(
                    states=[1, 2, 3],
                    reference=[4, 5, 6],
                    law="measured",
                    contrasts=[[1, 0]],
                )
            a, b = len(keep & {1, 2, 3}), len(keep & {4, 5, 6})
            self.assertEqual(r.values["survival"]["retained"], [a] * 4)
            self.assertEqual(r.values["power"]["retained"], [b] * 4)
            self.assertEqual(r.values["survival"]["estimate"][0] is None, not a)
            self.assertEqual(r.values["power"]["estimate"][0] is None, not b)
            self.assertEqual(r.values["contrast"]["estimate"][0] is None, not (a and b))
            self.assertIsNone(r.values["contrast"]["se"][0])
            self.assertEqual(
                r.metadata["failures"],
                [[i, ["solver_status"]] for i in range(1, 7) if i not in keep],
            )

    def test_singleton_stratum(self):
        result = self.measure(
            states=[1, 2, 3, 4, 5], reference=[2, 3, 4, 5, 6], law="measured"
        )
        self.assertIsNotNone(result.values["contrast"]["estimate"][0])
        self.assertIsNone(result.values["contrast"]["se"][0])
        one = self.measure(count=1)
        self.assertIsNone(one.values["distinct_purity"]["estimate"][0])
        self.assertIsNone(one.values["purity"]["se"][0])
        self.assertIsNotNone(one.values["purity"]["estimate"][0])

    def test_reject_malformed_design_before_measurement(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for options in (
                dict(states=[1, 2, 3, 4, 5, 6]),
                dict(law="analytical", reference=[1, 2, 3, 4, 5, 6]),
                dict(law="measured", states=[1, 1]),
                dict(law="measured", states=[True]),
                dict(law="fixed", states=[1], reference=[2]),
                dict(law="analytical", compare="analytical"),
                dict(law="measured", benchmark="partner"),
                dict(law="measured", reference_id="guess"),
                dict(contrasts=[[0, 0]]),
                dict(contrasts=[[1, False]]),
                dict(contrasts=[[1, 4]]),
                dict(coordinate="fit"),
                dict(time=0),
            ):
                with self.assertRaises(ValueError):
                    self.measure(**options)

    def test_extreme_squared_distance_and_error(self):
        plan = state_plan("GSE", times=[2.0**-300])
        for axis in (np.array([[0, 1], [1, 0]]), np.diag([1, -1])):
            with patch.object(sampling, "draw", doublets(axis)):
                result = self.measure(plan, count=4, law="measured")
            if axis[0, 1]:
                assert_allclose(
                    result.values["hs_ratio"]["se"],
                    [0.28 * 7.901450681953166e-181],
                    atol=0,
                    rtol=2e-12,
                )
            else:
                for key in ("hs", "hs_normalized", "hs_excess"):
                    self.assertEqual(result.values[key]["status"], ["range"])
                    self.assertEqual(result.values[key]["estimate"], [None])
        identical = np.array([[[0.06], [0.94]]] * 3)
        for _, _, error in state_grid._row_statistics(identical):
            self.assertEqual(error[0], 0)

    def test_extreme_change_support(self):
        from types import SimpleNamespace

        from rmtpy.survival_moments import SurvivalMoments

        u = math.ulp(0.0)
        for pairs, point, error in (
            ([((u, 1), (0, 1)), ((0, 1), (2 * u, 1))], None, 2 * u),
            ([((0, 1), (0.25, 0.75)), ((u, 1), (0.25, 0.75))], 0.25, None),
        ):
            rows = [SimpleNamespace(populations=np.array(pair).T) for pair in pairs]
            sums = [
                SurvivalMoments.observation(rows[0].populations[:, i], 0).merge(
                    SurvivalMoments.observation(rows[1].populations[:, i], 0)
                )
                for i in range(2)
            ]
            curve, _ = state_grid._changes(
                state_plan("GUE", times=[0.5, 1]), [[1, 0]], [{}, {}], sums, rows
            )
            self.assertEqual(curve["estimate"], [point])
            self.assertEqual(curve["se"], [error])
            self.assertEqual(curve["se_status" if error is None else "status"], ["range"])
