import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, sampling
from tests.cdo_support import state_plan
from tests.test_ensemble_level import experiment
from tests.test_ensemble_results import specification
from tests.test_indexed_spectrum import GUE_INPUT, indexed_plan
from tests.test_transmission_grid import channel_plan


class EnsemblePlanning(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "results", root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.p = state_plan("GUE", times=(0.25, 0.75), initial=1)
        self.grid = dict(kind="populations", contrasts=[[1, 0], [0, 1]])
        self.req = dict(
            units="1",
            quantity="delta_survival",
            method="hoeffding",
            scope="simultaneous",
            assume_complete=True,
            numerical_error=1e-10,
            difference=0.2,
        )

    def schedule(self, plan=None, **kwargs):
        return api.plan_ensemble(
            plan or self.p, store=self.store, scratch=self.work, **kwargs
        )

    def test_absolute_relative_and_effect_size(self):
        for policy in (
            dict(difference=0.2),
            dict(half_width=0.05),
            dict(relative=0.1, scale=[0, 0.1], near_zero=0.5),
        ):
            request = {k: v for k, v in self.req.items() if k != "difference"} | policy
            with patch.object(sampling, "draw", side_effect=AssertionError):
                schedule = self.schedule(precision=request, statistic=self.grid)
            self.assertEqual(
                schedule.count, math.ceil(2 * math.log(80) / (0.05 - 1e-10) ** 2)
            )
            self.assertEqual(schedule.count, 3506)
            self.assertEqual(schedule.shortfall, 0)
            self.assertLessEqual(schedule.forecast["half_width"], 0.05)
        self.assertFalse(list(self.work.iterdir()))
        self.assertFalse(list(self.store.iterdir()))

    def test_cap_and_fixed_count_shortfalls_are_distinct(self):
        schedule = self.schedule(
            precision=self.req,
            count=100,
            statistic=self.grid,
            budget={"max_attempts": 31},
        )
        self.assertEqual(schedule.count, 31)
        self.assertEqual(schedule.shortfall, 69)
        self.assertEqual(schedule.precision_shortfall, 3475)
        self.assertAlmostEqual(
            schedule.forecast["half_width"], math.sqrt(2 * math.log(80) / 31) + 1e-10
        )
        exact = self.schedule(precision=self.req, count=31, statistic=self.grid)
        self.assertEqual(exact.shortfall, 0)
        self.assertEqual(exact.precision_shortfall, 3475)

    def test_no_empirical_or_sequential_width_inversion(self):
        for req in [
            dict(units="1", half_width=0.1),
            self.req | dict(stopping="look twice"),
            self.req | dict(numerical_error=0.1),
            self.req | dict(assume_complete=False),
        ]:
            opts = (
                dict(observable="delta_survival")
                if "quantity" not in req
                else dict(statistic=self.grid)
            )
            s = self.schedule(precision=req, **opts)
            self.assertIsNone(s.selected)
            self.assertIsNone(s.forecast["required_count"])
            self.assertTrue(s.forecast["reason"])
            capped = self.schedule(precision=req, budget=dict(max_attempts=7), **opts)
            self.assertEqual(capped.count, 7)
            self.assertIsNone(capped.precision_shortfall)

    def test_nonrepresentable_count_and_invalid_inputs(self):
        settings = dict(statistic=self.grid)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            s = self.schedule(
                precision=self.req | dict(numerical_error=1e-15, difference=1e-12),
                **settings,
            )
            self.assertGreater(s.forecast["required_count"], 2**64)
            self.assertEqual(s.count, 0)
            for kw in (
                dict(count=0),
                dict(count=True),
                dict(count=1 << 64),
                dict(workers=False, count=2),
                dict(threads=0, count=3),
                dict(budget={"max_attempts": False}),
                dict(budget={"seconds": math.inf}),
                dict(precision=self.req | dict(units="E")),
                dict(budget={"cost": 1}),
                dict(reserve=True, count=2),
                dict(adaptive=True, count=2, checkpoint_seconds=1),
                dict(count=2, efficiency=0),
                dict(count=2, objective="precision"),
            ):
                with self.assertRaises((TypeError, ValueError)):
                    self.schedule(**kw, **settings)

    def test_whole_cohorts_cannot_be_shortened(self):
        for indices in ([1, 2, 3], [1, 4, 7]):
            remaining = sorted(set(range(1, 10)) - set(indices))
            stat = dict(
                kind="enhancement",
                groups=3,
                indices=indices,
                reference=remaining,
                contrast=[1, 0],
            )
            for n in (8, 9, 10):
                s = self.schedule(
                    specification("enhancement"),
                    statistic=stat,
                    budget=dict(max_attempts=n),
                )
                self.assertEqual(s.count, 9 if indices[1] == 2 and n >= 9 else 0)
        s = self.schedule(
            specification("enhancement"), groups=100, budget=dict(max_attempts=3)
        )
        self.assertEqual(s.count, 3)
        self.assertIsNone(
            self.schedule(
                specification("enhancement"), budget=dict(max_attempts=2)
            ).selected
        )

    def test_strata_and_spacing_remain_indexed(self):
        spectra = indexed_plan(GUE_INPUT)
        stat = dict(kind="power", times=[0.5], strata=[[1], [2, 4]])
        for j, expected in enumerate((0, 4)):
            r = dict(units="1", quantity=f"stratum{j}_ordinary", half_width=0.2)
            schedule = self.schedule(
                spectra, precision=r, statistic=stat, budget=dict(max_attempts=20)
            )
            self.assertEqual(schedule.count, expected)
        stat = dict(kind="delays", edges=[0.125, 1.0], spacing=[[1.0], [2.0], [3.0]])
        for n, expected in ((2, 0), (7, 3)):
            s = self.schedule(
                specification("delays"), statistic=stat, budget=dict(max_attempts=n)
            )
            self.assertEqual(s.count, expected)
            self.assertEqual(
                s.request["selection"]["statistic"]["spacing"], stat["spacing"]
            )

    def test_distinct_and_plugin_selection(self):
        plan = experiment()
        for key, lower in (("plugin", 2), ("estimate", 3)):
            req = dict(units="1", quantity=key, half_width=0.1)
            for n in (1, 2, 3):
                s = self.schedule(
                    plan, observable="sum_T", budget=dict(max_attempts=n), precision=req
                )
                self.assertEqual(s.count, n if n >= lower else 0)
        self.assertEqual(self.schedule(plan, observable="sum_T", count=2).count, 2)
        self.assertEqual(
            self.schedule(
                plan,
                statistic=dict(kind="transmission"),
                budget=dict(max_attempts=2),
                precision=dict(units="1", quantity="m0_T_plugin_0", half_width=0.1),
            ).count,
            2,
        )

    def test_large_precision_request_uses_the_affordable_prefix(self):
        s = self.schedule(
            count=10**9,
            budget=dict(max_attempts=10),
            statistic=self.grid,
            precision=self.req,
        )
        self.assertEqual(s.count, 10)
        self.assertEqual(s.shortfall, 10**9 - 10)
        self.assertEqual(s.precision_shortfall, 3496)

    def test_independent_reference_cannot_substitute_for_a_primary_level(self):
        for n in (1, 2, 3):
            stat = dict(
                kind="transmission",
                contrast=[0, 1],
                indices=list(range(1, n + 1)),
                reference=[n + 1, n + 2],
            )
            s = self.schedule(
                channel_plan(),
                statistic=stat,
                count=n + 2,
                precision=dict(units="1", quantity="m0_T_0", half_width=0.1),
            )
            self.assertEqual(s.count, n + 2 if n >= 3 else 0)

    def test_deletions_need_three_distinct_observations(self):
        for plan, stat, key in (
            (self.p, self.grid, "distinct_purity"),
            (indexed_plan(GUE_INPUT), dict(kind="power", times=[0.25]), "connected"),
            (
                indexed_plan(GUE_INPUT),
                dict(kind="power", times=[0.25], strata=[[1, 2], [3, 4, 5]]),
                "stratum0_connected",
            ),
        ):
            for n in (5,) if "strata" in stat else (2, 3):
                s = self.schedule(
                    plan,
                    statistic=stat,
                    count=n,
                    precision=dict(units="1", quantity=key, half_width=0.1),
                )
                self.assertEqual(s.count, 3 if n == 3 else 0)

    def test_no_applicable_computation_requires_no_draws(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            zero = self.schedule(observable="delta_survival", budget=dict(max_attempts=0))
            with self.assertRaisesRegex(ValueError, "No feasible"):
                api.execute_ensemble(zero)
            one = self.schedule(observable="delta_survival", budget=dict(max_attempts=1))
            self.assertEqual(one.count, 1)
            self.assertEqual(one.selected["workers"], 1)
            one.request["selection"]["contrast"] = [0, 1]
            with self.assertRaisesRegex(ValueError, "Modified"):
                api.execute_ensemble(one)
