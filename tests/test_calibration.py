from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble_store, intervals, sampling
from tests.test_indexed_spectrum import GUE_INPUT, indexed_plan


class Calibration(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work, self.store = root / "work", root / "results"
        self.work.mkdir()
        self.store.mkdir()
        self.plan = indexed_plan(GUE_INPUT)
        self.prototype = self.estimate(0)
        self.target = dict(source="identity at origin", value=1.0, radius=0.0, units="1")
        self.design = dict(
            seed=self.plan.sequence.master_seed,
            first_stream=501,
            count=1,
            source="local tests",
            assumptions="independent indexed draws",
            domain="ordinary power at zero",
            limitations="one coordinate",
        )
        self.request = dict(units="1", half_width=0.1)
        self.trial = dict(attempt=1, result=self.estimate(501))

    def estimate(self, stream, count=2, time=0.0, precision=None, statistic=None):
        p = replace(self.plan, sequence=replace(self.plan.sequence, stream=stream))
        opts = (
            dict(observable="ordinary", time=time)
            if statistic is None
            else dict(statistic=statistic)
        )
        return api.ensemble(
            p,
            count=count,
            store=self.store,
            scratch=self.work,
            precision=precision,
            **opts,
        )

    def study(self, **kwargs):
        settings = dict(
            precision=self.request,
            trials=[self.trial],
            target=self.target,
            design=self.design,
        )
        return api.calibrate(self.prototype, **(settings | kwargs))

    def test_matched_empirical_support_and_no_reuse(self):
        rows = [self.trial] + [
            dict(attempt=j, result=self.estimate(j + 500)) for j in range(2, 51)
        ]
        proof = self.study(design=self.design | dict(count=50), trials=rows)
        self.assertEqual(proof["results"][0]["counts"]["hit"], 50)
        request = self.request | dict(evidence=proof)
        for stream in (0, 1):
            candidate = self.estimate(stream, precision=request)
            point = candidate.metadata["precision"]["points"][0]
            self.assertEqual(point["precision"], "met")
            self.assertEqual((point["lower"], point["upper"]), (1.0, 1.0))
        again = api.assess(self.trial["result"], precision=request)
        self.assertEqual(again["points"][0]["reason"], "dependent_evidence")
        self.assertNotIn("ensemble-", ensemble_store.encode(proof).decode())

    def test_failed_evidence_and_no_procedure_transfer(self):
        proof = self.study()
        r = self.request | dict(evidence=proof)
        result = self.estimate(0, precision=r)
        self.assertEqual(result.values, self.prototype.values)
        self.assertEqual(
            result.metadata["precision"]["points"][0]["reason"], "coverage_shortfall"
        )
        for kw in (
            dict(level=0.90),
            dict(method="student"),
            dict(population="new population"),
            dict(scope="simultaneous"),
            dict(numerical_error=0.1),
        ):
            x = api.assess(self.prototype, precision=r | kw)
            self.assertEqual(x["points"][0]["reason"], "calibration_mismatch")
        for p in (self.estimate(0, count=3), self.estimate(0, time=0.125)):
            self.assertEqual(
                api.assess(p, precision=r)["points"][0]["reason"], "calibration_mismatch"
            )
        self.assertEqual(
            api.assess(self.prototype, precision=r | dict(stopping="sequential"))[
                "points"
            ][0]["reason"],
            "stopping_rule",
        )

    def test_disjoint_tuning_and_public_parent_identity(self):
        for first in [0, 501]:
            with self.assertRaises(ValueError):
                self.study(
                    design=self.design
                    | dict(
                        tuning=dict(first_stream=first, seed=self.design["seed"], count=1)
                    )
                )
        for p in (
            self.estimate(502),
            self.estimate(501, count=3),
            self.estimate(501, time=0.1),
            self.prototype,
        ):
            with self.assertRaises(ValueError):
                self.study(trials=[dict(attempt=1, result=p)])
        self.trial["result"].values["estimate"] = 0.9
        with self.assertRaises(ValueError):
            self.study()

    def test_retries_missing_and_duplicates(self):
        records = [
            dict(attempt=1, reason="interrupted"),
            self.trial | dict(retry=1),
            dict(attempt=2, reason="no interval"),
        ]
        design = self.design | dict(count=2)
        a = self.study(trials=records, design=design)
        b = self.study(trials=list(reversed(records)) + [records[1]], design=design)
        self.assertEqual(a, b)
        self.assertEqual(a["retries"], {"interrupted": 1})
        self.assertEqual(a["results"][0]["counts"]["unavailable"], {"no interval": 1})
        self.assertEqual(a["results"][0]["denominator"], 2)
        for rows in (
            records[:-1],
            records + [dict(attempt=1, reason="replace", retry=2)],
            records + [dict(attempt=1, reason="conflict")],
        ):
            with self.assertRaises(ValueError):
                self.study(trials=rows, design=design)

    def test_multivariate_requested_order_and_scope(self):
        stat = dict(kind="power", times=[0, 0.25, 0.5])
        self.prototype = self.estimate(0, statistic=stat)
        r = dict(units="1", quantity="ordinary", positions=[2, 0])
        rows = [dict(attempt=1, result=self.estimate(501, statistic=stat))]
        target = self.target | dict(
            value=[0.0, 1.0], source="negative control followed by origin"
        )
        for scope, n in (("pointwise", 2), ("simultaneous", 1)):
            request = r | dict(scope=scope)
            proof = self.study(precision=request, trials=rows, target=target)
            self.assertEqual(len(proof["results"]), n)
            self.assertEqual(proof["results"][-1]["counts"]["hit"], n - 1)
            x = api.assess(
                self.prototype, precision=request | dict(evidence=proof, positions=[0, 2])
            )
            self.assertEqual(x["points"][0]["reason"], "calibration_mismatch")

    def test_altered_policy_and_score_rejected_before_draw(self):
        proof = self.study()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for field in ("status", "shortfall", "units", "shape"):
                bad = self.study()
                if field == "status":
                    bad["results"][0]["status"] = "supported"
                elif field == "shortfall":
                    bad["criteria"]["shortfall"] = 0.94
                    bad["results"][0] = intervals.coverage(
                        bad["results"][0]["counts"], 1, bad["criteria"], 0
                    )
                elif field == "units":
                    bad["target"]["units"] = "1/E"
                else:
                    bad["target"]["value"] *= 2
                    bad["target"]["radius"] *= 2
                    bad["results"] *= 2
                bad.pop("digest")
                bad["digest"] = ensemble_store.identity(bad)
                with self.assertRaises(ValueError):
                    self.estimate(0, precision=self.request | dict(evidence=bad))
            proof["trial_digest"] = "0" * 64
            with self.assertRaises(ValueError):
                self.estimate(0, precision=self.request | dict(evidence=proof))

    def test_independent_trials_only(self):
        for opts in [
            dict(precision=self.request | dict(stopping="adaptive")),
            dict(design=self.design | dict(first_stream=0)),
            dict(design=self.design | dict(count=2**128)),
            dict(design=self.design | dict(first_stream=-1)),
            dict(target=self.target | dict(units="1/E")),
            dict(trials=[dict(attempt=1, result=object())]),
        ]:
            with self.assertRaises(ValueError):
                self.study(**opts)
