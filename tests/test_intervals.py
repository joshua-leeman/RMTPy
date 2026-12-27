import math
from unittest import TestCase

from rmtpy import api


def ref(value=0.0, radius=0.0, risk=0.0):
    return dict(source="exact control", units="1", value=value, radius=radius, risk=risk)


def intervals(n, hits):
    return [
        dict(attempt=i, lower=-1, upper=1)
        if i <= hits
        else dict(attempt=i, reason="missing")
        for i in range(1, n + 1)
    ]


def score(rows, *, count=None, target=None, **settings):
    return api.validate_intervals(
        rows,
        count=len(rows) if count is None else count,
        units="1",
        target=target or ref(),
        **settings,
    )


class Coverage(TestCase):
    def test_three_distinct_experiments(self):
        for n, k, exact, allowed in [
            (100, 98, 0.9383807996039593, False),
            (100, 99, 0.9534401885464611, True),
            (98, 98, 0.9698938013052269, True),
        ]:
            result = score(intervals(n, k))
            r = result["results"][0]
            self.assertEqual(
                result["criteria"],
                dict(
                    level=0.95,
                    shortfall=0.01,
                    scope="pointwise",
                    confidence=0.95,
                    conditional=None,
                ),
            )
            self.assertEqual(r["floor"], 0.94)
            self.assertAlmostEqual(r["lower"], exact, delta=1e-12)
            self.assertEqual(r["status"] == "supported", allowed)
            self.assertEqual(r["available"], k)
            self.assertEqual(r["observed"], k / n)
            self.assertEqual(r["denominator"], n)
            self.assertAlmostEqual(
                sum(
                    math.comb(n, j) * r["lower"] ** j * (1 - r["lower"]) ** (n - j)
                    for j in range(k, n + 1)
                ),
                0.05,
                delta=1e-12,
            )

    def test_independent_attempt_and_retry_accounting(self):
        a = intervals(100, 98)
        a[0]["retry"] = 1
        a.extend([dict(attempt=1, reason="failed write"), a[2]])
        result = score(a, count=100)
        self.assertEqual(result, score(list(reversed(a)), count=100))
        self.assertEqual(result["retries"], {"failed write": 1})
        self.assertEqual(
            result["results"][0]["counts"],
            dict(hit=98, miss=0, inconclusive=0, unavailable={"missing": 2}),
        )
        for wrong in [
            a[:-2],
            a[:1] + a[2:],
            a + [dict(attempt=1, lower=0, upper=1, retry=1)],
            a + [dict(attempt=3, reason="late", retry=1)],
        ]:
            with self.assertRaises(ValueError):
                score(wrong, count=100)

    def test_conditional_population_and_availability(self):
        cond = dict(population="complete prior selection", minimum_availability=0.99)
        result = score(intervals(100, 98), conditional=cond)["results"][0]
        self.assertEqual(result["status"], "insufficient_availability")
        self.assertEqual(
            (result["observed"], result["denominator"], result["availability"]),
            (1, 98, 0.98),
        )
        self.assertAlmostEqual(result["lower"], 0.025 ** (1 / 98))
        self.assertEqual(
            score(intervals(100, 98), conditional=cond | dict(minimum_availability=0.90))[
                "results"
            ][0]["status"],
            "supported",
        )
        empty = score(intervals(2, 0), conditional=cond)["results"][0]
        self.assertIsNone(empty["lower"])
        self.assertEqual(empty["availability_lower"], 0)
        self.assertEqual(score(intervals(2, 0))["results"][0]["lower"], 0)

    def test_uncertain_target_and_indeterminate_trials(self):
        rows = [
            dict(attempt=i, lower=lo, upper=hi)
            for i, (lo, hi) in enumerate([(-1, 1), (-1, 0.1), (1, 2), (0.2, 0.2)], 1)
        ]
        r = score(rows, target=ref(radius=0.2, risk=0.02))["results"][0]
        self.assertEqual(r["counts"], dict(hit=1, miss=1, inconclusive=2, unavailable={}))
        self.assertAlmostEqual(r["tail_probability"], 0.03)
        self.assertAlmostEqual(r["lower"], 1 - 0.97**0.25)
        spent = score(intervals(1000, 1000), target=ref(risk=0.05))["results"][0]
        self.assertEqual(spent["status"], "reference_risk")
        self.assertIsNone(spent["lower"])

    def test_pointwise_marginals_do_not_give_joint_success(self):
        rows = [dict(attempt=i, lower=[0, 0], upper=[1, 1]) for i in range(1, 101)]
        rows[0].update(lower=[None, 0], upper=[None, 1], reason=["gap", None])
        rows[1].update(lower=[0, 0.5])
        by_point = score(rows, target=ref([0, 0]))
        self.assertEqual([r["status"] for r in by_point["results"]], ["supported"] * 2)
        joint = score(rows, target=ref([0, 0]), scope="simultaneous")["results"][0]
        self.assertEqual(joint["counts"]["hit"], 98)
        self.assertEqual(joint["status"], "coverage_shortfall")
        self.assertEqual(joint["counts"]["unavailable"], {"gap": 1})

    def test_nondefault_level_and_confidence(self):
        r = score(intervals(100, 98), level=0.9, shortfall=0.0, confidence=0.90)[
            "results"
        ][0]
        self.assertEqual(r["status"], "supported")
        r = score(intervals(100, 1), confidence=1e-20)["results"][0]
        self.assertAlmostEqual(r["lower"], 1 - 1e-20**0.01, delta=1e-12)
        self.assertEqual(r["status"], "coverage_shortfall")

    def test_invalid_inputs(self):
        for bad in [
            dict(level=True),
            dict(scope="curve"),
            dict(shortfall=0.95),
            dict(confidence=0),
            dict(conditional={}),
            dict(target=ref(risk=-1)),
            dict(target=ref(radius=-0.1)),
            dict(target=ref() | dict(units="E")),
            dict(count=0),
        ]:
            with self.assertRaises(ValueError):
                score(intervals(1, 1), **bad)
        for bad in [
            dict(attempt=0),
            dict(retry=-1),
            dict(lower=2),
            dict(upper=math.inf),
            dict(lower=None),
            dict(reason="x"),
        ]:
            with self.assertRaises(ValueError):
                score([intervals(1, 1)[0] | bad])

    def test_separate_operating_characteristics(self):
        null = intervals(500, 498)
        null[0].update(lower=0.1)
        alt = intervals(500, 495)
        for row in alt[:489]:
            row.update(upper=-0.1)
        alt[490].update(lower=0.1)
        r = api.test_performance(
            null, alt, null_count=500, effect_count=500, units="1", null=0, effect=-0.2
        )
        self.assertEqual(
            r["alternative"]["counts"],
            dict(above=1, below=489, inconclusive=5, unavailable={"missing": 5}),
        )
        for k, t, count in (
            ("false_positive", 0.05, 1),
            ("power", 0.90, 489),
            ("wrong_sign", 0.01, 1),
        ):
            self.assertEqual(r[k]["target"], t)
            self.assertEqual(r[k]["observed"], count / 500)
            self.assertTrue(r[k]["meets_bound"])
        r = api.test_performance(
            null,
            alt,
            null_count=500,
            effect_count=500,
            units="1",
            null=0,
            effect=0.2,
            wrong_sign=0.2,
            false_positive=0.001,
            power=0.8,
        )
        self.assertEqual(r["wrong_sign"]["events"], 489)
        self.assertEqual(r["power"]["events"], 1)
        self.assertTrue(
            all(
                not r[k]["meets_bound"] for k in ("power", "false_positive", "wrong_sign")
            )
        )

    def test_no_hit_and_no_wrong_sign_have_nonzero_upper_bounds(self):
        a = intervals(100, 100)
        b = [dict(attempt=i, lower=0.2, upper=0.3) for i in range(1, 101)]
        r = api.test_performance(
            a, b, null_count=100, effect_count=100, null=0, effect=0.25, units="1"
        )
        self.assertAlmostEqual(r["wrong_sign"]["bound"], 1 - 0.05**0.01, delta=1e-12)
        self.assertFalse(r["wrong_sign"]["meets_bound"])
        self.assertTrue(r["power"]["meets_bound"])
        with self.assertRaises(ValueError):
            api.test_performance(
                a, b, null_count=100, effect_count=100, null=0, effect=0, units="1"
            )

    def test_integer_resolution(self):
        rows = [dict(attempt=i + 1, lower=2**53, upper=2**53) for i in range(100)]
        with self.assertRaises(ValueError):
            score(rows, target=ref(2**53 + 1))
        self.assertEqual(
            score(rows, target=ref(2**53 + 2))["results"][0]["counts"]["miss"], 100
        )
