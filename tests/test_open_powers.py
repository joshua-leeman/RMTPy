import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rmtpy import api
from rmtpy.ensembles import GUE, Poisson
from rmtpy.families import open_powers, resonances
from rmtpy.plans import generation_for
from rmtpy.power import paired_power, trace_pair

X = np.array(
    [
        [-1.8, -1.2, 2.4, 3.0],
        [-1.1, -0.3, 1.2, 2.3],
        [-2.1, -1.1, 0.6, 1.9],
        [-2.2, -0.7, 0.2, 2.1],
    ]
)
GAMMA = np.array([0.04, 0.1, 0.14, 0.21])
TIMES = np.array([0.0, 0.25, 1.0, 0.25, 1.5])
FLAT = dict(kind="hard", left=-16, right=16, closed=True)
GAUSS = dict(kind="gaussian", center=0.0, width=1.0)


def diagonal_run(centers=X, widths=GAMMA, scales=(0.0, 1.0, 5.0)):
    preset = GUE(num_majoranas=6, seed=171, dtype="complex128")
    rows = []
    for x in centers:
        solutions = [
            resonances.solve(np.diag(x), np.diag(np.sqrt(widths * scale)))
            for scale in scales
        ]
        rows.append(
            SimpleNamespace(
                poles=np.stack([s.poles for s in solutions]),
                evidence=np.stack([s.evidence for s in solutions]),
            )
        )
    return SimpleNamespace(
        plan=SimpleNamespace(
            generation=generation_for(preset),
            dimension=4,
            multipliers=tuple(float(np.sqrt(s)) for s in scales),
        ),
        rows=rows,
        id="a" * 64,
        valid=np.ones(len(rows), bool),
        membership=tuple((171, 0, i + 1) for i in range(len(rows))),
    )


def estimate(run, times=TIMES, window=None, **options):
    return open_powers.estimate(
        run,
        statistic=dict(kind="open_powers", times=times, window=window, **options),
        uncertainty="delete_draw",
    )


def literal(rows, times, weights, g):
    z = np.stack([row.poles for row in rows])
    d = z.shape[-1]
    u = times if weights is None else times / g
    norm = d**2 if weights is None else d * g * (weights**2).sum(axis=1).mean()
    weight = np.ones(z.shape) if weights is None else weights[:, None, :]
    frequencies = np.stack((z.real, z), axis=2)
    amplitude = (
        weight[:, :, None, :, None] * np.exp(-1j * frequencies[..., None] * u)
    ).sum(axis=3)
    ordinary = (abs(amplitude) ** 2).mean(axis=0) / norm
    connected = np.var(amplitude, axis=0, ddof=1) / norm
    return dict(
        ordinary=ordinary,
        connected=connected,
        ordinary_difference=ordinary - ordinary[0],
        connected_difference=connected - connected[0],
        contrast=ordinary[:, 1] - ordinary[:, 0],
    )


class OpenPowers(unittest.TestCase):
    def test_sc30_width_change_and_conjugate_difference(self):
        run = diagonal_run()
        result = estimate(run, window=GAUSS, single=0)
        values = result.values
        np.testing.assert_allclose(
            estimate(diagonal_run(X[:1]), window=GAUSS).values["ordinary"][1, :, 2],
            [0.33521000748746016, 0.3099410114424033],
            rtol=1e-13,
        )
        for name in (
            "ordinary",
            "ordinary_se",
            "connected",
            "connected_se",
            "plugin",
            "single",
        ):
            np.testing.assert_array_equal(values[name][0, 0], values[name][0, 1])
            np.testing.assert_array_equal(values[name][1, 0], values[name][2, 0])
            np.testing.assert_array_equal(values[name][..., 1], values[name][..., 3])
        self.assertNotEqual(values["ordinary"][1, 1, 2], values["ordinary"][2, 1, 2])
        w = np.exp(-0.5 * X**2)
        norm = 4 * np.mean(np.sum(w**2, axis=1))
        for s in range(3):
            sums = []
            for r, row in enumerate(run.rows):
                z = row.poles[s]
                sums.append(
                    sum(
                        w[r, j]
                        * w[r, k]
                        * np.exp(-1j * (z[j] - z[k].conjugate()) * TIMES)
                        for j in range(4)
                        for k in range(4)
                    )
                )
            np.testing.assert_allclose(
                sums[0] / norm, values["single"][s, 1], rtol=1e-13, atol=2e-15
            )
            np.testing.assert_allclose(
                np.mean(sums, axis=0) / norm,
                values["ordinary"][s, 1],
                rtol=1e-13,
                atol=2e-15,
            )

    def test_explicit_whole_draw_deletions_both_openings_and_modes(self):
        for x, widths, g in (
            (X, GAMMA, 1),
            (np.repeat(X[:, [0, 2]], 2, axis=1), np.repeat(GAMMA[::2], 2), 2),
        ):
            run = diagonal_run(x, widths)
            for window, weights in (
                (None, None),
                (FLAT, np.ones_like(x)),
                (
                    dict(kind="hard", left=-1.2, right=0.6, closed=True),
                    ((x >= -1.2) & (x <= 0.6)).astype(float),
                ),
                (GAUSS, np.exp(-0.5 * x**2)),
            ):
                with self.subTest(window=window, g=g):
                    values = estimate(run, window=window).values
                    full = literal(run.rows, TIMES, weights, g)
                    deleted = [
                        literal(
                            run.rows[:i] + run.rows[i + 1 :],
                            TIMES,
                            None if weights is None else np.delete(weights, i, axis=0),
                            g,
                        )
                        for i in range(len(x))
                    ]
                    for name, point in full.items():
                        np.testing.assert_allclose(
                            values[name], point, atol=3e-15, rtol=1e-13
                        )
                        error = np.sqrt(len(x) - 1) * np.std(
                            [r[name] for r in deleted], axis=0
                        )
                        np.testing.assert_allclose(
                            values[name + "_se"], error, atol=3e-15, rtol=1e-13
                        )
                    np.testing.assert_allclose(
                        values["plugin"], full["connected"] * 0.75, atol=3e-15
                    )

    def test_flat_window_clock_and_decay(self):
        run = diagonal_run(np.repeat(X[:, [0, 2]], 2, axis=1), np.repeat(GAMMA[::2], 2))
        complete = estimate(run, times=TIMES / 2)
        flat = estimate(run, window=FLAT)
        np.testing.assert_array_equal(complete.values["ordinary"][..., 0], 1.0)
        np.testing.assert_array_equal(complete.values["connected"][..., 0], 0.0)
        np.testing.assert_array_equal(flat.values["ordinary"][..., 0], 0.5)
        for k, v in flat.values.items():
            np.testing.assert_allclose(v, complete.values[k] / 2, atol=1e-15)
        late = estimate(run, times=[1e4])
        self.assertLess(late.values["ordinary"][1, 1, 0], 1e-100)

    def test_mixed_and_uncertain_rows_keep_complete_curves(self):
        for centers in ([-1.8, -1.2, 2.4, 2.4], [-1.8, -1.8, 2.4, 2.4]):
            x = X.copy()
            x[0] = centers
            run = diagonal_run(x, np.array([0.1, 0.1, 0.2, 0.2]))
            self.assertTrue(np.isfinite(estimate(run).values["connected"]).all())
            result = estimate(run, window=GAUSS)
            np.testing.assert_array_equal(
                result.point_status("ordinary"), "mixed_or_unresolved_multiplicity"
            )
            np.testing.assert_array_equal(
                result.point_status("contrast_se"), "mixed_or_unresolved_multiplicity"
            )

    def test_zero_weight_empty_individual_and_unsupported_deletion(self):
        run = diagonal_run()
        result = estimate(run, window=dict(FLAT, left=-15, right=-14))
        np.testing.assert_array_equal(
            result.point_status("ordinary"), "zero_pooled_weight"
        )
        one = estimate(run, window=dict(FLAT, left=2.9, right=3.0))
        np.testing.assert_array_equal(
            one.point_status("ordinary_se"), "zero_deletion_weight"
        )
        np.testing.assert_allclose(one.values["ordinary"][:, 0], 0.25)
        self.assertEqual(one.details["openings"][0]["retained"], 4)
        self.assertEqual(one.details["openings"][0]["nonempty"], 1)

    def test_narrow_gaussian_recenters_after_dominant_deletion(self):
        run = diagonal_run(
            np.array(
                [[-1.0, 0.0, 2.0, 3.0], [-1.0, 1.0, 2.0, 3.0], [-3.0, -2.0, 1.0, 2.0]]
            )
        )
        for b in (0.01, 1e-10):
            result = estimate(run, window=dict(GAUSS, width=b))
            self.assertEqual(result.details["openings"][0]["nonempty"], 3)
            np.testing.assert_allclose(result.values["ordinary"][:, 0], 0.25, atol=1e-15)
            deleted = (4 * np.cos(TIMES) ** 2 + 1) / 12
            expected = np.std(
                np.stack((deleted, 0.25 + TIMES * 0, 0.25 + TIMES * 0)), axis=0
            ) * np.sqrt(2)
            np.testing.assert_allclose(
                result.values["ordinary_se"][0, 0], expected, atol=1e-15
            )

    def test_affine_covariance_and_phase(self):
        run = diagonal_run()
        a, b = 3.5, -0.625
        raw = estimate(run)
        transformed = estimate(run, times=TIMES / a, coordinate="affine", affine=[a, b])
        self.assertEqual(transformed.time_unit, "1/x")
        for name, value in raw.values.items():
            np.testing.assert_allclose(transformed.values[name], value, atol=2e-15)
        left = trace_pair(X[0], widths=GAMMA, arguments=TIMES, window=None)
        right = trace_pair(
            X[0] * a + b, widths=GAMMA * a, arguments=TIMES / a, window=None
        )
        np.testing.assert_allclose(
            right.amplitude, left.amplitude * np.exp(-1j * b * TIMES / a), atol=3e-15
        )

    def test_uniform_density_has_a_known_affine_width_scale(self):
        run = diagonal_run()
        run.plan.generation = generation_for(
            Poisson(num_majoranas=6, seed=171, eigvec_ensemble_flag="GUE")
        )
        uniform = estimate(run, coordinate="ensemble")
        scale = 4 / (2 * run.plan.generation.radius)
        self.assertEqual(uniform.details["openings"][1]["width_scale"], scale)
        raw = estimate(run, times=TIMES * scale)
        for k, v in raw.values.items():
            np.testing.assert_allclose(uniform.values[k], v, atol=1e-15)

    def test_nonlinear_count_centers_and_undefined_damping(self):
        run = diagonal_run()
        for coordinate, degree in (("ensemble", None), ("fit", 1)):
            for window in (None, FLAT, GAUSS):
                result = estimate(
                    run, window=window, coordinate=coordinate, degree=degree
                )
                self.assertEqual(result.time_unit, "1/state")
                maps = result.details["openings"][1]["maps"]
                self.assertEqual(len(maps[0]["coefficients"]), (degree or 0) + 1)
                self.assertEqual(len(maps[0]["coordinates"]), 4)
                self.assertTrue(np.isfinite(result.values["ordinary"][:, 0]).all())
                np.testing.assert_array_equal(
                    result.point_status("ordinary")[1, 1],
                    "nonlinear_width_map_unavailable",
                )
                np.testing.assert_array_equal(
                    result.values["ordinary"][0, 0], result.values["ordinary"][0, 1]
                )

    def test_small_deficits_and_tiny_paired_decay(self):
        x = np.stack([np.array([-a, -a / 2, a / 2, a]) for a in [0.5, 1.0, 2.0, 3.0]])
        t = 1e-10
        run = diagonal_run(x, scales=(0.0,))
        values = estimate(run, times=[t]).values
        loss = t**2 * (x**2).mean(axis=1)
        np.testing.assert_allclose(values["deficit"], loss.mean(), rtol=4e-15, atol=0)
        np.testing.assert_allclose(
            values["ordinary_spread"], loss.std(ddof=1), rtol=5e-15, atol=0
        )
        np.testing.assert_allclose(
            values["ordinary_se"], loss.std(ddof=1) / 2, rtol=5e-15, atol=0
        )
        np.testing.assert_allclose(
            values["connected"], loss.var(ddof=1) / 4, rtol=1e-10, atol=0
        )
        gamma = 2.0**-520
        rows = [
            trace_pair(
                y, widths=np.full(4, gamma), arguments=np.array([1.0]), window=None
            )
            for y in x
        ]
        curves = paired_power(rows, dimension=4, windows=None, multiplicity=1).values
        ordinary = np.cos(x).mean(axis=1) ** 2
        np.testing.assert_allclose(
            curves["contrast"], -gamma * ordinary.mean(), rtol=4e-15, atol=0
        )
        np.testing.assert_allclose(
            curves["contrast_se"], gamma * ordinary.std(ddof=1) / 2, rtol=4e-15, atol=0
        )

    def test_paired_weak_damping_across_openings(self):
        x = X.copy()

        def reduced(gamma):
            rows = [
                trace_pair(y, widths=np.full(4, gamma), arguments=TIMES, window=None)
                for y in x
            ]
            return paired_power(rows, dimension=4, windows=None, multiplicity=1)

        strength = 2.0**-100
        tiny = reduced(strength)
        closed = reduced(0.0)
        delta, error = open_powers._difference(tiny, closed, "ordinary")
        ordinary = abs(np.exp(-1j * x[..., None] * TIMES).mean(axis=1)) ** 2
        np.testing.assert_allclose(
            delta[1], -strength * TIMES * ordinary.mean(axis=0), rtol=2e-14, atol=0
        )
        np.testing.assert_allclose(
            error[1],
            strength * TIMES * ordinary.std(axis=0, ddof=1) / 2,
            rtol=2e-14,
            atol=0,
        )

    def test_insufficient_samples_and_phase_resolution(self):
        for n in (1, 2, 3):
            result = estimate(diagonal_run(X[:n]), times=[0.0, 1e12, 0.5])
            for name, need in (
                ("ordinary", 1),
                ("connected", 2),
                ("ordinary_se", 2),
                ("connected_se", 3),
                ("contrast_se", 2),
            ):
                statuses = result.point_status(name)
                np.testing.assert_array_equal(statuses[..., 1], "phase_unresolved")
                np.testing.assert_array_equal(
                    statuses[..., [0, 2]], "insufficient_draws" if n < need else "ok"
                )
        for args in (
            dict(times=[-1]),
            dict(times=[]),
            dict(times=[np.inf]),
            dict(coordinate="affine", affine=[0, 1]),
            dict(coordinate="fit"),
            dict(single=-1),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                estimate(diagonal_run(), **args)

    def test_failed_opening_preserves_other_marginals_and_pairs(self):
        run = diagonal_run()
        run.rows[0].evidence[1, :, 1] = 1
        run.valid[0] = False
        result = estimate(run)
        self.assertEqual(result.retained, 3)
        self.assertEqual(
            [info["retained"] for info in result.details["openings"]], [4, 3, 4]
        )
        np.testing.assert_array_equal(
            result.values["ordinary"][0], estimate(diagonal_run()).values["ordinary"][0]
        )
        subset = estimate(diagonal_run(X[1:]))
        for name in (
            "ordinary",
            "ordinary_se",
            "ordinary_difference",
            "ordinary_difference_se",
            "connected_difference_se",
        ):
            np.testing.assert_array_equal(result.values[name][1], subset.values[name][1])

    def test_reopened_parent_and_result_with_generation_guarded(self):
        ensemble = GUE(num_majoranas=6, seed=231, dtype="complex128")
        spec = api.plan(
            ensemble,
            "resonances",
            sequence=ensemble.sequence,
            measurements=dict(
                fields=("poles",),
                coordinate="raw",
                contacts=np.eye(4, 2),
                multipliers=(0.5, 1.0),
            ),
        )
        with tempfile.TemporaryDirectory() as store:
            parent = api.save(
                api.sample(spec, indices=[1, 2, 3, 4], workers=1), store=store
            )
            with patch.object(resonances, "solve", side_effect=AssertionError):
                run = api.load(parent.id, store=store)
                result = api.estimate(
                    run,
                    statistic=dict(
                        kind="open_powers",
                        window=GAUSS,
                        single=0,
                        times=np.linspace(0.0, 2.0, 130),
                    ),
                    uncertainty="delete_draw",
                )
                key = api.attach(run, result)
                with patch.object(open_powers, "estimate", side_effect=AssertionError):
                    loaded = api.load(key, store=store)
                    self.assertEqual(loaded.parent_id, parent.id)
                    for name, x in result.payload.items():
                        np.testing.assert_array_equal(
                            x, loaded.payload[name], strict=True
                        )
                        np.testing.assert_array_equal(
                            result.point_status(name), loaded.point_status(name)
                        )
