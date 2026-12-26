import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling
from rmtpy.ensembles import GSE, Poisson
from rmtpy.power import (
    common_weights,
    complete_power,
    estimate_power,
    level_weights,
    paired_power,
    trace_pair,
)
from tests.test_physical_multiplets import fixed, plan_for


def gaussian(center, width):
    return dict(kind="gaussian", center=center, width=width)


def estimate(run, window, coordinate="raw", **options):
    kind = "open_powers" if run.plan.experiment == "resonances" else "power"
    return api.estimate(
        run,
        statistic=dict(
            kind=kind, times=[0.0, 0.375], window=window, coordinate=coordinate, **options
        ),
        uncertainty="delete_draw",
    )


def weighted(levels, window):
    weights = [level_weights(x, window=window) for x in levels]
    rows = [
        trace_pair(x, arguments=[0.0, 0.25], widths=np.zeros(len(x)), window=w)
        for x, w in zip(levels, weights, strict=True)
    ]
    return paired_power(
        rows, windows=weights, dimension=levels.shape[1], multiplicity=1
    ).values


class SpectralPrecision(unittest.TestCase):
    def setUp(self):
        self.store = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_paired_uniform_affine_boundary_and_neighbors(self):
        model = Poisson(
            num_majoranas=8,
            seed=619107,
            dtype="complex128",
            interaction_strength=0.125,
            eigvec_ensemble_flag="GSE",
        )
        for contacts in (None, 0.5 * np.eye(8)):
            run = api.save(
                api.sample(plan_for(model, contacts), indices=[1], workers=1),
                store=self.store,
            )
            edge = -2.793936037604171
            for first in (True, False):
                for closed in (True, False):
                    for direction in (-1, 0, 1):
                        point = (
                            np.nextafter(edge, np.copysign(np.inf, direction))
                            if direction
                            else edge
                        )
                        left, right = (
                            (point, edge + 0.01) if first else (edge - 0.01, point)
                        )
                        result = estimate(
                            run,
                            dict(kind="hard", left=left, right=right, closed=closed),
                            "ensemble",
                        )
                        included = (direction < 0 if first else direction > 0) or (
                            not direction and closed
                        )
                        self.assertEqual(result.retained, 1)
                        self.assertEqual(result.attempted, 1)
                        if included:
                            np.testing.assert_array_equal(
                                result.payload["ordinary"][..., 0], 0.125
                            )
                        else:
                            self.assertTrue(np.isnan(result.payload["ordinary"]).all())
                            np.testing.assert_array_equal(
                                result.point_status("ordinary"),
                                "zero_denominator"
                                if contacts is None
                                else "zero_pooled_weight",
                            )

    def test_fitted_and_nonlinear_edge_resolution(self):
        model = GSE(num_majoranas=8, seed=231, dtype="complex128")
        for contacts in (None, 0.5 * np.eye(8)):
            run = api.save(
                api.sample(plan_for(model, contacts), indices=range(1, 6), workers=1),
                store=self.store,
            )
            for coordinate, options in (("ensemble", {}), ("fit", dict(degree=1))):
                result = estimate(run, None, coordinate, **options)
                details = (
                    result.details if contacts is None else result.details["openings"][0]
                )
                i = details["excluded"].index(None)
                edge = details["maps"][i]["coordinates"][0]
                hard = dict(kind="hard", left=edge, right=1.0, closed=True)
                tied = estimate(run, hard, coordinate, **options)
                np.testing.assert_array_equal(
                    tied.point_status("ordinary")[..., 0]
                    if contacts is None
                    else tied.point_status("ordinary")[0, 0],
                    "unresolved_window_boundary",
                )
                self.assertEqual(tied.retained, result.retained)
                safe = estimate(run, dict(hard, left=edge - 1e-6), coordinate, **options)
                self.assertTrue(
                    np.isfinite(safe.payload["ordinary"].reshape(-1, 2)[0]).all()
                )

    def test_sub_ulp_offset_in_the_physical_pair_center(self):
        model = GSE(num_majoranas=6, dtype="complex128", seed=861705)
        h = np.kron(np.eye(2), [[1e-17, 0.5], [0.5, 1e-17]]).astype(complex)

        def fixture(sequence, *, index, **kwargs):
            return fixed(api.draw(sequence, index=index, **kwargs), h)

        for contacts in (None, 0.5 * np.eye(4)):
            with patch.object(sampling, "draw", side_effect=fixture):
                sample = api.sample(
                    plan_for(model, contacts), indices=[1, 2, 3], workers=1
                )
            parent = api.save(sample, store=self.store)
            result = estimate(parent, gaussian(0.0, 1e-9))
            np.testing.assert_allclose(
                result.payload["ordinary"][..., 0],
                0.25 * (1 + 1 / np.cosh(10)),
                rtol=1e-14,
            )

    def test_equal_and_unequal_trace_fluctuations(self):
        x = np.array([[-0.125, 0.125], [-0.25, 0.25], [-0.5, 0.5]])
        t = np.array([0.0, 1e-8, -1e-8])
        rows = [complete_power(r, times=t, multiplicity=1) for r in x]
        z, power, deficit = map(np.stack, zip(*rows, strict=True))
        result = estimate_power(
            z,
            dimension=2,
            window=None,
            multiplicity=1,
            uncertainty="delete_draw",
            complete_rows=(power, deficit),
        )
        for value in (result.connected, result.connected_se, 1.5 * result.plugin):
            np.testing.assert_allclose(
                value, [0.0, 3.84521484375e-35, 3.84521484375e-35], rtol=1e-14, atol=0
            )
        for shifts in ([0, 0, 0], [0, 0.25, -0.5]):
            for offset in (0.0, 37.25):
                radii = x[:, 1]
                inc = -2 * np.sin(radii * 1e-8 / 2) ** 2
                drift = np.asarray(shifts) * 1e-8
                signal = inc + (1 + inc) * np.expm1(-1j * drift)
                poles = [
                    trace_pair(
                        r + offset + s,
                        widths=np.zeros(2),
                        arguments=t[:2],
                        window=None,
                        origin=offset,
                    )
                    for r, s in zip(x, shifts, strict=True)
                ]
                actual = paired_power(poles, dimension=2, multiplicity=1, windows=None)
                np.testing.assert_allclose(
                    actual.values["connected"][:, 1],
                    signal.var(ddof=1),
                    atol=0,
                    rtol=1e-13,
                )

    def test_gaussian_extreme_scales_multilevel_ties_and_reversed_order(self):
        x = np.array([1e-17, 2e-17, 1.0, 1.5])
        for sign in (-1, 1):
            w = level_weights(x * sign, window=gaussian(0.5 * sign, 1e-11))
            np.testing.assert_array_equal(w.weights, [0, 1, 0, 0])
            w = level_weights(x[::-1] * sign, window=gaussian(0.5 * sign, 1e-11))
            np.testing.assert_array_equal(w.weights, [0, 0, 1, 0])
        w = level_weights([-0.5, 0.5], window=gaussian(1e-17, 1e-9))
        np.testing.assert_allclose(w.weights, [np.exp(-10), 1], rtol=1e-14, atol=0)
        w = level_weights([-0.5, 0.5], window=gaussian(0.0, 1e-300))
        np.testing.assert_array_equal(w.weights, [1, 1])
        np.testing.assert_array_equal(common_weights([w, w])[1], [2, 2])
        remote = level_weights([-1e308, 1e308], window=gaussian(1e308, 1e308))
        np.testing.assert_allclose(remote.weights, [np.exp(-2), 1], rtol=1e-14)

    def test_remote_zero_time_signal_and_literal_deletions(self):
        levels = np.array([[-0.8, 0.3], [-0.15, 0.45], [-0.5, 0.9], [-0.45, 0.25]])
        for w in (gaussian(1e16, 1e8), gaussian(1e308, 1e154)):
            result = weighted(levels, w)
            np.testing.assert_allclose(
                result["ordinary"][:, 0], 0.8115182624584797, rtol=1e-14
            )
            np.testing.assert_allclose(
                result["connected"][:, 0], 0.048549977966048194, rtol=1e-14
            )
        for w in (gaussian(0.25, 1e-300), gaussian(0.25, 0.008), gaussian(1e16, 1e8)):
            result = weighted(levels, w)
            deleted = [weighted(np.delete(levels, i, axis=0), w) for i in range(4)]
            for name in ("ordinary", "connected"):
                expected = np.std([r[name] for r in deleted], axis=0) * np.sqrt(3)
                np.testing.assert_allclose(result[name + "_se"], expected, atol=1e-15)
        empty = dict(kind="hard", left=0.24, right=0.26, closed=True)
        single = weighted(levels, empty)
        for name in ("ordinary", "connected"):
            self.assertTrue(np.isfinite(single[name]).all())
            self.assertTrue(np.isnan(single[name + "_se"]).all())

    def test_near_uniform_but_fluctuating_weight(self):
        y = np.array([1.0, 3.0, 7.0, 11.0]) / 16
        result = weighted(np.stack((-y, y), axis=1), gaussian(0.0, 1e8))
        np.testing.assert_allclose(
            result["ordinary_spread"][:, 0],
            np.std(y**2, ddof=1) * 1e-16,
            rtol=2e-14,
            atol=0,
        )
        np.testing.assert_array_equal(result["ordinary_se"][:, 0], 0)
        np.testing.assert_allclose(
            result["connected"][:, 0], np.var(y**2, ddof=1) * 0.25e-32, rtol=2e-14, atol=0
        )
