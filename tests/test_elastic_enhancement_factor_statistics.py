import math
import tempfile
import unittest
from dataclasses import replace
from typing import cast
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad

from rmtpy import api
from rmtpy.families import enhancement
from rmtpy.theory.bulk import elastic_enhancement_reference
from tests.test_ordered_inference import analysis, fixture, physical

THEORY_MODULE = "rmtpy.theory.bulk"
PAIRS = ((0, 1), (2, 3), (1, 0))


class EnhancementReferenceTests(unittest.TestCase):
    def test_goe_matches_original_equation_315(self):
        grid = np.array([0.001, 0.1, 1.0, 10.0, 100.0])
        expected = []
        for t in grid:
            first = quad(
                lambda s, t=t: s * (2 - math.log1p(s)) * math.exp(-t * s / 2),
                0,
                2,
                epsabs=1e-11,
            )[0]
            second = quad(
                lambda s, t=t: (4 - s * math.log1p(2 / (s - 1))) * math.exp(-t * s / 2),
                2,
                np.inf,
                epsabs=1e-11,
            )[0]
            expected.append(2 + t * (first + second) / 4)
        actual = elastic_enhancement_reference(grid, dyson_index=1)
        np.testing.assert_allclose(actual.value, expected, rtol=2e-10, atol=2e-10)
        self.assertTrue(np.all(actual.absolute_error >= 0))
        self.assertFalse(any(actual.messages))

    def test_gue_closed_form_and_all_reference_limits(self):
        grid = np.array([0, 1e-12, 0.2, 1, 10, 1e6])
        actual = elastic_enhancement_reference(grid, dyson_index=2)
        expected = np.r_[2, 1 - np.expm1(-grid[1:]) / grid[1:]]
        np.testing.assert_array_equal(actual.value, expected)
        np.testing.assert_array_equal(actual.absolute_error, 0)
        for beta in (1, 2, 4):
            result = elastic_enhancement_reference(
                np.array([0, 1e-8, 1e5]), dyson_index=beta
            )
            self.assertEqual(result.value[0], 1 + 2 / beta)
            self.assertAlmostEqual(result.value[1], 1 + 2 / beta, delta=1e-8)
            self.assertAlmostEqual(result.value[2], 2 / beta, delta=3e-5)
        small = elastic_enhancement_reference(np.array([0, 1e-5]), dyson_index=1).value
        self.assertAlmostEqual((small[1] - small[0]) / 1e-5, -0.5, delta=0.001)

    def test_provisional_gse_integrates_negative_cluster_form_factor(self):
        grid = np.array([0.001, 0.1, 1, 10, 100])
        expected = []
        for t in grid:

            def integrand(tau, t=t):
                b2 = 1 - tau / 2 + tau / 4 * math.log(abs(1 - tau))
                return math.exp(-t * tau) * b2

            transform = (
                quad(integrand, 0, 1, epsabs=1e-12)[0]
                + quad(integrand, 1, 2, epsabs=1e-12)[0]
            )
            expected.append(1.5 - t * transform)
        actual = elastic_enhancement_reference(grid, dyson_index=4)
        tighter = elastic_enhancement_reference(
            grid, dyson_index=4, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(actual.value, expected, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(actual.value, tighter.value, atol=2e-10, rtol=2e-10)
        self.assertAlmostEqual(actual.value[2], 1.1051070404, places=9)

    def test_invalid_inputs_and_quadrature_diagnostics(self):
        for beta in (0, 3, True, 1.5):
            with self.assertRaises((ValueError, TypeError)):
                elastic_enhancement_reference([1], dyson_index=cast(int, beta))
        for grid in ([], [-1], [np.nan], [np.inf], [[1]]):
            with self.assertRaises(ValueError):
                elastic_enhancement_reference(cast(list[float], grid), dyson_index=1)
        for value in (0, -1, np.nan, np.inf, True):
            with self.assertRaises((ValueError, TypeError)):
                elastic_enhancement_reference([1], dyson_index=1, atol=value)
        with (
            patch(
                THEORY_MODULE + ".quad",
                return_value=(0.2, 0.01, {}, "quadrature diagnostic"),
            ),
            self.assertWarnsRegex(RuntimeWarning, "quadrature diagnostic"),
        ):
            result = elastic_enhancement_reference([0.5], dyson_index=1)
        self.assertEqual(result.messages, ("quadrature diagnostic",))
        self.assertGreater(result.absolute_error[0], 0)


def data_for(samples, *, blocks=4, multipliers=None):
    if samples.ndim == 3:
        samples = samples[:, None, :, :]
    run = fixture(
        np.repeat(samples[:, :, None, None], 2, axis=3), multipliers=multipliers
    )
    return enhancement.estimate(run, groups=blocks).values


def explicit(samples, pairs):
    mean_s = np.mean(np.diagonal(samples, axis1=-2, axis2=-1), axis=0)
    transmissions = (
        1
        - np.abs(mean_s) ** 2
        + np.var(np.diagonal(samples, axis1=-2, axis2=-1), axis=0, ddof=1) / len(samples)
    )
    elastic = np.stack(
        [
            np.stack(
                [np.var(samples[:, :, c, c], axis=0, ddof=1) for c in (a, b)],
                axis=-1,
            )
            for a, b in pairs
        ],
        axis=-2,
    )
    inelastic = np.stack(
        [np.var(samples[:, :, a, b], axis=0, ddof=1) for a, b in pairs], axis=-1
    )
    enhancement = np.sqrt(np.prod(elastic, axis=-1)) / inelastic
    return mean_s, transmissions, elastic, inelastic, enhancement


def offline_error(full, deletions, sizes):
    weights = np.array(sizes) / sum(sizes)
    pseudo = np.array(
        [
            (full - (1 - w) * deleted) / w
            for w, deleted in zip(weights, deletions, strict=True)
        ]
    )
    center = np.average(pseudo, axis=0, weights=weights)
    return np.sqrt(
        np.average((pseudo - center) ** 2, axis=0, weights=weights) / (len(weights) - 1)
    )


class EnhancementStatisticsTests(unittest.TestCase):
    samples: np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]] = np.empty(
        (0, 3, 4, 4), dtype=np.complex128
    )

    def setUp(self):
        rng = np.random.default_rng(123)
        self.samples = (
            0.2
            + 0.1j
            + 0.07
            * (rng.normal(size=(19, 3, 4, 4)) + 1j * rng.normal(size=(19, 3, 4, 4)))
        )
        self.samples[:, :, 1, 1] = 3 * self.samples[:, :, 1, 1] + 0.1 - 0.2j

    def test_complete_sweep_variances_transmissions_and_paired_errors(self):
        data = data_for(self.samples)
        expected = explicit(self.samples, PAIRS)
        np.testing.assert_allclose(
            data["mean"][:, ::5], expected[0], rtol=3e-14, atol=1e-16
        )
        actual = (
            data["T"],
            np.stack([data["variance_a"], data["variance_b"]], axis=-1),
            data["denominator"],
            data["plugin"],
        )
        for fields, values in zip(actual, expected[1:], strict=True):
            np.testing.assert_allclose(fields, values, rtol=3e-14, atol=1e-16)
        np.testing.assert_allclose(data["sum_T"], np.sum(expected[1], axis=-1))
        np.testing.assert_equal(data["retained"], 19)
        np.testing.assert_equal(data["sizes"].sum(axis=0), 19)
        self.assertEqual(data["sizes"].shape, (4, 3, 3))
        self.assertEqual(data["deleted"].shape, (4, 3, 3))
        self.assertEqual(data["T"].shape, (3, 4))
        self.assertEqual(data["F"].shape, (3, 3))
        groups = np.arange(len(self.samples)) % 4
        deletions = [explicit(self.samples[groups != g], PAIRS) for g in range(4)]
        sizes = [np.count_nonzero(groups == g) for g in range(4)]
        weights = np.array(sizes) / len(self.samples)
        corrected = sum(
            expected[4] - (1 - weight) * row[4]
            for weight, row in zip(weights, deletions, strict=True)
        )
        np.testing.assert_allclose(data["F"], corrected, rtol=3e-13)
        np.testing.assert_allclose(data["bias"], expected[4] - corrected, atol=1e-14)
        np.testing.assert_allclose(
            data["T_plugin"],
            np.clip(1 - abs(expected[0]) ** 2, 0, 1),
        )
        w_error = offline_error(expected[4], [row[4] for row in deletions], sizes)
        t_error = offline_error(
            np.sum(expected[1], axis=-1),
            [np.sum(row[1], axis=-1) for row in deletions],
            sizes,
        )
        np.testing.assert_allclose(data["se"], w_error, rtol=3e-13, atol=1e-15)
        np.testing.assert_allclose(data["sum_T_se"], t_error, atol=1e-14)

    def test_equal_diagonals_and_reversed_pairs(self):
        samples = self.samples.copy()
        samples[:, :, 1, 1] = samples[:, :, 0, 0] + 0.25j
        equal = data_for(samples)
        np.testing.assert_allclose(
            equal["plugin"][:, 0],
            equal["variance_a"][:, 0] / equal["denominator"][:, 0],
        )

        samples[:, :, 1, 1] = 3 * samples[:, :, 0, 0] + 0.25j
        unequal = data_for(samples)
        np.testing.assert_allclose(
            unequal["plugin"][:, 0],
            3 * unequal["variance_a"][:, 0] / unequal["denominator"][:, 0],
        )
        np.testing.assert_allclose(
            unequal["variance_a"][:, 0], unequal["variance_b"][:, 2]
        )
        np.testing.assert_allclose(
            unequal["plugin"][:, 0] * unequal["denominator"][:, 0],
            unequal["plugin"][:, 2] * unequal["denominator"][:, 2],
        )
        self.assertGreater(
            np.max(np.abs(unequal["F"][:, 0] - unequal["F"][:, 2])),
            0.01,
        )
        samples[:, :, 1, 0] = samples[:, :, 0, 1]
        reciprocal = data_for(samples)
        np.testing.assert_allclose(reciprocal["F"][:, 0], reciprocal["F"][:, 2])

    def test_unequal_contributions_pool_every_coordinate_and_group_assignment(self):
        first, second = data_for(self.samples[:5]), data_for(self.samples[5:])
        wrong_average = (5 * first["F"] + 14 * second["F"]) / 19
        whole = data_for(self.samples)
        self.assertGreater(np.max(np.abs(wrong_average - whole["F"])), 0.001)
        with tempfile.TemporaryDirectory() as root:
            a = physical(root, "enhancement", indices=range(1, 6))
            b = physical(root, "enhancement", indices=range(6, 20))
            full = physical(root, "enhancement", indices=range(1, 20))
            merged = api.save(api.pool([b, a]), store=root)
            direct = analysis(full, groups=4)
            pooled = analysis(merged, groups=4)
            for key in direct.values:
                np.testing.assert_array_equal(pooled.values[key], direct.values[key])
            for kwargs in (dict(multipliers=(1, 2, 4)), dict(loss=0.2), dict(center=0.3)):
                other = physical(root, "enhancement", indices=range(6, 10), **kwargs)
                with self.assertRaises(ValueError):
                    api.pool([a, other])

    def test_zero_denominators_small_samples_and_stable_centering(self):
        for count in (0, 1, 2):
            data = data_for(self.samples[:count])
            self.assertTrue(np.all(np.isnan(data["se"])))
            self.assertTrue(np.all(np.isnan(data["sum_T_se"])))
            if count < 2:
                self.assertTrue(np.all(np.isnan(data["F"])))
        data = data_for(np.broadcast_to(np.eye(4, dtype=complex), (8, 3, 4, 4)))
        np.testing.assert_array_equal(data["T"], 0)
        np.testing.assert_array_equal(data["sum_T"], 0)
        self.assertTrue(np.all(np.isnan(data["F"])))
        for channel in (0, 1):
            samples = self.samples.copy()
            samples[:, :, channel, channel] = 0.5 + 0.25j
            zero = data_for(samples)
            np.testing.assert_array_equal(zero["F"][:, (0, 2)], 0)
            np.testing.assert_array_equal(zero["se"][:, (0, 2)], 0)
        shifted = self.samples * 1e-8 + 0.5 + 0.2j
        actual = data_for(shifted)
        np.testing.assert_allclose(
            actual["plugin"],
            explicit(shifted, PAIRS)[4],
            rtol=2e-7,
        )

    def test_incomplete_or_invalid_sweeps_do_not_change_statistics(self):
        data = data_for(self.samples[:3])
        before = data["deleted"].copy()
        with tempfile.TemporaryDirectory() as root:
            run = physical(root, "enhancement", indices=range(1, 4))
            for array in (
                run.rows[0].amplitudes[:1],
                np.repeat(run.rows[0].amplitudes, 2, axis=0),
                np.full_like(run.rows[0].amplitudes, np.nan),
            ):
                receipt = run.receipts[0]
                invalid = replace(
                    receipt,
                    observations=(
                        replace(run.rows[0], amplitudes=array),
                        *receipt.observations[1:],
                    ),
                )
                with self.assertRaises(ValueError):
                    analysis(replace(run, receipts=(invalid,)))
                self.assertEqual(analysis(run).attempted, 3)
                np.testing.assert_array_equal(data["deleted"], before)

    def test_archive_round_trip_and_fresh_layout_validation(self):
        with tempfile.TemporaryDirectory() as root:
            run = physical(root, "enhancement")
            data = analysis(run, groups=4)
            restored = api.load(api.attach(run, data), store=root)
            for key in data.values:
                np.testing.assert_array_equal(data.values[key], restored.values[key])
            self.assertEqual(restored.details["groups"], 4)
            self.assertNotIn("energy", data.payload)
            self.assertNotIn("coupling_multiplier", data.payload)
            for key in ("sizes", "variance_a", "deleted_denominator"):
                with self.assertRaises(ValueError):
                    restored.values[key].flat[0] = -1
                with self.assertRaises(ValueError):
                    api.attach(
                        run, replace(data, values=data.values | {key: np.zeros((3,))})
                    )
            with self.assertRaises(ValueError):
                api.attach(
                    run, replace(data, details=data.details | {"diagnostic": "foreign"})
                )
            for pairs in (
                (),
                ((0, 0),),
                ((True, 1),),
                ((-1, 1),),
                ((0, 4),),
                ((0, 1), (0, 1)),
            ):
                with self.assertRaises((ValueError, TypeError)):
                    analysis(run, directions=pairs)
