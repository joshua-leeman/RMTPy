import math
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np
from scipy.integrate import quad

from rmtpy.simulations.elastic_enhancement_factor import (
    ElasticEnhancementFactorData,
    elastic_enhancement_reference,
)
from tests.support import assert_data_equal

THEORY_MODULE = (
    "rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_theory"
)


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
    count = samples.shape[1]
    coordinates = (
        np.arange(1, count + 1, dtype=float)
        if multipliers is None
        else np.asarray(multipliers, dtype=float)
    )
    data = ElasticEnhancementFactorData(
        num_open_channels=4,
        channel_pairs=((0, 1), (2, 3), (1, 0)),
        coupling_multipliers=coordinates,
        coupling_alphas=2 * np.log10(coordinates),
        jackknife_blocks=blocks,
        ericson_t=np.array([0.0, 4.0]),
    )
    for sweep in samples:
        data.accumulate_realization(iter(sweep))
    data.compute_statistics()
    return data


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
        expected = explicit(self.samples, data.channel_pairs)
        for name, values in zip(
            (
                "mean_s",
                "transmission_coefficients",
                "elastic_variance",
                "inelastic_variance",
                "enhancement_factor_plugin",
            ),
            expected,
            strict=True,
        ):
            np.testing.assert_allclose(
                getattr(data, name), values, rtol=3e-14, atol=1e-16
            )
        np.testing.assert_allclose(data.total_transmission, np.sum(expected[1], axis=-1))
        self.assertEqual(data.realizs, 19)
        self.assertEqual(np.sum(data.group_counts), 19)
        self.assertEqual(data.group_counts.shape, (4,))
        self.assertEqual(data.group_amplitude_mean.shape, (4, 3, 3, 6))
        self.assertEqual(data.group_amplitude_products.shape, (4, 3, 3, 21))
        self.assertEqual(data.elastic_variance.shape, (3, 3, 2))
        self.assertEqual(data.mean_s.shape, (3, 4))
        self.assertEqual(data.enhancement_factor.shape, (3, 3))
        groups = np.arange(len(self.samples)) % 4
        deletions = [
            explicit(self.samples[groups != g], data.channel_pairs) for g in range(4)
        ]
        sizes = [np.count_nonzero(groups == g) for g in range(4)]
        weights = np.array(sizes) / len(self.samples)
        corrected = sum(
            expected[4] - (1 - weight) * row[4]
            for weight, row in zip(weights, deletions, strict=True)
        )
        np.testing.assert_allclose(data.enhancement_factor, corrected, rtol=3e-13)
        np.testing.assert_allclose(
            data.enhancement_bias_estimate, expected[4] - corrected, atol=1e-14
        )
        np.testing.assert_allclose(
            data.transmission_coefficients_plugin,
            np.clip(1 - abs(expected[0]) ** 2, 0, 1),
        )
        w_error = offline_error(expected[4], [row[4] for row in deletions], sizes)
        t_error = offline_error(
            np.sum(expected[1], axis=-1),
            [np.sum(row[1], axis=-1) for row in deletions],
            sizes,
        )
        np.testing.assert_allclose(
            data.enhancement_standard_error, w_error, rtol=3e-13, atol=1e-15
        )
        np.testing.assert_allclose(
            data.total_transmission_standard_error, t_error, atol=1e-14
        )

    def test_equal_diagonals_and_reversed_pairs(self):
        samples = self.samples.copy()
        samples[:, :, 1, 1] = samples[:, :, 0, 0] + 0.25j
        equal = data_for(samples)
        np.testing.assert_allclose(
            equal.enhancement_factor_plugin[:, 0],
            equal.elastic_variance[:, 0, 0] / equal.inelastic_variance[:, 0],
        )

        samples[:, :, 1, 1] = 3 * samples[:, :, 0, 0] + 0.25j
        unequal = data_for(samples)
        np.testing.assert_allclose(
            unequal.enhancement_factor_plugin[:, 0],
            3 * unequal.elastic_variance[:, 0, 0] / unequal.inelastic_variance[:, 0],
        )
        np.testing.assert_allclose(
            unequal.elastic_variance[:, 0], unequal.elastic_variance[:, 2, ::-1]
        )
        np.testing.assert_allclose(
            unequal.enhancement_factor_plugin[:, 0] * unequal.inelastic_variance[:, 0],
            unequal.enhancement_factor_plugin[:, 2] * unequal.inelastic_variance[:, 2],
        )
        self.assertGreater(
            np.max(
                np.abs(
                    unequal.enhancement_factor[:, 0] - unequal.enhancement_factor[:, 2]
                )
            ),
            0.01,
        )
        samples[:, :, 1, 0] = samples[:, :, 0, 1]
        reciprocal = data_for(samples)
        np.testing.assert_allclose(
            reciprocal.enhancement_factor[:, 0], reciprocal.enhancement_factor[:, 2]
        )

    def test_unequal_contributions_pool_every_coordinate_and_group_assignment(self):
        first, second = data_for(self.samples[:5]), data_for(self.samples[5:])
        wrong_average = (
            5 * first.enhancement_factor + 14 * second.enhancement_factor
        ) / 19
        first.add_data_contribution(second)
        self.assertFalse(first.statistics_computed)
        first.compute_statistics()
        whole = data_for(self.samples)
        for name in (
            "group_counts",
            "group_diagonal_mean",
            "group_diagonal_norm_sum",
            "group_amplitude_mean",
            "group_amplitude_products",
            "elastic_variance",
            "inelastic_variance",
            "enhancement_factor",
            "enhancement_factor_plugin",
            "enhancement_bias_estimate",
            "enhancement_standard_error",
            "transmission_coefficients",
            "total_transmission",
            "total_transmission_standard_error",
        ):
            np.testing.assert_allclose(
                getattr(first, name), getattr(whole, name), rtol=5e-13, atol=1e-15
            )
        self.assertGreater(
            np.max(np.abs(wrong_average - whole.enhancement_factor)), 0.001
        )
        for kwargs in (
            {"coupling_multipliers": [1, 2, 4]},
            {"coupling_alphas": [0, 1, 2]},
            {"ericson_t": [0, 3]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                first.add_data_contribution(attrs.evolve(second, **kwargs))

    def test_zero_denominators_small_samples_and_stable_centering(self):
        for count in (0, 1, 2):
            data = data_for(self.samples[:count])
            self.assertTrue(np.all(np.isnan(data.enhancement_standard_error)))
            self.assertTrue(np.all(np.isnan(data.total_transmission_standard_error)))
            if count < 2:
                self.assertTrue(np.all(np.isnan(data.enhancement_factor)))
        data = data_for(np.broadcast_to(np.eye(4, dtype=complex), (8, 3, 4, 4)))
        np.testing.assert_array_equal(data.transmission_coefficients, 0)
        np.testing.assert_array_equal(data.total_transmission, 0)
        self.assertTrue(np.all(np.isnan(data.enhancement_factor)))
        for channel in (0, 1):
            samples = self.samples.copy()
            samples[:, :, channel, channel] = 0.5 + 0.25j
            zero = data_for(samples)
            np.testing.assert_array_equal(zero.enhancement_factor[:, (0, 2)], 0)
            np.testing.assert_array_equal(zero.enhancement_standard_error[:, (0, 2)], 0)
        shifted = self.samples * 1e-8 + 0.5 + 0.2j
        actual = data_for(shifted)
        np.testing.assert_allclose(
            actual.enhancement_factor_plugin,
            explicit(shifted, actual.channel_pairs)[4],
            rtol=2e-7,
        )

    def test_incomplete_or_invalid_sweeps_do_not_change_statistics(self):
        data = data_for(self.samples[:3])
        before = data.group_amplitude_products.copy()
        for sweep in (
            self.samples[0, :2],
            self.samples[0, [0, 1, 2, 0]],
            np.full((3, 4, 4), complex(np.nan)),
        ):
            with self.assertRaises(ValueError):
                data.accumulate_realization(iter(sweep))
            self.assertEqual(data.realizs, 3)
            np.testing.assert_array_equal(data.group_amplitude_products, before)
            self.assertTrue(data.statistics_computed)

    def test_archive_round_trip_and_fresh_layout_validation(self):
        data = data_for(self.samples)
        object.__setattr__(data, "ericson_messages", (("diagnostic", ""), ("", "")))
        elastic_messages = tuple(
            tuple(
                tuple(
                    (f"aa-{beta}-{strength}-{pair}", "bb diagnostic") for pair in range(3)
                )
                for strength in data.theory_coupling_multipliers
            )
            for beta in (1, 2)
        )
        object.__setattr__(data, "theory_elastic_messages", elastic_messages)
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            path = Path(root) / data.to_path
            restored = ElasticEnhancementFactorData.load(path)
            assert_data_equal(self, data, restored)
            with np.load(path, allow_pickle=False) as source:
                payload = dict(source)
            payload["coupling_multiplier"] = np.array(1.0)
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "fields"):
                ElasticEnhancementFactorData.load(path)
        self.assertFalse(hasattr(data, "energy"))
        self.assertFalse(hasattr(data, "coupling_multiplier"))
        counts = data.group_counts.copy()
        counts[0] += 1
        with self.assertRaises(ValueError):
            attrs.evolve(data, group_counts=counts)
        products = data.group_amplitude_products.copy()
        products[0, 0, 0, 11] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            attrs.evolve(data, group_amplitude_products=products)
        with self.assertRaisesRegex(ValueError, "both aa and bb"):
            attrs.evolve(
                data,
                theory_elastic_messages=tuple(
                    tuple(tuple((pair[0],) for pair in row) for row in theory)
                    for theory in elastic_messages
                ),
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
                attrs.evolve(data, channel_pairs=pairs)
