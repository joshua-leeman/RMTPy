"""Independent finite-sample checks: population targets, not theory fits."""

import itertools
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import attrs
import numpy as np
from scipy.special import gammaln

from rmtpy import api
from rmtpy.inference.transmission import deficit
from rmtpy.simulations.scattering_correlations.fluctuation_statistics import (
    inelastic_statistics,
)
from rmtpy.simulations.statistics import (
    jackknife_statistics,
    update_realization_cross_products,
)
from tests.scattering_support import build_scattering_simulation, sample_data
from tests.support import assert_data_equal
from tests.test_elastic_enhancement_factor import build as build_enhancement
from tests.test_elastic_enhancement_factor_statistics import data_for
from tests.test_transmission_coefficients import diagonal_fixture
from tests.transmission_support import estimate, retained


def direct_gaussian_contraction(first, second):
    """Brute-force distinct-index definition, independent of moment algebra."""
    n = len(first)
    if n < 4:
        return np.full(first.shape[1:], np.nan)
    a, b = np.array(list(itertools.permutations(range(n), 2))).T
    second_order = np.mean(
        (first[a] * second[a].conj()) * (first[b].conj() * second[b])
        + (first[a] * second[a]) * (first[b].conj() * second[b].conj()),
        axis=0,
    )
    a, b, c, d = np.array(list(itertools.permutations(range(n), 4))).T
    fourth_order = np.mean(
        first[a] * first[b].conj() * second[c] * second[d].conj(), axis=0
    )
    return (second_order - 2 * fourth_order).real


def fluctuation_summary(first, second):
    mean = np.zeros((1, 6))
    products = np.zeros((1, 21))
    for count, (x, y) in enumerate(zip(first, second, strict=True)):
        features = np.array([[x.real, x.imag, y.real, y.imag, abs(x) ** 2, abs(y) ** 2]])
        update_realization_cross_products(features, mean, products, count)
    return inelastic_statistics(mean, products, len(first))


class ExactBiasTests(unittest.TestCase):
    def test_joint_gaussian_population_has_zero_mean_corrected_residual(self):
        rng = np.random.default_rng(719)
        trials, count = 12000, 20
        mean, products = np.zeros((trials, 6)), np.zeros((trials, 21))
        for index in range(count):
            x = (rng.normal(size=trials) + 0.4j * rng.normal(size=trials)) / 2
            y = 0.6 * x + (rng.normal(size=trials) + 1j * rng.normal(size=trials)) / 3
            x, y = x + 0.3 + 0.1j, y - 0.2 + 0.15j
            features = np.column_stack(
                (x.real, x.imag, y.real, y.imag, abs(x) ** 2, abs(y) ** 2)
            )
            update_realization_cross_products(features, mean, products, index)
        values = inelastic_statistics(mean, products, count)
        residual, plugin = (
            values["non_gaussian_residual"],
            values["non_gaussian_residual_plugin"],
        )
        self.assertLess(abs(np.mean(residual)), 5 * np.std(residual) / np.sqrt(trials))
        self.assertLess(np.mean(plugin), -3 * np.std(plugin) / np.sqrt(trials))

    def test_exact_expectations_for_bounded_non_gaussian_complex_population(self):
        states = np.array(
            [
                [0.1 + 0.2j, 0.25 - 0.1j],
                [0.7 - 0.2j, -0.3 + 0.4j],
                [-0.2 + 0.3j, 0.6 + 0.15j],
            ]
        )
        probabilities = np.array([0.2, 0.3, 0.5])
        mx, my = probabilities @ states
        x, y = states.T
        normal = probabilities @ (x * y.conj()) - mx * my.conjugate()
        anomalous = probabilities @ (x * y) - mx * my
        target_gaussian = (
            abs(normal) ** 2
            + abs(anomalous) ** 2
            + 2
            * np.real(
                mx.conjugate() * my * normal + mx.conjugate() * my.conjugate() * anomalous
            )
        )
        target_cross = probabilities @ (abs(x) ** 2 * abs(y) ** 2) - (
            probabilities @ abs(x) ** 2
        ) * (probabilities @ abs(y) ** 2)
        expected_g = expected_residual = expected_t = 0.0
        expected_normal = 0j
        for choices in itertools.product(range(3), repeat=4):
            weight = np.prod(probabilities[list(choices)])
            first, second = states[list(choices)].T
            values = fluctuation_summary(first, second)
            expected_g += weight * values["gaussian_cross_section"][0]
            expected_residual += weight * values["non_gaussian_residual"][0]
            expected_normal += weight * values["inelastic_correlation"][0]
            measured, _ = deficit(first)
            expected_t += weight * measured[0]
        np.testing.assert_allclose(expected_g, target_gaussian, atol=2e-16)
        np.testing.assert_allclose(
            expected_residual, target_cross - target_gaussian, atol=2e-16
        )
        np.testing.assert_allclose(expected_normal, normal, atol=2e-16)
        np.testing.assert_allclose(expected_t, 1 - abs(mx) ** 2, atol=2e-16)

    def test_contraction_matches_distinct_indices_including_anomalous_and_equal_pairs(
        self,
    ):
        rng = np.random.default_rng(1108)
        for n in (4, 7):
            x = 0.7 + 0.2j + (rng.normal(size=n) + 0.3j * rng.normal(size=n)) / 5
            y = -0.3 + 0.1j + 0.4 * x + rng.normal(size=n) / 5
            for first, second in ((x, y), (x, x), (x * 1e-6, y * 1e-6)):
                values = fluctuation_summary(first, second)
                expected = direct_gaussian_contraction(first, second)
                np.testing.assert_allclose(
                    values["gaussian_cross_section"][0], expected, rtol=2e-12, atol=1e-40
                )

    def test_sample_thresholds_and_unclipped_transmission(self):
        for n in range(4):
            values = fluctuation_summary(np.full(n, 0.2 + 0.1j), np.full(n, 0.4 - 0.1j))
            self.assertTrue(np.isnan(values["gaussian_cross_section"][0]))
            self.assertTrue(np.isnan(values["non_gaussian_residual"][0]))
            if n >= 2:
                np.testing.assert_array_equal(values["gaussian_cross_section_plugin"], 0)
        for n in (0, 1):
            transmission, _ = deficit(np.full(n, 0.5 + 0.1j))
            self.assertTrue(np.isnan(transmission[0]))
        (corrected, plugin), error = deficit([0.2, -0.2, 0.2j, -0.2j])
        self.assertGreater(corrected, 1.0)
        self.assertEqual(plugin, 1.0)
        np.testing.assert_array_equal(error, 0.0)
        constant = fluctuation_summary(np.full(8, 0.2 + 0.1j), np.full(8, 0.4 - 0.1j))
        np.testing.assert_array_equal(constant["non_gaussian_residual"], 0)


class EnhancementBiasTests(unittest.TestCase):
    def test_weighted_jackknife_and_invalid_replicates(self):
        full = np.array([2.0, 3.0])
        deleted = np.array([[1.8, 2.7], [2.1, 2.9], [1.9, 3.1]])
        sizes = np.array([3, 2, 2])
        weights = sizes / 7
        pseudo = np.array(
            [
                (full - (1 - w) * value) / w
                for w, value in zip(weights, deleted, strict=True)
            ]
        )
        expected = np.average(pseudo, axis=0, weights=weights)
        corrected, bias, error = jackknife_statistics(full, deleted, sizes, 7)
        np.testing.assert_allclose(corrected, expected)
        np.testing.assert_allclose(bias, full - expected)
        np.testing.assert_allclose(
            error**2, np.average((pseudo - expected) ** 2, axis=0, weights=weights) / 2
        )
        corrected, _, _ = jackknife_statistics(
            np.array([1.0]), np.full((3, 1), 2.0), np.ones(3, int), 3
        )
        np.testing.assert_allclose(corrected, -1, atol=1e-15)
        deleted[0, 1] = np.nan
        corrected, bias, error = jackknife_statistics(full, deleted, sizes, 7)
        self.assertTrue(np.all(np.isnan([corrected[1], bias[1], error[1]])))
        for sizes, count in ((np.array([1, 1]), 2), (np.array([1, 0, 1]), 2)):
            self.assertTrue(
                np.all(
                    np.isnan(
                        jackknife_statistics(full, deleted[: len(sizes)], sizes, count)
                    )
                )
            )

    def test_regular_ratio_bias_reduction_matches_analytic_gaussian_expectations(self):
        def expected_ratio(n):
            k = n - 1
            return np.exp(2 * (gammaln(k + 0.5) - gammaln(k))) / (k - 1)

        rng = np.random.default_rng(371)
        analytic_biases = []
        for n in (30, 60, 120):
            groups = np.arange(n) % 4
            sizes = np.bincount(groups)
            expected_full = expected_ratio(n)
            expected_deleted = np.array(
                [expected_ratio(n - int(size)) for size in sizes]
            )[:, None]
            analytic = jackknife_statistics(
                np.array([expected_full]), expected_deleted, sizes, n
            )[0][0]
            analytic_biases.append(abs(analytic - 1))
            self.assertLess(abs(analytic - 1), abs(expected_full - 1) / 5)
        self.assertLess(analytic_biases[-1], analytic_biases[0] / 12)
        n, trials = 30, 10000
        z = (
            rng.normal(size=(trials, n, 3)) + 1j * rng.normal(size=(trials, n, 3))
        ) / np.sqrt(2)

        def ratio(samples):
            variances = np.var(samples, axis=1, ddof=1)
            return np.sqrt(variances[:, 0] * variances[:, 1]) / variances[:, 2]

        full = ratio(z)
        groups = np.arange(n) % 4
        sizes = np.bincount(groups)
        deleted = np.array([ratio(z[:, groups != g]) for g in range(4)])
        corrected = jackknife_statistics(full, deleted, sizes, n)[0]
        expected_corrected = 4 * expected_ratio(n) - sum(
            (1 - s / n) * expected_ratio(n - int(s)) for s in sizes
        )
        self.assertLess(
            abs(np.mean(full) - expected_ratio(n)), 5 * np.std(full) / np.sqrt(trials)
        )
        self.assertLess(
            abs(np.mean(corrected) - expected_corrected),
            5 * np.std(corrected) / np.sqrt(trials),
        )


class BiasWorkflowTests(unittest.TestCase):
    def test_methods_are_recorded_in_manifests_and_archives(self):
        simulations = (
            attrs.evolve(build_scattering_simulation(realizs=6), compute_theory=False),
            attrs.evolve(build_enhancement(degree=0, realizs=6), compute_theory=False),
        )
        for simulation in simulations:
            simulation.execute()
            methods = simulation.manifest.execution["statistics_methods"]
            for data in simulation:
                self.assertEqual(
                    methods[str(data.to_path)], data.statistics_method_identifier
                )
            with tempfile.TemporaryDirectory() as root:
                directory = simulation.save(root)
                loaded = type(simulation).load(directory)
                for first, second in zip(simulation, loaded, strict=True):
                    assert_data_equal(self, first, second)

    def test_corrected_residual_error_requires_four_retained_draws(self):
        rng = np.random.default_rng(37)
        samples = (rng.normal(size=(6, 5, 2, 2)) + 1j * rng.normal(size=(6, 5, 2, 2))) / 5
        for count in (4, 5):
            d = sample_data(samples[:count], blocks=4)
            self.assertTrue(np.all(np.isfinite(d.non_gaussian_residual)))
            self.assertTrue(np.all(np.isnan(d.non_gaussian_standard_error)))
        d = sample_data(samples, blocks=3)
        self.assertTrue(np.all(np.isfinite(d.non_gaussian_standard_error)))

    def test_new_samples_invalidate_corrected_and_plugin_statistics(self):
        rng = np.random.default_rng(3)
        samples = (rng.normal(size=(9, 5, 4, 4)) + 1j * rng.normal(size=(9, 5, 4, 4))) / 8
        enhancement = data_for(samples)
        enhancement.accumulate_realization(samples[0])
        self.assertFalse(enhancement.statistics_computed)
        for name in (
            "enhancement_factor",
            "enhancement_factor_plugin",
            "enhancement_bias_estimate",
            "transmission_coefficients",
            "transmission_coefficients_plugin",
            "total_transmission_plugin",
        ):
            self.assertTrue(np.all(np.isnan(getattr(enhancement, name))), name)
        enhancement.compute_statistics()
        self.assertTrue(np.all(np.isfinite(enhancement.enhancement_factor)))
        d = sample_data(samples[:, :, :2, :2])
        d.accumulate_scattering(
            samples[0, :, :2, :2],
            first_indices=np.arange(4, -1, -1),
            second_indices=np.arange(5),
            center_index=2,
            num_energies=5,
        )
        for name in (
            "gaussian_cross_section",
            "gaussian_cross_section_plugin",
            "non_gaussian_residual",
            "non_gaussian_residual_plugin",
            "transmission_coefficients",
        ):
            self.assertTrue(np.all(np.isnan(getattr(d, name))), name)

    def test_pooling_round_trips_and_method_compatibility(self):
        rng = np.random.default_rng(91)
        samples = (
            rng.normal(size=(13, 5, 4, 4)) + 1j * rng.normal(size=(13, 5, 4, 4))
        ) / 7
        with tempfile.TemporaryDirectory() as root:
            x = np.diagonal(samples[:, :3, :2, :2], axis1=-2, axis2=-1)
            direct = estimate(diagonal_fixture(root, x))
            first = diagonal_fixture(root, x[:5])
            second = diagonal_fixture(root, x[5:], first=6)
            pooled = api.save(api.pool([second, first]), store=root)
            merged = retained(pooled, estimate(pooled))
            self.assertEqual(merged.method, "transmission")
            for name, value in direct.payload.items():
                np.testing.assert_array_equal(merged.payload[name], value, strict=True)
                np.testing.assert_array_equal(
                    merged.point_status(name), direct.point_status(name)
                )
            with self.assertRaises(ValueError):
                api.attach(pooled, replace(merged, method="incompatible"))
            with self.assertRaises(ValueError):
                api.attach(pooled, replace(merged, method="", calculation_digest=None))
        factories = (
            lambda x: sample_data(x[:, :, :2, :2]),
            lambda x: data_for(x),
        )
        for factory in factories:
            direct = factory(samples)
            merged = factory(samples[:5])
            merged.add_data_contribution(factory(samples[5:]))
            merged.compute_statistics()
            for name in direct._statistics:
                # The unchanged covariance projection can leave sqrt(roundoff)
                # in an identically zero imaginary standard error.
                tolerance = 1e-10 if name == "imag_standard_error" else 1e-14
                np.testing.assert_allclose(
                    getattr(merged, name),
                    getattr(direct, name),
                    rtol=1e-10,
                    atol=tolerance,
                    equal_nan=True,
                    err_msg=name,
                )
            with tempfile.TemporaryDirectory() as root:
                merged.save(directory=root)
                path = Path(root) / merged.to_path
                restored = type(merged).load(path)
                assert_data_equal(self, merged, restored)
                with np.load(path, allow_pickle=False) as archive:
                    payload = dict(archive)
                del payload["statistics_method_identifier"]
                np.savez(path, **payload)
                with self.assertRaisesRegex(ValueError, "rerun"):
                    type(merged).load(path)
            other = factory(samples[5:])
            object.__setattr__(other, "statistics_method_identifier", "incompatible")
            with self.assertRaises(ValueError):
                merged.add_data_contribution(other)
            if hasattr(merged, "scattering_diagonal_norm_sum"):
                with self.assertRaises(ValueError):
                    attrs.evolve(
                        merged,
                        scattering_diagonal_norm_sum=np.full(
                            merged.num_open_channels, -1.0
                        ),
                    )

    def test_undefined_deleted_ratio_keeps_plugin_and_zero_variance_is_valid(self):
        samples = np.broadcast_to(np.eye(4, dtype=complex), (6, 1, 4, 4)).copy()
        samples[:, 0, 0, 0] = np.arange(6) / 10
        samples[:, 0, 1, 1] = np.arange(6) / 20
        samples[0, 0, 0, 1] = 0.1
        d = data_for(samples, blocks=3)
        self.assertTrue(np.isfinite(d.enhancement_factor_plugin[0, 0]))
        self.assertTrue(np.isnan(d.enhancement_factor[0, 0]))
        self.assertTrue(np.isnan(d.enhancement_standard_error[0, 0]))
