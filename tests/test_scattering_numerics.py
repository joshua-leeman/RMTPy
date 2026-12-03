"""Physics identities, independent integrals, and observable-level error checks."""

import math
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from rmtpy.scattering import (
    VWZ,
    AccuracyStatus,
    EricsonCorrelation,
    GUECorrelation,
    ScatteringConvergenceError,
)
from tests.scattering_reference_integrals import (
    goe_original_density,
    gue_single_d,
    gue_single_physical_density,
    gue_single_transform,
)


class ScatteringNumericsTests(unittest.TestCase):
    def test_goe_original_variable_references_and_panel_boundaries(self):
        model = VWZ(transmissions=[0.3, 0.7])
        for p in (
            0.0001,
            0.2,
            1.999999,
            2.0,
            2.000001,
            4.0,
            7.999999,
            8.0,
            8.000001,
            31.999999,
            32.0,
            32.000001,
        ):
            for kind in ("B", "D"):
                with self.subTest(p=p, kind=kind):
                    reference = goe_original_density(p, [0.3, 0.7], kind, 0, 1)
                    result = model.spectral_density_result(
                        p, kind, 0, 1, atol=1e-12, rtol=1e-10
                    )
                    self.assertEqual(result.accuracy_status, AccuracyStatus.CONVERGED)
                    self.assertAlmostEqual(
                        result.value, reference, delta=max(2e-12, 2e-10 * abs(reference))
                    )
        self.assertAlmostEqual(
            model.spectral_density(0.2, "B", 0, 1), 0.0862670145818122, delta=2e-13
        )

    def test_goe_near_perfect_individual_d_and_corner_neighborhood(self):
        reference = goe_original_density(4.0, [0.999999], "D", 0, 0)
        result = VWZ(transmissions=[0.999999]).spectral_density_result(
            4, "D", 0, 0, atol=1e-12, rtol=1e-10
        )
        self.assertAlmostEqual(result.value, 0.03820279136618, delta=2e-13)
        self.assertAlmostEqual(result.value, reference, delta=2e-11)
        ideal = VWZ(transmissions=[1.0])
        self.assertEqual(ideal.spectral_density(0, "B", 0, 0), 0.5)
        for p in (1e-12, 1e-8, 1e-4):
            reference = goe_original_density(p, [1.0], "B", 0, 0)
            self.assertAlmostEqual(
                ideal.spectral_density(p, "B", 0, 0), reference, delta=2e-12
            )

    def test_gue_individual_d_and_stable_elastic_combination(self):
        for T in (0.01, 0.99, 0.9999, 0.999999, np.nextafter(1.0, 0.0)):
            model = GUECorrelation(transmissions=[T])
            for t in (0.2, 1.0, 2.0, 10.0):
                with self.subTest(T=T, t=t):
                    result = model.spectral_density_result(
                        t, "D", 0, 0, atol=1e-12, rtol=1e-11
                    )
                    self.assertEqual(result.accuracy_status, AccuracyStatus.CONVERGED)
                    self.assertAlmostEqual(result.value, gue_single_d(t, T), delta=2e-10)
                    elastic = model._density_many(t, (("E", 0, 0),))[0]
                    self.assertAlmostEqual(
                        elastic, gue_single_physical_density(t, T), delta=2e-12
                    )
        # Removing one factor, rather than a whole repeated transmission group.
        repeated = GUECorrelation(transmissions=[0.999999, 0.999999])
        t = 2.0
        x, w = repeated._quadrature
        v = x
        u = t - v
        T = 0.999999
        expected = np.dot(
            w,
            (1 - T * v) / (1 + T * u) * T * T / t * (1 + (2 - T) * u) / (1 + T * u) ** 3,
        )
        self.assertAlmostEqual(
            repeated._density_many(t, (("E", 0, 0),))[0], expected, delta=1e-14
        )

    def test_gue_eq19_complex_transform_absorption_and_both_signs(self):
        for T, eps, gamma in (
            (0.001, 0, 0),
            (0.2, 0.2, 0),
            (0.999999, 0.2, 0.3),
            (1.0, -0.4, 0),
            (0.7, -0.2, 1.0),
        ):
            with self.subTest(T=T, eps=eps, gamma=gamma):
                result = GUECorrelation(transmissions=[T], absorption=gamma).correlation(
                    eps, 0, 0, 0, 0, atol=1e-10, rtol=1e-10
                )
                reference = gue_single_transform(eps, T, gamma)
                self.assertEqual(result.accuracy_status, AccuracyStatus.CONVERGED)
                self.assertLess(abs(result.value - reference), 2e-10)

    def test_unitarity_ideal_channels_and_zero_transmissions(self):
        for cls in (VWZ, GUECorrelation):
            for Ts in (
                [0.0, 0.2, 0.7],
                [0.001, 0.001],
                [0.999999, 0.2],
                [1.0],
                [1.0] * 4,
            ):
                model = cls(transmissions=Ts)
                components = [
                    (a, b, a, b) for a in range(len(Ts)) for b in range(len(Ts))
                ]
                result = model.correlations([0.0], components, atol=1e-9, rtol=1e-9)
                values = result.value[:, 0].reshape(len(Ts), len(Ts))
                np.testing.assert_allclose(values.sum(axis=1), Ts, atol=2e-9, rtol=2e-9)
                self.assertTrue(
                    np.all(result.accuracy_status == AccuracyStatus.CONVERGED)
                )
                if all(T == 1 for T in Ts):
                    M = len(Ts)
                    expected = (
                        np.full((M, M), 1 / M)
                        if cls is GUECorrelation
                        else (1 + np.eye(M)) / (M + 1)
                    )
                    np.testing.assert_allclose(values, expected, atol=2e-9, rtol=2e-9)

    def test_phases_time_scaling_and_scalar_grid_agreement(self):
        Ts = np.array([0.2, 0.7])
        means = np.sqrt(1 - Ts) * np.exp(1j * np.array([0.3, -0.7]))
        for cls, k in ((VWZ, 2), (GUECorrelation, 1)):
            model = cls(transmissions=Ts, mean_s=means, absorption=0.2)
            components = [(0, 0, 1, 1), (1, 1, 0, 0), (0, 1, 0, 1)]
            grid = model.correlations([-0.2, 0, 0.2], components, atol=1e-9, rtol=1e-9)
            self.assertLess(abs(grid.value[0, 2].conjugate() - grid.value[1, 0]), 1e-12)
            self.assertGreater(abs(grid.value[0, 2].conjugate() - grid.value[0, 0]), 1e-4)
            for row, indices in enumerate(components):
                for col, eps in enumerate([-0.2, 0, 0.2]):
                    scalar = model.correlation(eps, *indices, atol=1e-9, rtol=1e-9)
                    self.assertLess(abs(grid.value[row, col] - scalar.value), 1e-12)
                    self.assertEqual(
                        grid.accuracy_status[row, col], scalar.accuracy_status
                    )
            self.assertAlmostEqual(
                model.time_density(0.2, "B", 0, 1),
                k * model.spectral_density(k * 0.2, "B", 0, 1),
                delta=1e-14,
            )
            full = model.full_correlation(0.2, 0, 0, 1, 1)
            self.assertLess(
                abs(
                    full.value
                    - model.correlation(0.2, 0, 0, 1, 1).value
                    - means[0] * means[1].conjugate()
                ),
                1e-12,
            )

    def test_absorption_multiplies_the_density_in_physical_time(self):
        gamma = 0.4
        for cls, k in ((VWZ, 2), (GUECorrelation, 1)):
            plain = cls(transmissions=[0.2, 0.7])
            absorbing = cls(transmissions=[0.2, 0.7], absorption=gamma)
            for kind in ("B", "D"):
                p = 1.5
                expected = plain.spectral_density(p, kind, 0, 1) * math.exp(
                    -gamma * p / k
                )
                self.assertAlmostEqual(
                    absorbing.spectral_density(p, kind, 0, 1), expected, delta=1e-14
                )
                self.assertAlmostEqual(
                    absorbing.time_density(p / k, kind, 0, 1), k * expected, delta=1e-14
                )

    def test_nonzero_goe_reproduction(self):
        result = VWZ(transmissions=[0.2, 0.7]).correlation(
            0.2, 0, 1, 0, 1, atol=1e-10, rtol=1e-10
        )
        # Independently evaluated original-variable Fourier integral; see
        # benchmarks/scattering_independent_transform.json (outer estimate 4.24e-11).
        self.assertLess(
            abs(result.value - (0.049543741077288955 - 0.04118824664168193j)), 1e-10
        )
        self.assertEqual(result.accuracy_status, AccuracyStatus.CONVERGED)

    def test_limits_strict_mode_fixed_mode_and_outer_failure(self):
        for cls in (VWZ, GUECorrelation):
            fixed = cls(transmissions=[0.5, 0.3], inner_mode="fixed").correlation(
                0.2, 0, 0, 0, 0
            )
            self.assertEqual(fixed.accuracy_status, AccuracyStatus.UNVERIFIED)
            self.assertTrue(np.isnan(fixed.inner_error_estimate))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                limited = cls(
                    transmissions=[0.5, 0.3], inner_order=8, max_inner_order=8
                ).correlation(0.2, 0, 0, 0, 0)
            self.assertEqual(limited.accuracy_status, AccuracyStatus.NOT_CONVERGED)
            self.assertTrue(caught)
            self.assertEqual(limited.inner_order_used, 8)
            with self.assertRaises(ScatteringConvergenceError):
                cls(
                    transmissions=[0.5, 0.3],
                    inner_order=8,
                    max_inner_order=8,
                    on_nonconvergence="raise",
                ).correlation(0.2, 0, 0, 0, 0)
            with (
                patch(
                    "rmtpy.scattering.quad", return_value=(1.0, 0.1, {}, "outer failure")
                ),
                warnings.catch_warnings(record=True),
            ):
                bad = cls(transmissions=[0.5, 0.3]).correlation(0.2, 0, 0, 0, 0)
            self.assertEqual(bad.accuracy_status, AccuracyStatus.NOT_CONVERGED)
            self.assertIn("outer failure", bad.messages)
            with self.assertRaises(ValueError):
                cls(transmissions=[0.5, 0.3], max_inner_order=8)

    def test_refinement_estimate_tracks_an_independent_density_error(self):
        T = np.nextafter(1.0, 0.0)
        reference = gue_single_d(2, T)
        records = []
        for order in (8, 16, 32, 64):
            with warnings.catch_warnings(record=True):
                result = GUECorrelation(
                    transmissions=[T], inner_order=order, max_inner_order=max(32, order)
                ).spectral_density_result(2, "D", 0, 0, atol=1e-12, rtol=1e-12)
            records.append((abs(result.value - reference), result))
        self.assertGreater(records[0][0], records[-1][0])
        self.assertEqual(records[0][1].accuracy_status, AccuracyStatus.NOT_CONVERGED)
        # A converged assessment requires the larger work limit here.
        final = GUECorrelation(transmissions=[T]).spectral_density_result(
            2, "D", 0, 0, atol=1e-12, rtol=1e-12
        )
        self.assertEqual(final.accuracy_status, AccuracyStatus.CONVERGED)
        self.assertLess(abs(final.value - reference), 1e-12)
        self.assertGreater(final.inner_evaluations, 0)

    def test_equal_transmissions_reuse_real_kernels_without_reusing_mean_phases(self):
        transmissions = np.array([0.2, 0.2, 0.7, 0.7])
        means = np.sqrt(1 - transmissions) * np.array([1, 1j, -1, -1j])
        for cls in (VWZ, GUECorrelation):
            model = cls(transmissions=transmissions, mean_s=means)
            with patch.object(
                cls, "_transform", autospec=True, return_value=(1 - 2j, 1e-12, ())
            ) as transform:
                result = model.correlations([-0.2, 0.2], [(0, 0, 3, 3), (1, 1, 2, 2)])
            self.assertEqual(transform.call_count, 3)
            kernel = np.array([1 + 2j, 1 - 2j])
            expected = np.array(
                [
                    means[0] * means[3].conjugate() * kernel,
                    means[1] * means[2].conjugate() * kernel,
                ]
            )
            np.testing.assert_allclose(result.value, expected, atol=1e-14, rtol=1e-14)

    def test_ericson_has_no_inner_quadrature(self):
        for beta in (1, 2):
            result = EricsonCorrelation(
                transmissions=[0.2, 0.7], dyson_index=beta
            ).correlations([0, 0.2], [(0, 1, 0, 1), (0, 0, 1, 1)])
            np.testing.assert_array_equal(result.inner_error_estimate, 0.0)
            np.testing.assert_array_equal(result.inner_order_used, 0)
            self.assertTrue(np.all(result.accuracy_status == AccuracyStatus.CONVERGED))
