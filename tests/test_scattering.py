import cmath
import unittest
import warnings
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np
from scipy.integrate import quad

from rmtpy.scattering import (
    VWZ,
    AccuracyStatus,
    CorrelationResult,
    GUECorrelation,
    Kernel,
    QuadratureOutput,
    _BatchDensityCache,
)


class VWZTests(unittest.TestCase):
    def test_legacy_curve_scale_and_explicit_order(self) -> None:
        model = VWZ(transmissions=[0.2, 0.5, 0.8])
        zero = model.correlation(0, 0, 1, 0, 1)
        finite = model.correlation(1, 0, 1, 0, 1)
        # Historical order-64 output had an inner discretization bias.
        # Independent accuracy checks live in test_scattering_numerics.
        self.assertAlmostEqual(zero.value.real, 0.0548319048825453, delta=5e-9)
        self.assertAlmostEqual(finite.value.real, 0.0048006626185251, delta=5e-9)
        self.assertAlmostEqual(finite.value.imag, -0.0141025353800700, delta=5e-9)
        self.assertEqual(finite.inner_order, 64)
        self.assertFalse(finite.messages)
        fine = VWZ(transmissions=model.transmissions, inner_order=64).correlation(
            1, 0, 1, 0, 1
        )
        self.assertEqual(fine.value, finite.value)
        model.clear_cache()
        self.assertEqual(model.correlation(1, 0, 1, 0, 1).value, finite.value)

    def test_lossless_unitarity_and_ideal_channels(self) -> None:
        model = VWZ(transmissions=[0.2, 0.5, 0.8])
        for a, transmission in enumerate(model.transmissions):
            row = sum(model.correlation(0, a, b, a, b).value for b in range(3))
            self.assertAlmostEqual(row.real, float(transmission), delta=3e-7)
            self.assertEqual(row.imag, 0)

        for channels in (1, 4):
            ideal = VWZ(transmissions=np.ones(channels))
            self.assertAlmostEqual(
                ideal.correlation(0, 0, 0, 0, 0).value.real,
                2 / (channels + 1),
                delta=3e-7,
            )
            if channels > 1:
                self.assertAlmostEqual(
                    ideal.correlation(0, 0, 1, 0, 1).value.real,
                    1 / (channels + 1),
                    delta=3e-7,
                )

        weak = VWZ(transmissions=[0.001])
        self.assertAlmostEqual(
            weak.correlation(0, 0, 0, 0, 0).value.real, 0.001, delta=2e-9
        )

    def test_phases_reciprocity_and_disconnected_part(self) -> None:
        transmissions = np.array([0.2, 0.5, 0.8])
        means = np.sqrt(1 - transmissions) * np.exp(1j * np.array([0.3, -0.7, 1.1]))
        model = VWZ(transmissions=transmissions, mean_s=means)
        forward = model.correlation(0.4, 0, 0, 1, 1)
        reverse = model.correlation(-0.4, 1, 1, 0, 0)
        self.assertAlmostEqual(
            abs(reverse.value - forward.value.conjugate()), 0, places=13
        )
        same_indices = model.correlation(-0.4, 0, 0, 1, 1)
        self.assertGreater(abs(same_indices.value - forward.value.conjugate()), 1e-4)
        auto = model.correlation(0.4, 0, 1, 0, 1)
        self.assertEqual(auto.value, model.correlation(0.4, 0, 1, 1, 0).value)
        full = model.full_correlation(0.4, 0, 0, 1, 1)
        np.testing.assert_allclose(
            full.value - forward.value, cmath.sqrt(0.4) * cmath.exp(1j)
        )

    def test_closed_channels_forbidden_entries_and_density_endpoints(self) -> None:
        closed = VWZ(transmissions=[0, 0])
        self.assertEqual(closed.correlation(0, 0, 0, 0, 0).value, 0j)
        self.assertEqual(closed.spectral_density(0, "B", 0, 1), 0)
        model = VWZ(transmissions=[0.2, 0.5, 1])
        self.assertEqual(model.correlation(1, 0, 1, 2, 2).value, 0j)
        self.assertEqual(model.spectral_density(0, "D", 0, 1), 0)
        self.assertGreater(model.spectral_density(0, "B", 0, 1), 0)
        self.assertEqual(
            model.time_density(0.3, "B", 0, 1), 2 * model.spectral_density(0.6, "B", 0, 1)
        )
        with self.assertRaises(ValueError):
            _ = model.spectral_density(1, "D", 0, 2)

        zero = model.correlation(0, 0, 1, 0, 1)
        tiny = model.correlation(1e-8, 0, 1, 0, 1)
        self.assertLess(abs(tiny.value - zero.value), 1e-7)

    def test_grouping_validation_ownership_and_cache_isolation(self) -> None:
        transmissions = np.array([0.2, 0.2, 0.2])
        model = VWZ(transmissions=transmissions, inner_order=16)
        transmissions[:] = 0.9
        np.testing.assert_array_equal(model.transmissions, 0.2)
        self.assertFalse(model.transmissions.flags.writeable)
        self.assertFalse(model.mean_s.flags.writeable)
        with self.assertRaises(attrs.exceptions.FrozenInstanceError):
            field_name = "inner_order"
            setattr(model, field_name, 8)
        other = VWZ(transmissions=[0.2], inner_order=16)
        _ = model.spectral_density(1, "B", 0, 1)
        _ = other.spectral_density(1, "B", 0, 0)
        model.clear_cache()
        with patch.object(
            VWZ, "_density", side_effect=AssertionError("Cache was cleared")
        ):
            self.assertGreater(other.spectral_density(1, "B", 0, 0), 0)

        for values in ([], [-0.1], [1.1], [np.nan], [[0.2]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                _ = VWZ(transmissions=np.asarray(values, dtype=float))
        with self.assertRaises(ValueError):
            _ = VWZ(transmissions=[0.5], mean_s=np.array([1j]))
        for order in (7, 8.5, True):
            with self.assertRaises((TypeError, ValueError)):
                _ = VWZ(transmissions=[0.5], inner_order=cast(int, order))
        with self.assertRaises(IndexError):
            _ = model.correlation(0, 0, 1, 0, 3)
        with self.assertRaises(ValueError):
            _ = model.correlation(np.nan, 0, 1, 0, 1)
        with self.assertRaises(ValueError):
            _ = model.correlation(0, 0, 1, 0, 1, atol=0)
        with self.assertRaises(ValueError):
            _ = model.correlation(0, 0, 1, 0, 1, cycles=2)

    def test_convergence_messages_are_retained_and_warn(self) -> None:
        model = VWZ(transmissions=[0.5], inner_order=8, inner_mode="fixed")
        output: QuadratureOutput = (1.0, 0.1, {}, "integration did not converge")
        with (
            patch("rmtpy.scattering.quad", return_value=output),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = model.correlation(1, 0, 0, 0, 0)
        self.assertEqual(result.messages, ("integration did not converge",))
        self.assertEqual(len(caught), 1)
        self.assertGreater(result.outer_error, 0)


class GUECorrelationTests(unittest.TestCase):
    def test_supplied_reference_values_and_explicit_order(self) -> None:
        model = GUECorrelation(transmissions=[0.2, 0.5, 0.8])
        for epsilon, expected in (
            (0, 0.06288708279508157 + 0j),
            (0.4, 0.019447367306610903 - 0.028432494174205535j),
            (1, 0.0035832516364996646 - 0.015165727436527374j),
        ):
            result = model.correlation(epsilon, 0, 1, 0, 1)
            self.assertAlmostEqual(abs(result.value - expected), 0, delta=2e-10)
            self.assertEqual(result.inner_order, 64)
            self.assertFalse(result.messages)

        fine = GUECorrelation(transmissions=[0.2, 0.5, 0.8], inner_order=64)
        self.assertEqual(
            model.correlation(1, 0, 1, 0, 1).value,
            fine.correlation(1, 0, 1, 0, 1).value,
        )
        model.clear_cache()
        self.assertEqual(model.correlation(1, 0, 1, 0, 1).value, result.value)

    def test_unitarity_and_ideal_variances(self) -> None:
        for transmissions in ([0.2, 0.5, 0.8], [0.01, 0.2, 1.0]):
            model = GUECorrelation(transmissions=transmissions)
            for a, transmission in enumerate(transmissions):
                row = sum(model.correlation(0, a, b, a, b).value for b in range(3))
                self.assertAlmostEqual(row.real, transmission, delta=1e-8)
                self.assertEqual(row.imag, 0)

        for channels in (1, 2, 4):
            model = GUECorrelation(transmissions=np.ones(channels))
            for b in range(min(channels, 2)):
                self.assertAlmostEqual(
                    model.correlation(0, 0, b, 0, b).value.real, 1 / channels, delta=1e-9
                )

    def test_reciprocal_zero_phases_and_closed_channels(self) -> None:
        transmissions = np.array([0.2, 0.5, 0.8])
        means = np.sqrt(1 - transmissions) * np.exp(1j * np.array([0.3, -0.7, 1.1]))
        model = GUECorrelation(transmissions=transmissions, mean_s=means)
        self.assertEqual(model.correlation(0.4, 0, 1, 1, 0).value, 0j)
        forward = model.correlation(0.4, 0, 0, 1, 1)
        reverse = model.correlation(-0.4, 1, 1, 0, 0)
        self.assertAlmostEqual(
            abs(forward.value.conjugate() - reverse.value), 0, places=13
        )
        full = model.full_correlation(0.4, 0, 0, 1, 1)
        np.testing.assert_allclose(
            full.value - forward.value, cmath.sqrt(0.4) * cmath.exp(1j)
        )
        closed = GUECorrelation(transmissions=[0, 0.5])
        self.assertEqual(closed.correlation(0, 0, 1, 0, 1).value, 0j)
        self.assertEqual(closed.spectral_density(0, "B", 0, 1), 0)
        all_closed = GUECorrelation(transmissions=[0])
        self.assertEqual(all_closed.correlation(0, 0, 0, 0, 0).value, 0j)

    def test_densities_and_near_zero_frequency(self) -> None:
        model = GUECorrelation(transmissions=[0.2, 0.5, 0.8])
        self.assertEqual(model.spectral_density(0, "D", 0, 1), 0)
        self.assertAlmostEqual(model.spectral_density(0, "B", 0, 1), 0.1, places=14)
        self.assertEqual(
            model.time_density(0.3, "B", 0, 1), model.spectral_density(0.3, "B", 0, 1)
        )
        zero = model.correlation(0, 0, 1, 0, 1).value
        tiny = model.correlation(1e-8, 0, 1, 0, 1).value
        self.assertLess(abs(zero - tiny), 1e-7)

    def test_independent_single_channel_formula(self) -> None:
        for transmission, epsilon in ((0.001, 0.0), (0.2, 0.0), (0.2, 0.4), (1.0, 0.4)):
            # FSS Eq. (19) integrates the compact coordinate analytically.
            def density(t: float, transmission: float = transmission) -> float:
                if t == 0:
                    return transmission**2
                width = min(t, 1.0)
                lower, upper = 1 + transmission * (t - width), 1 + transmission * t
                return (
                    transmission
                    * (width / t)
                    / lower
                    / upper
                    * ((2 - transmission) + (transmission - 1) * (1 / lower + 1 / upper))
                )

            if epsilon == 0:
                scale = 1 / transmission
                expected = complex(
                    quad(density, 0, 1, epsabs=1e-11)[0]
                    + quad(
                        lambda x, scale=scale: scale * density(1 + scale * x),
                        0,
                        np.inf,
                        epsabs=1e-11,
                    )[0]
                )
            else:
                integrals: list[float] = []
                for weight in ("cos", "sin"):
                    value = quad(
                        density,
                        0,
                        1,
                        weight=weight,
                        wvar=2 * np.pi * epsilon,
                        epsabs=1e-11,
                    )[0]
                    value += quad(
                        density,
                        1,
                        np.inf,
                        weight=weight,
                        wvar=2 * np.pi * epsilon,
                        epsabs=1e-11,
                    )[0]
                    integrals.append(value)
                expected = complex(integrals[0], -integrals[1])
            result = GUECorrelation(transmissions=[transmission]).correlation(
                epsilon, 0, 0, 0, 0
            )
            self.assertAlmostEqual(abs(result.value - expected), 0, delta=2e-9)


class CorrelationBatchTests(unittest.TestCase):
    def test_pair_chunks_and_density_cache_eviction(self):
        transmissions = np.linspace(0.1, 0.9, 7)
        requests: tuple[tuple[Kernel, int, int], ...] = tuple(
            (kind, i, j) for kind in ("B", "D") for i in range(7) for j in range(i, 7)
        )
        for cls in (VWZ, GUECorrelation):
            model = cls(transmissions=transmissions, inner_order=32)
            for p in (0.0, 1.0, 3.0, 16.0):
                expected = np.array([model._density(p, *request) for request in requests])
                np.testing.assert_allclose(
                    model._density_many(p, requests), expected, atol=4e-15, rtol=2e-12
                )
            entry_bytes = _BatchDensityCache._entry_bytes(0.0, np.zeros(2))
            with patch.object(_BatchDensityCache, "max_bytes", 2 * entry_bytes):
                cache = _BatchDensityCache(model, (("B", 0, 1), ("D", 0, 1)))
                for p in (0.0, 1.0, 3.0, 16.0, 0.0):
                    self.assertAlmostEqual(
                        cache(p, "B", 0, 1), model._density(p, "B", 0, 1)
                    )
                    self.assertLessEqual(cache.nbytes, 2 * entry_bytes)
                    self.assertLessEqual(len(cache.values), 2)

    def test_density_cache_retains_more_than_8192_points_within_budget(self):
        model = GUECorrelation(transmissions=[0.2, 0.5], inner_order=8)
        with patch.object(
            GUECorrelation,
            "_density_many",
            side_effect=lambda p, requests: np.full(len(requests), p),
        ) as density:
            cache = _BatchDensityCache(model, (("B", 0, 1),))
            for p in range(8300):
                self.assertEqual(cache(float(p), "B", 0, 1), p)
            self.assertEqual(cache(0.0, "B", 0, 1), 0)
            self.assertEqual(density.call_count, 8300)
            self.assertEqual(len(cache.values), 8300)
            self.assertLessEqual(cache.nbytes, cache.max_bytes)

    def test_tiny_density_budget_recomputes_evicted_values_correctly(self):
        model = GUECorrelation(transmissions=[0.2, 0.5], inner_order=8)
        entry_bytes = _BatchDensityCache._entry_bytes(0.0, np.zeros(1))
        for budget in (0, entry_bytes - 1, 2 * entry_bytes):
            with (
                self.subTest(budget=budget),
                patch.object(_BatchDensityCache, "max_bytes", budget),
                patch.object(
                    GUECorrelation,
                    "_density_many",
                    side_effect=lambda p, _requests: np.array([p + 1]),
                ) as density,
            ):
                cache = _BatchDensityCache(model, (("B", 0, 1),))
                for p in (0.0, 1.0, 2.0, 0.0, 1.0):
                    self.assertEqual(cache(p, "B", 0, 1), p + 1)
                    self.assertLessEqual(cache.nbytes, budget)
                self.assertEqual(density.call_count, 5)

    def test_components_share_densities_before_advancing_frequency(self):
        model = GUECorrelation(
            transmissions=[0.2, 0.5], inner_order=8, inner_mode="fixed"
        )
        components = ((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1))

        def correlation(epsilon, *indices, **_options):
            cache = model._batch_density
            assert cache is not None
            value = cache(epsilon, "E", 0, 0)
            return CorrelationResult(
                value=complex(value),
                outer_error=0.01,
                inner_order=8,
                messages=(str(indices),),
            )

        with (
            patch.object(_BatchDensityCache, "max_bytes", 512),
            patch.object(
                GUECorrelation,
                "_density_many",
                side_effect=lambda p, requests: np.full(len(requests), p),
            ) as density,
            patch.object(GUECorrelation, "correlation", side_effect=correlation),
        ):
            result = model.correlations(range(10), components)
        self.assertEqual(density.call_count, 10)
        np.testing.assert_array_equal(result.value, np.tile(np.arange(10), (3, 1)))
        for row, indices in zip(result.messages, components, strict=True):
            self.assertEqual(row, ((str(indices),),) * 10)
        self.assertIsNone(model._batch_density)
        self.assertIsNone(model._transform_cache)

    def test_batch_matches_scalar_with_phases_signs_and_explicit_orders(self):
        transmissions = np.array([0.2, 0.5, 0.8])
        means = np.sqrt(1 - transmissions) * np.exp(1j * np.array([0.3, -0.7, 1.1]))
        components = ((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 0, 0))
        grid = np.array([-1.0, 0.0, 1.0])
        for cls in (VWZ, GUECorrelation):
            for order in (8, 16):
                model = cls(transmissions=transmissions, mean_s=means, inner_order=order)
                batch = model.correlations(grid, components)
                control = cls(
                    transmissions=transmissions, mean_s=means, inner_order=order
                )
                for i, indices in enumerate(components):
                    for j, epsilon in enumerate(grid):
                        scalar = control.correlation(epsilon, *indices)
                        self.assertAlmostEqual(
                            abs(batch.value[i, j] - scalar.value), 0, places=12
                        )
                        self.assertAlmostEqual(
                            batch.outer_error[i, j], scalar.outer_error, places=12
                        )
                        self.assertEqual(batch.messages[i][j], scalar.messages)
                self.assertIsNone(model._batch_density)
                self.assertIsNone(model._transform_cache)
                self.assertEqual(batch.inner_order, order)

    def test_identical_signed_kernels_are_integrated_once(self):
        model = VWZ(transmissions=[0.2, 0.5], inner_order=8)
        with patch.object(
            VWZ, "_transform", autospec=True, return_value=(1 - 2j, 1e-12, ())
        ) as transform:
            result = model.correlations([-1, 1], ((0, 1, 0, 1), (0, 1, 1, 0)))
        self.assertEqual(transform.call_count, 3)  # once per refinement order
        np.testing.assert_array_equal(result.value, [[1 + 2j, 1 - 2j], [1 + 2j, 1 - 2j]])

    def test_grid_diagnostics_closed_channels_validation_and_cache_release(self):
        for cls in (VWZ, GUECorrelation):
            model = cls(transmissions=[0, 0], inner_order=8)
            result = model.correlations([-1, 0, 1], ((0, 0, 0, 0),))
            np.testing.assert_array_equal(result.value, 0)
            model = cls(transmissions=[1, 1], inner_order=32)
            ideal = model.correlations([0], ((0, 1, 0, 1),))
            self.assertAlmostEqual(
                ideal.value[0, 0].real, 1 / (3 if cls is VWZ else 2), delta=1e-6
            )
            for grid, components in (
                ([], ((0, 0, 0, 0),)),
                ([np.nan], ((0, 0, 0, 0),)),
                ([0], ()),
                ([0], ((0, 0, 0, 2),)),
            ):
                with self.assertRaises((ValueError, IndexError)):
                    model.correlations(grid, components)
            with (
                patch(
                    "rmtpy.scattering.quad",
                    return_value=(1.0, 0.1, {}, "did not converge"),
                ),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                diagnostic = model.correlations([-1, 1], ((0, 1, 0, 1),))
            self.assertTrue(caught)
            self.assertIn("did not converge", diagnostic.messages[0][0])
            self.assertTrue(
                np.all(diagnostic.accuracy_status == AccuracyStatus.NOT_CONVERGED)
            )
            with (
                patch.object(cls, "correlation", side_effect=RuntimeError("test")),
                self.assertRaises(RuntimeError),
            ):
                model.correlations([0], ((0, 0, 0, 0),))
            self.assertIsNone(model._batch_density)
            self.assertIsNone(model._transform_cache)
