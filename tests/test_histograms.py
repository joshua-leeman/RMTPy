import tempfile
import unittest
from pathlib import Path
from typing import cast

import numpy as np

from rmtpy import api
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.histograms import (
    Histogram,
    Histogram2D,
    finalized_coefficient_means,
)
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
)
from rmtpy.simulations.resonance_statistics.resonance_coefficients_histogram import (
    ResonanceCoefficientsHistogram,
)
from tests.test_partial_widths_statistics import estimate, width_plan


def accumulate_width_histogram(realization_count: int = 4) -> ComplexEnergyHistogram:
    histogram = ComplexEnergyHistogram(
        file_name="complex_energy_histogram",
        x_support=(0.0, 3.0),
        x_num_bins=3,
        y_support=(0.0, np.log10(16.0)),
        y_num_bins=2,
        y_log_base=10.0,
        unfolding="raw",
    )
    realization_coordinates = (
        (np.array([0.2]), np.array([1.0])),
        (np.array([0.2, 0.3, 0.4, 1.2]), np.array([8.0, 8.0, 8.0, 2.0])),
        (np.empty(0), np.empty(0)),
        (np.array([0.2, 0.3]), np.array([2.0, 8.0])),
    )
    for centers, widths in realization_coordinates[:realization_count]:
        histogram.add_histogram_contribution(x_data=centers, y_data=widths)
    histogram.compute_statistics()
    return histogram


class HistogramTests(unittest.TestCase):
    def test_half_open_bins_count_complete_realizations_including_empty_samples(
        self,
    ) -> None:
        histogram = Histogram(support=(0.0, 1.0), num_bins=2)
        histogram.add_histogram_contribution(np.array([-0.1, 0.0, 0.49, 0.5, 0.99, 1.0]))
        histogram.add_histogram_contribution(np.empty(0))
        np.testing.assert_array_equal(histogram.counts, [2, 2])
        self.assertEqual(histogram.realizs, 2)
        with self.assertRaises(ValueError):
            histogram.add_histogram_contribution(np.array([np.nan]))
        self.assertEqual(histogram.realizs, 2)

    def test_density_normalization_requires_explicit_computation(self) -> None:
        histogram = Histogram(support=(0.0, 2.0), num_bins=2)
        np.testing.assert_array_equal(histogram.histogram, [0, 0])
        histogram.add_histogram_contribution(np.array([0.25, 0.75, 1.5]))
        self.assertFalse(histogram.statistics_computed)
        np.testing.assert_array_equal(histogram.histogram, [0, 0])
        histogram.compute_statistics()
        self.assertAlmostEqual(
            float(np.sum(histogram.histogram * np.diff(histogram.bins))), 1
        )
        histogram.add_histogram_contribution(np.array([1.5]))
        self.assertFalse(histogram.statistics_computed)
        np.testing.assert_array_equal(histogram.histogram, [0, 0])
        histogram.compute_statistics()
        np.testing.assert_allclose(histogram.histogram, [0.5, 0.5])

    def test_logarithmic_grids_and_raw_counts_are_validated(self) -> None:
        histogram = Histogram(support=(-1.0, 1.0), log_base=10.0, num_bins=2)
        np.testing.assert_allclose(histogram.bins, [0.1, 1.0, 10.0])
        for counts in (np.array([1, -1]), np.array([1.0, 2.0]), np.array([1])):
            with self.assertRaises(ValueError):
                _ = Histogram(support=(0.0, 1.0), num_bins=2, counts=counts)

    def test_two_dimensional_density_probability_and_conditional_curves(self) -> None:
        for cls in (Histogram2D, ComplexEnergyHistogram):
            histogram = cls(
                x_support=(0.0, 1.0), y_support=(0.0, 1.0), x_num_bins=2, y_num_bins=2
            )
            np.testing.assert_array_equal(histogram.histogram, np.zeros((2, 2)))
            self.assertTrue(
                np.all(np.isnan(histogram.conditional_average_vertical_values))
            )
            histogram.add_histogram_contribution(
                x_data=np.array([0.1, 0.1, 0.6, 1.0]),
                y_data=np.array([0.2, 0.8, 0.8, 1.0]),
            )
            np.testing.assert_array_equal(histogram.counts, [[1, 1], [0, 1]])
            histogram.compute_statistics()
            mass = (
                np.sum(histogram.histogram)
                if cls is ComplexEnergyHistogram
                else np.sum(
                    histogram.histogram
                    * np.outer(np.diff(histogram.x_bins), np.diff(histogram.y_bins))
                )
            )
            self.assertAlmostEqual(float(mass), 1)
            np.testing.assert_allclose(
                histogram.conditional_average_vertical_values, [0.5, 0.75]
            )
            self.assertTrue(
                np.all(
                    np.isnan(histogram.conditional_average_vertical_values_standard_error)
                )
            )

    def test_mean_scaled_widths_keep_counting_on_raw_bins_after_finalization(
        self,
    ) -> None:
        values = [0.2, 0.5, 1.0, 2.0]
        from unittest.mock import patch

        from rmtpy.families import widths

        plan = width_plan(3 * np.eye(4, 2))
        settings = dict(state=0, channel=0, edges=np.geomspace(1.0e-5, 100, 61))
        with tempfile.TemporaryDirectory() as root:
            pieces = []
            for index, value in enumerate(values, 1):
                with patch.object(
                    widths,
                    "intensities",
                    return_value=np.full(plan.intensity_shape, value),
                ):
                    pieces.append(
                        api.save(api.sample(plan, indices=[index], workers=1), store=root)
                    )
                incremental = estimate(api.save(api.pool(pieces), store=root), **settings)
                self.assertAlmostEqual(
                    incremental.values["mean"][0], np.mean(values[:index])
                )
            with patch.object(
                widths,
                "intensities",
                side_effect=[np.full(plan.intensity_shape, x) for x in values],
            ):
                uninterrupted = estimate(
                    api.save(
                        api.sample(plan, indices=range(1, 5), workers=1), store=root
                    ),
                    **settings,
                )
            for name, array in incremental.payload.items():
                np.testing.assert_array_equal(array, uninterrupted.payload[name])
            self.assertAlmostEqual(incremental.values["mean"][0], np.mean(values))


class CoefficientTests(unittest.TestCase):
    def test_coefficient_means_include_tails_and_reset_after_contributions(self) -> None:
        histogram = ResonanceCoefficientsHistogram.create(degree=2, dimension=16)
        self.assertIsNone(histogram.average_coefficient)
        samples = np.array([-10.0, 0.123, 0.456, 20.0])
        histogram.add_histogram_contribution(samples)
        self.assertEqual(histogram.sample_count, 4)
        self.assertEqual((histogram.underflow, histogram.overflow), (1, 1))
        self.assertIsNone(histogram.average_coefficient)
        histogram.compute_statistics()
        assert histogram.average_coefficient is not None
        self.assertAlmostEqual(histogram.average_coefficient, float(np.mean(samples)))
        histogram.compute_statistics()
        histogram.add_histogram_contribution(np.array([0.01]))
        self.assertIsNone(histogram.average_coefficient)
        histogram.compute_statistics()
        assert histogram.average_coefficient is not None
        self.assertAlmostEqual(
            histogram.average_coefficient, float(np.mean(np.append(samples, 0.01)))
        )

    def test_unequal_contributions_merge_exact_sums_and_round_trip(self) -> None:
        first = ResonanceCoefficientsHistogram.create(degree=1, dimension=16)
        second = ResonanceCoefficientsHistogram.create(degree=1, dimension=16)
        combined = ResonanceCoefficientsHistogram.create(degree=1, dimension=16)
        first.add_histogram_contribution(np.array([-10.0]))
        second.add_histogram_contribution(np.array([0.1, 0.2, 20.0]))
        first.compute_statistics()
        second.compute_statistics()
        combined.add_data_contribution(first)
        combined.add_data_contribution(second)
        self.assertIsNone(combined.average_coefficient)
        combined.compute_statistics()
        self.assertEqual(combined.sample_count, 4)
        assert combined.average_coefficient is not None
        self.assertAlmostEqual(combined.average_coefficient, 10.3 / 4)
        with tempfile.TemporaryDirectory() as root:
            combined.save(directory=root)
            loaded = Data.load(Path(root) / combined.to_path)
            self.assertIsInstance(loaded, ResonanceCoefficientsHistogram)
            assert isinstance(loaded, ResonanceCoefficientsHistogram)
            self.assertEqual(loaded.sample_sum, combined.sample_sum)
            self.assertEqual(loaded.sample_count, 4)
            self.assertEqual(loaded.average_coefficient, combined.average_coefficient)

    def test_means_cover_all_degrees_and_reject_incomplete_results(self) -> None:
        first = ResonanceCoefficientsHistogram.create(degree=1, dimension=4)
        second = ResonanceCoefficientsHistogram.create(degree=2, dimension=4)
        self.assertIsNone(finalized_coefficient_means((first, second), max_degree=2))
        first.add_histogram_contribution(np.array([0.12]))
        second.add_histogram_contribution(np.array([-0.34]))
        first.compute_statistics()
        second.compute_statistics()
        means = finalized_coefficient_means((second, first), max_degree=2)
        assert means is not None
        np.testing.assert_allclose(means, [1.0, 0.12, -0.34])
        for results in ((first,), (first, first)):
            with self.assertRaises(ValueError):
                _ = finalized_coefficient_means(results, max_degree=2)


class ConditionalWidthTests(unittest.TestCase):
    def test_malformed_contribution_is_rejected_before_accumulation(self) -> None:
        histogram = accumulate_width_histogram()
        contribution = accumulate_width_histogram(1)
        counts = histogram.counts.copy()
        mean = histogram.realiz_feature_mean.copy()
        products = histogram.realiz_cross_products.copy()
        object.__setattr__(contribution, "realiz_cross_products", np.zeros((1, 3)))

        with self.assertRaises(ValueError):
            histogram.add_data_contribution(contribution)

        self.assertEqual(histogram.realizs, 4)
        self.assertTrue(histogram.statistics_computed)
        np.testing.assert_array_equal(histogram.counts, counts)
        np.testing.assert_array_equal(histogram.realiz_feature_mean, mean)
        np.testing.assert_array_equal(histogram.realiz_cross_products, products)

    def test_pooled_widths_use_realization_counts_and_existing_histogram_target(
        self,
    ) -> None:
        histogram = accumulate_width_histogram()
        representative_sums = np.array([2.0, 24.0, 0.0, 10.0])
        realization_counts = np.array([1.0, 3.0, 0.0, 2.0])
        pooled_average = cast(float, representative_sums.sum()) / cast(
            float, realization_counts.sum()
        )
        direct_error = cast(
            float,
            np.sqrt(
                4
                / 3
                * cast(
                    float,
                    np.sum(
                        (representative_sums - pooled_average * realization_counts) ** 2
                    ),
                )
            )
            / cast(float, realization_counts.sum()),
        )
        self.assertAlmostEqual(
            cast(float, histogram.conditional_average_vertical_values[0]), pooled_average
        )
        self.assertAlmostEqual(
            cast(float, histogram.conditional_average_vertical_values_standard_error[0]),
            direct_error,
        )
        self.assertNotAlmostEqual(
            pooled_average,
            float(
                np.mean(
                    representative_sums[realization_counts > 0]
                    / realization_counts[realization_counts > 0]
                )
            ),
        )
        np.testing.assert_array_equal(histogram.selected_observation_counts, [6, 1, 0])
        np.testing.assert_array_equal(histogram.occupied_realiz_counts, [3, 1, 0])
        np.testing.assert_array_equal(
            np.isfinite(histogram.conditional_average_vertical_values_standard_error),
            [True, False, False],
        )
        self.assertTrue(
            np.isnan(cast(float, histogram.conditional_average_vertical_values[2]))
        )
        np.testing.assert_array_equal(
            cast(
                np.ndarray,
                histogram.conditional_average_vertical_values_standard_error[1:],
            ),
            [np.nan, np.nan],
        )
        original_curve = cast(
            float,
            histogram.counts[0]
            @ np.array([2.0, 8.0])
            / cast(float, cast(np.ndarray, histogram.counts[0]).sum()),
        )
        self.assertAlmostEqual(
            cast(float, histogram.conditional_average_vertical_values[0]), original_curve
        )
        first = accumulate_width_histogram(1)
        remaining = accumulate_width_histogram(0)
        remaining.add_histogram_contribution(
            x_data=np.array([0.2, 0.3, 0.4, 1.2]), y_data=np.array([8.0, 8.0, 8.0, 2.0])
        )
        remaining.add_histogram_contribution(x_data=np.empty(0), y_data=np.empty(0))
        remaining.add_histogram_contribution(
            x_data=np.array([0.2, 0.3]), y_data=np.array([2.0, 8.0])
        )
        first.add_data_contribution(remaining)
        first.compute_statistics()
        np.testing.assert_allclose(
            first.conditional_average_vertical_values_standard_error,
            histogram.conditional_average_vertical_values_standard_error,
        )

    def test_histogram_selection_and_no_realization_support(self) -> None:
        histogram = accumulate_width_histogram(0)
        histogram.add_histogram_contribution(
            x_data=np.array([0.0, 1.0, 3.0, -1.0, 0.2]),
            y_data=np.array([1.0, 4.0, 2.0, 2.0, histogram.y_bins[-1]]),
        )
        histogram.compute_statistics()
        np.testing.assert_array_equal(histogram.selected_observation_counts, [1, 1, 0])
        np.testing.assert_array_equal(
            histogram.conditional_average_vertical_values, [2.0, 8.0, np.nan]
        )
        self.assertFalse(
            np.any(
                np.isfinite(histogram.conditional_average_vertical_values_standard_error)
            )
        )
        for realization_count in (0, 1):
            self.assertTrue(
                np.all(
                    np.isnan(
                        accumulate_width_histogram(
                            realization_count
                        ).conditional_average_vertical_values_standard_error
                    )
                )
            )
