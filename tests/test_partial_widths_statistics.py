import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.partial_widths_statistics import PartialWidthsStatisticsSimulation
from rmtpy.simulations.partial_widths_statistics.partial_width_histogram import (
    PartialWidthHistogram,
)
from rmtpy.simulations.partial_widths_statistics.total_width_histogram import (
    TotalWidthHistogram,
)
from tests.support import (
    build_compound,
    histogram_counts,
)

type SelectedWidthHistogram = PartialWidthHistogram | TotalWidthHistogram


def selected_width_histograms(
    simulation: PartialWidthsStatisticsSimulation,
) -> tuple[SelectedWidthHistogram, ...]:
    return cast(tuple[SelectedWidthHistogram, ...], tuple(simulation))


class WidthRoutingTests(unittest.TestCase):
    def test_partial_and_total_widths_are_accumulated_and_finalized(self) -> None:
        simulation = PartialWidthsStatisticsSimulation(
            compound=build_compound(),
            width_indices=((0, 0), (1, 0), (1, 1), (0,), (1,)),
            realizs=2,
        )
        initial_bins = tuple(
            histogram.bins.copy() for histogram in selected_width_histograms(simulation)
        )
        samples = (
            np.array([[2.0, 4.0], [6.0, 8.0]]),
            np.array([[4.0, 8.0], [12.0, 16.0]]),
        )
        with patch.object(
            CompoundEnsemble, "partial_widths_stream", return_value=iter(samples)
        ):
            returned = simulation.execute()
        self.assertIsNone(returned)
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        raw_values = ((2.0, 4.0), (6.0, 12.0), (8.0, 16.0), (6.0, 12.0), (14.0, 28.0))
        expected_means = (3.0, 9.0, 12.0, 9.0, 21.0)
        for histogram, bins, values, expected_mean in zip(
            selected_width_histograms(simulation),
            initial_bins,
            raw_values,
            expected_means,
            strict=True,
        ):
            expected_counts = histogram_counts(
                (np.asarray(values, dtype=np.float64),), bins=bins
            )
            np.testing.assert_array_equal(histogram.counts, expected_counts)
            np.testing.assert_allclose(histogram.bins, bins / expected_mean)
            np.testing.assert_allclose(
                histogram.histogram,
                expected_counts / (np.sum(expected_counts) * np.diff(histogram.bins)),
            )
            self.assertEqual(histogram.realizs, 2)
            self.assertEqual(histogram.average_width, expected_mean)

    def test_invalid_average_width_is_terminal_and_does_not_rescale_bins(self) -> None:
        for invalid_width in (0.0, np.nan, np.inf):
            with self.subTest(invalid_width=invalid_width):
                simulation = PartialWidthsStatisticsSimulation(
                    compound=build_compound(), width_indices=((0, 0), (0,)), realizs=1
                )
                initial_bins = tuple(
                    histogram.bins.copy()
                    for histogram in selected_width_histograms(simulation)
                )
                sample = np.full((2, 2), invalid_width)
                with (
                    patch.object(
                        CompoundEnsemble,
                        "partial_widths_stream",
                        return_value=iter((sample,)),
                    ),
                    self.assertRaises(ValueError),
                ):
                    simulation.execute()
                self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
                for histogram, bins in zip(
                    selected_width_histograms(simulation), initial_bins, strict=True
                ):
                    np.testing.assert_array_equal(histogram.bins, bins)
                with self.assertRaises(RuntimeError):
                    simulation.execute()
                with self.assertRaises(RuntimeError):
                    _ = simulation.save()
                with self.assertRaises(RuntimeError):
                    simulation.plot(Path("unused"))
