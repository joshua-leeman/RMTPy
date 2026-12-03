import unittest
from typing import SupportsIndex, cast

import numpy as np

from rmtpy.grids import compute_bin_centers, refine_energy_grid_near_zero


class FocusedEnergyGridTests(unittest.TestCase):
    def test_default_grid_preserves_samples_and_resolves_zero(self) -> None:
        original = np.linspace(-4, 4, 51)
        before = original.copy()
        refined = refine_energy_grid_near_zero(original)
        self.assertEqual(len(refined), 151)
        self.assertEqual(np.count_nonzero(np.abs(refined) <= 0.05), 57)
        self.assertEqual(np.count_nonzero(refined == 0), 1)
        self.assertFalse(np.signbit(refined[refined == 0][0]))
        np.testing.assert_allclose(refined, -refined[::-1], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(refined[np.searchsorted(refined, original)], before)
        np.testing.assert_array_equal(original, before)
        np.testing.assert_array_equal(refined[[0, -1]], original[[0, -1]])
        self.assertTrue(np.all(np.diff(refined) > 0))
        self.assertLess(refined[refined > 0][0], 0.0006)
        self.assertEqual(refined.dtype, np.dtype(np.float64))
        self.assertFalse(refined.flags.writeable)
        with self.assertRaises(ValueError):
            refined[0] = -5
        original[0] = -5
        self.assertEqual(refined[0], -4)

    def test_custom_controls_clip_additions_to_existing_bounds(self) -> None:
        for original in (
            np.array([-0.2, 0.04, 1.4]),
            np.array([0.0, 0.2]),
            np.array([-0.2, -0.0]),
        ):
            with self.subTest(original=original):
                refined = refine_energy_grid_near_zero(
                    original, half_width=0.5, scale=0.1, num_points=np.int64(11)
                )
                np.testing.assert_array_equal(
                    refined[np.searchsorted(refined, original)], original
                )
                np.testing.assert_array_equal(refined[[0, -1]], original[[0, -1]])
                self.assertEqual(np.count_nonzero(refined == 0), 1)
                self.assertTrue(np.all(np.diff(refined) > 0))
        original = np.array([-1.0, 1.0])
        coarse = refine_energy_grid_near_zero(original, scale=0.1, num_points=11)
        narrow = refine_energy_grid_near_zero(original, scale=0.001, num_points=11)
        self.assertLess(narrow[narrow > 0][0], coarse[coarse > 0][0])
        np.testing.assert_array_equal(
            refine_energy_grid_near_zero(original, half_width=0.25, num_points=3),
            [-1, -0.25, 0, 0.25, 1],
        )

    def test_invalid_grids_and_refinement_settings_are_rejected(self) -> None:
        for grid in (
            np.array([0.0]),
            np.array([[0.0, 1.0]]),
            np.array([-1.0, np.nan, 1.0]),
            np.array([-1.0, np.inf]),
            np.array([0.0, 0.0]),
            np.array([1.0, -1.0]),
            np.array([0.1, 1.0]),
            np.array([-1.0, -0.1]),
        ):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                refine_energy_grid_near_zero(grid)
        original = np.array([-1.0, 1.0])
        for name in ("half_width", "scale"):
            for value in (0.0, -1.0, np.nan, np.inf, -np.inf):
                with (
                    self.subTest(parameter=name, value=value),
                    self.assertRaises(ValueError),
                ):
                    if name == "half_width":
                        refine_energy_grid_near_zero(original, half_width=value)
                    else:
                        refine_energy_grid_near_zero(original, scale=value)
        for count in (-3, 0, 1, 2, 10, 3.0, np.nan, True, np.bool_(True)):
            with self.subTest(count=count), self.assertRaises(ValueError):
                refine_energy_grid_near_zero(
                    original, num_points=cast(SupportsIndex, count)
                )

    def test_finite_parameters_do_not_overflow_the_sinh_map(self) -> None:
        for width, scale in ((0.5, 1e-320), (1e-308, 1e308)):
            with (
                self.subTest(half_width=width, scale=scale),
                np.errstate(over="raise", invalid="raise", divide="raise"),
            ):
                refined = refine_energy_grid_near_zero(
                    np.array([-1.0, 1.0]), half_width=width, scale=scale
                )
                self.assertTrue(np.all(np.isfinite(refined)))
                self.assertTrue(np.all(np.diff(refined) > 0))
                np.testing.assert_array_equal(refined[[0, -1]], [-1.0, 1.0])
                self.assertGreater(np.count_nonzero((refined > 0) & (refined < width)), 0)


class BinCenterTests(unittest.TestCase):
    def test_zero_edge_bin_centers_do_not_divide_by_zero(self) -> None:
        with np.errstate(divide="raise", invalid="raise"):
            np.testing.assert_array_equal(
                compute_bin_centers(np.array([0.0, 1.0, 2.0])), np.array([0.5, 1.5])
            )
            np.testing.assert_array_equal(
                compute_bin_centers(np.array([-1.0, 0.0, 1.0])), np.array([-0.5, 0.5])
            )
            np.testing.assert_array_equal(
                compute_bin_centers(np.array([1.0, 4.0, 16.0])), np.array([2.0, 8.0])
            )
