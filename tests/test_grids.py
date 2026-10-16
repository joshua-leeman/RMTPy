import unittest

import numpy as np

from rmtpy.grids import compute_bin_centers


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
