import math
import unittest
from typing import cast

import numpy as np
from scipy.integrate import quad

from rmtpy.universal import (
    connected_bulk_sff,
    porter_thomas_distribution,
    time_delay_pdf,
    wigner_surmise,
)
from tests.support import RealCurve


class UniversalReferenceTests(unittest.TestCase):
    def test_universal_reference_densities_are_normalized(self) -> None:
        for beta in (0, 1, 2, 4):
            with self.subTest(beta=beta):

                def spacing_pdf(value: float, beta: int = beta) -> float:
                    return float(wigner_surmise(np.array([value]), dyson_index=beta)[0])

                mass, _ = quad(spacing_pdf, 0.0, 30.0)
                mean, _ = quad(lambda value: value * spacing_pdf(value), 0.0, 30.0)
                np.testing.assert_allclose([mass, mean], [1.0, 1.0], atol=1e-8)

                def width_pdf(value: float, beta: int = beta) -> float:
                    return float(
                        porter_thomas_distribution(
                            np.array([value]), dyson_index=beta, num_open_channels=2
                        )[0]
                    )

                mass, _ = quad(width_pdf, 0.0, 40.0)
                mean, _ = quad(lambda value: value * width_pdf(value), 0.0, 40.0)
                np.testing.assert_allclose([mass, mean], [1.0, 1.0], atol=1e-8)
        for channels in (1, 4):
            lower, upper = (
                2 * (3 - np.sqrt(8)) / channels,
                2 * (3 + np.sqrt(8)) / channels,
            )

            def delay_pdf(value: float, channels: int = channels) -> float:
                return float(
                    time_delay_pdf(
                        np.array([value]), num_open_channels=channels, heisenberg_time=2.0
                    )[0]
                )

            mass, _ = quad(delay_pdf, lower, upper)
            self.assertAlmostEqual(mass, 1.0)
        integer_values = time_delay_pdf(
            np.array([1, 2]), num_open_channels=1, heisenberg_time=1.0
        )
        self.assertTrue(np.issubdtype(integer_values.dtype, np.floating))
        self.assertTrue(np.all(integer_values > 0))

    def test_universal_ramps_and_gaussian_convolution(self) -> None:
        dimension = 8
        np.testing.assert_allclose(
            connected_bulk_sff(
                2 * math.pi * np.array([0.0, 0.25, 1.0, 2.0]),
                dyson_index=2,
                dimension=dimension,
            ),
            np.array([0.0, 0.25, 1.0, 1.0]) / dimension,
        )
        np.testing.assert_allclose(
            connected_bulk_sff(
                np.array([0.0, 4 * math.pi]), dyson_index=4, dimension=dimension
            ),
            [0.0, 1 / dimension],
        )
        self.assertTrue(
            np.all(
                np.isnan(
                    connected_bulk_sff(
                        np.array([2 * math.pi]),
                        dyson_index=4,
                        dimension=dimension,
                    )
                )
            )
        )
        width = 4.0
        values = cast(
            RealCurve,
            connected_bulk_sff(
                np.array([0.0, 2 * math.pi, 100.0]),
                dyson_index=2,
                dimension=dimension,
                gaussian_window_width=width,
            ),
        )
        # Finite Hermite quadrature approximates the non-smooth ramp at zero.
        np.testing.assert_allclose(
            float(cast(np.floating, values[0])),
            1 / (2 * math.pow(math.pi, 1.5) * width * dimension),
            rtol=0.01,
        )
        np.testing.assert_allclose(
            float(cast(np.floating, values[-1])), 1 / dimension, atol=1e-12
        )
        self.assertLess(float(cast(np.floating, values[1])), 1 / dimension)
        gse = cast(
            RealCurve,
            connected_bulk_sff(
                np.array([-math.pi, math.pi, 100.0]),
                dyson_index=4,
                dimension=dimension,
                gaussian_window_width=width,
            ),
        )
        self.assertTrue(np.all(np.isfinite(gse)))
        np.testing.assert_allclose(
            float(cast(np.floating, gse[0])), float(cast(np.floating, gse[1])), atol=1e-12
        )
