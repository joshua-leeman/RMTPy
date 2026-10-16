import unittest
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations import (
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.statistics import (
    project_realization_cross_products,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsData,
)
from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
    WeisskopfEstimateData,
)
from tests.support import (
    RealCurve,
    build_compound,
)

type TransmissionData = TransmissionCoefficientsData | WeisskopfEstimateData


type ComplexCurve = np.ndarray[tuple[int], np.dtype[np.complexfloating]]


type RealRealizations = np.ndarray[tuple[int, int], np.dtype[np.floating]]


type ComplexRealizations = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]


type RealChannelRealizations = np.ndarray[tuple[int, int, int], np.dtype[np.floating]]


type ComplexChannelRealizations = np.ndarray[
    tuple[int, int, int], np.dtype[np.complexfloating]
]


def scattering_matrix(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    diagonal: tuple[complex, complex],
) -> np.ndarray[tuple[int, int, int], np.dtype[np.complexfloating]]:
    matrices = np.zeros((len(energies), 2, 2), dtype=np.complex128)
    matrices[:, 0, 0] = diagonal[0]
    matrices[:, 1, 1] = diagonal[1]
    return matrices


def transmission_data(
    simulation: TransmissionCoefficientsSimulation,
) -> tuple[TransmissionData, ...]:
    return cast(tuple[TransmissionData, ...], tuple(simulation))


def accumulate_transmission(
    scattering_amplitudes: ComplexRealizations | RealRealizations,
) -> TransmissionCoefficientsData:
    transmission = TransmissionCoefficientsData.create(
        energies=np.array([-1.0, 0.0, 1.0]), channel_index=0
    )
    for amplitudes in scattering_amplitudes:
        transmission.add_scattering_diagonal(amplitudes.astype(np.complex128))
    transmission.compute_statistics()
    return transmission


def accumulate_weisskopf(
    scattering_amplitudes: ComplexChannelRealizations,
) -> WeisskopfEstimateData:
    weisskopf = WeisskopfEstimateData.create(
        energies=np.array([-1.0, 0.0, 1.0]),
        mean_level_spacings=np.array([np.nan, 1.0, 2.0]),
        num_open_channels=2,
    )
    for amplitudes in scattering_amplitudes:
        weisskopf.add_scattering_diagonal(amplitudes)
    weisskopf.compute_statistics()
    return weisskopf


class TransmissionRoutingTests(unittest.TestCase):
    def test_complex_average_precedes_modulus_and_routes_selected_channels(self) -> None:
        simulation = TransmissionCoefficientsSimulation(
            compound=build_compound(), channel_indices=(1, 0), realizs=2
        )
        first = scattering_matrix(simulation.energies, (1.0, 0.5 + 0.5j))
        second = scattering_matrix(simulation.energies, (-1.0, -0.5 + 0.5j))
        with patch.object(
            CompoundEnsemble,
            "scattering_matrix_stream",
            return_value=iter(((first, np.empty(0)), (second, np.empty(0)))),
        ):
            returned = simulation.execute()
        self.assertIsNone(returned)
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        channel_one, channel_zero = tuple(simulation.transmission_coefficient_buffers)
        np.testing.assert_allclose(channel_one.average_scattering_diagonal, 0.5j)
        np.testing.assert_allclose(channel_one.transmission_coefficients, 0.75)
        np.testing.assert_allclose(channel_zero.average_scattering_diagonal, 0.0)
        np.testing.assert_allclose(channel_zero.transmission_coefficients, 1.0)
        np.testing.assert_allclose(
            simulation.weisskopf_estimate_buffer.average_scattering_diagonal,
            np.tile((0.0, 0.5j), (len(simulation.energies), 1)),
        )
        np.testing.assert_allclose(
            simulation.weisskopf_estimate_buffer.transmission_coefficients,
            np.tile((1.0, 0.75), (len(simulation.energies), 1)),
        )
        self.assertTrue(all(data.realizs == 2 for data in transmission_data(simulation)))

    def test_weisskopf_uses_all_channels_and_preserves_undefined_density(self) -> None:
        compound = build_compound()
        density = np.ones(500, dtype=np.float64)
        density[:3] = (0.0, -1.0, np.nan)
        with patch.object(
            type(compound.ensemble.spectral_density), "weight_pdf", return_value=density
        ):
            simulation = TransmissionCoefficientsSimulation(
                compound=compound, channel_indices=(0,), realizs=1
            )
            _ = simulation.weisskopf_estimate_buffer
        matrices = scattering_matrix(simulation.energies, (0.5, 0.0))
        with patch.object(
            CompoundEnsemble,
            "scattering_matrix_stream",
            return_value=iter(((matrices, np.empty(0)),)),
        ):
            simulation.execute()
        weisskopf = simulation.weisskopf_estimate_buffer
        np.testing.assert_allclose(
            weisskopf.transmission_coefficients,
            np.tile((0.75, 1.0), (len(simulation.energies), 1)),
        )
        self.assertTrue(np.all(np.isnan(weisskopf.mean_level_spacings[:3])))
        self.assertTrue(np.all(np.isnan(weisskopf.weisskopf_estimate[:3])))
        expected_spacing = 1.0 / simulation.compound.ensemble.dimension
        np.testing.assert_allclose(weisskopf.mean_level_spacings[3:], expected_spacing)
        np.testing.assert_allclose(
            weisskopf.weisskopf_estimate[3:], expected_spacing * 1.75 / 2.0
        )


class ScatteringUncertaintyTests(unittest.TestCase):
    def test_transmission_delta_uses_complex_covariance_and_detects_degeneracy(
        self,
    ) -> None:
        scattering_amplitudes = cast(
            ComplexRealizations,
            np.array([0.4 + 0.1j, 0.5 + 0.2j, 0.6 + 0.25j, 0.45 + 0.12j, 0.55 + 0.2j])[
                :, None
            ]
            * np.ones((1, 3)),
        )
        transmission = accumulate_transmission(scattering_amplitudes)
        mean_amplitude = cast(ComplexCurve, scattering_amplitudes.mean(axis=0))
        paired_influences = cast(
            RealRealizations,
            -2
            * np.real(np.conj(mean_amplitude) * (scattering_amplitudes - mean_amplitude)),
        )
        direct_error = cast(
            RealCurve, cast(RealCurve, np.std(paired_influences, axis=0, ddof=1)) / 5**0.5
        )
        np.testing.assert_allclose(
            transmission.transmission_coefficients_standard_error, direct_error
        )
        np.testing.assert_allclose(
            transmission.transmission_coefficients, 1 - np.abs(mean_amplitude) ** 2
        )
        self.assertTrue(
            np.all(np.isfinite(transmission.transmission_coefficients_standard_error))
        )
        self.assertFalse(
            np.allclose(
                direct_error,
                cast(
                    RealCurve,
                    np.std(1 - np.abs(scattering_amplitudes) ** 2, axis=0, ddof=1),
                )
                / 5**0.5,
            )
        )
        first = accumulate_transmission(scattering_amplitudes[:2])
        first.add_data_contribution(accumulate_transmission(scattering_amplitudes[2:]))
        first.compute_statistics()
        np.testing.assert_allclose(
            first.transmission_coefficients_standard_error, direct_error
        )
        for constant_amplitude in (0j, 0.5 + 0.2j):
            deterministic = accumulate_transmission(np.full((4, 3), constant_amplitude))
            np.testing.assert_array_equal(
                deterministic.transmission_coefficients_standard_error, np.zeros(3)
            )
            self.assertTrue(
                np.all(
                    np.isfinite(deterministic.transmission_coefficients_standard_error)
                )
            )
        for small_mean in (0.0, 0.001):
            degenerate = accumulate_transmission(
                (np.array([0.2, -0.2, 0.2j, -0.2j]) + small_mean)[:, None]
                * np.ones((1, 3))
            )
            self.assertTrue(
                np.all(np.isnan(degenerate.transmission_coefficients_standard_error))
            )
            self.assertFalse(
                np.any(np.isfinite(degenerate.transmission_coefficients_standard_error))
            )
        tangent_only = accumulate_transmission(
            np.array([0.5 + 0.2j, 0.5 - 0.2j])[:, None] * np.ones((1, 3))
        )
        self.assertFalse(
            np.any(np.isfinite(tangent_only.transmission_coefficients_standard_error))
        )
        clipped = accumulate_transmission(np.full((3, 3), 1.1))
        np.testing.assert_array_equal(clipped.transmission_coefficients, np.zeros(3))
        self.assertFalse(
            np.any(np.isfinite(clipped.transmission_coefficients_standard_error))
        )
        for realization_count in (0, 1, 2):
            small_sample = accumulate_transmission(
                np.full((realization_count, 3), 0.5 + 0.2j)
            )
            self.assertEqual(
                bool(
                    np.all(
                        np.isfinite(small_sample.transmission_coefficients_standard_error)
                    )
                ),
                realization_count >= 2,
            )
            self.assertEqual(
                bool(
                    np.all(
                        np.isfinite(small_sample.transmission_coefficients_standard_error)
                    )
                ),
                realization_count >= 2,
            )

    def test_weisskopf_keeps_correlations_and_undefined_spacing(self) -> None:
        amplitudes = np.array(
            [0.4 + 0.1j, 0.5 + 0.2j, 0.6 + 0.25j, 0.45 + 0.12j, 0.55 + 0.2j]
        )
        scattering_diagonals = cast(
            ComplexChannelRealizations, amplitudes[:, None, None] * np.ones((1, 3, 2))
        )
        weisskopf = accumulate_weisskopf(scattering_diagonals)
        mean_amplitudes = cast(ComplexRealizations, scattering_diagonals.mean(axis=0))
        paired_channel_influence = cast(
            RealChannelRealizations,
            -2
            * np.real(
                np.conj(mean_amplitudes) * (scattering_diagonals - mean_amplitudes)
            ),
        )
        paired_error = cast(
            RealCurve,
            cast(
                RealCurve,
                np.std(
                    cast(RealRealizations, paired_channel_influence.sum(axis=2)),
                    axis=0,
                    ddof=1,
                ),
            )
            / 5**0.5
            * np.array([np.nan, 0.5, 1.0]),
        )
        np.testing.assert_allclose(
            weisskopf.weisskopf_estimate_standard_error, paired_error
        )
        independent_channel_error = cast(
            RealCurve,
            np.sqrt(
                cast(
                    RealCurve,
                    np.sum(
                        cast(
                            RealRealizations,
                            np.var(paired_channel_influence, axis=0, ddof=1),
                        ),
                        axis=1,
                    ),
                )
                / 5
            )
            * np.array([np.nan, 0.5, 1.0]),
        )
        self.assertAlmostEqual(
            cast(
                float,
                weisskopf.weisskopf_estimate_standard_error[1]
                / independent_channel_error[1],
            ),
            2**0.5,
        )
        np.testing.assert_array_equal(
            np.isfinite(weisskopf.weisskopf_estimate_standard_error), [False, True, True]
        )
        np.testing.assert_array_equal(
            np.isfinite(weisskopf.weisskopf_estimate_standard_error), [False, True, True]
        )
        self.assertTrue(np.isnan(cast(float, weisskopf.weisskopf_estimate[0])))
        first = accumulate_weisskopf(scattering_diagonals[:1])
        first.add_data_contribution(accumulate_weisskopf(scattering_diagonals[1:]))
        first.compute_statistics()
        np.testing.assert_allclose(first.weisskopf_estimate_standard_error, paired_error)
        scattering_diagonals[:, :, 1] = np.array([0.2, -0.2, 0, 0, 0])[:, None]
        self.assertFalse(
            np.any(
                np.isfinite(
                    accumulate_weisskopf(
                        scattering_diagonals
                    ).weisskopf_estimate_standard_error
                )
            )
        )
        offsets = np.array([-0.1, 0.1, -0.1, 0.1])
        cancelling_channels = cast(
            ComplexChannelRealizations,
            np.stack((0.5 + offsets, 0.5 - offsets), axis=-1)[:, None, :]
            * np.ones((1, 3, 1)),
        ).astype(np.complex128)
        cancellation = accumulate_weisskopf(cancelling_channels)
        self.assertTrue(np.all(np.isnan(cancellation.weisskopf_estimate_standard_error)))
        self.assertFalse(
            np.any(np.isfinite(cancellation.weisskopf_estimate_standard_error))
        )

    def test_packed_channel_covariance_across_numerical_blocks(self) -> None:
        for channel_count in (3, 46):
            with self.subTest(channel_count=channel_count):
                channel_weights = np.linspace(0.5, 1.0, channel_count)
                scattering_diagonals = cast(
                    ComplexChannelRealizations,
                    0.5
                    + 0.2j
                    + np.array([-0.03, -0.01, 0.01, 0.03])[:, None, None]
                    * (1 + 0.5j)
                    * channel_weights[None, None, :]
                    * np.ones((1, 2, 1)),
                )
                data = WeisskopfEstimateData.create(
                    energies=np.array([-1.0, 1.0]),
                    mean_level_spacings=np.array([1.0, 2.0]),
                    num_open_channels=channel_count,
                )
                for diagonal in scattering_diagonals:
                    data.add_scattering_diagonal(diagonal)
                data.compute_statistics()
                mean_amplitudes = cast(
                    ComplexRealizations, scattering_diagonals.mean(axis=0)
                )
                paired_influences = cast(
                    RealRealizations,
                    np.sum(
                        -2
                        * np.real(
                            np.conj(mean_amplitudes)
                            * (scattering_diagonals - mean_amplitudes)
                        ),
                        axis=2,
                    ),
                )
                direct_error = cast(
                    RealCurve,
                    cast(RealCurve, np.std(paired_influences, axis=0, ddof=1))
                    / 2
                    * np.array([0.5, 1.0]),
                )
                np.testing.assert_allclose(
                    data.weisskopf_estimate_standard_error, direct_error, rtol=1e-13
                )

    def test_invalid_summary_shapes_and_covariance_are_rejected(self) -> None:
        data = accumulate_transmission(np.full((3, 3), 0.5 + 0.2j))
        for products in (-np.ones((3, 3)), np.zeros((2, 3)), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                _ = attrs.evolve(data, realiz_cross_products=products)
        with self.assertRaises(ValueError):
            _ = project_realization_cross_products(
                np.array([[1.0, 2.0, 1.0]]), np.array([[1.0, -1.0]])
            )
        np.testing.assert_array_equal(
            project_realization_cross_products(
                np.array([[1.0, 1.0 + np.finfo(float).eps, 1.0]]), np.array([[1.0, -1.0]])
            ),
            [0.0],
        )
