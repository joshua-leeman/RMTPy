from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....grids import to_increasing_energy_grid
from ....validators import validate_array
from ...base_data import Data
from ...statistics import (
    merge_realization_cross_products,
    update_realization_cross_products,
)
from ..transmission_coefficients_statistics import transmission_standard_error


def _create_scattering_diagonal_sum(
    data: TransmissionCoefficientsData,
) -> np.ndarray[tuple[int], np.dtype[np.complexfloating]]:
    return np.zeros(len(data.energies), dtype=np.complex128)


def _create_realiz_feature_mean(
    data: TransmissionCoefficientsData,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    return np.zeros((len(data.energies), 2))


def _create_realiz_cross_products(
    data: TransmissionCoefficientsData,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    return np.zeros((len(data.energies), 3))


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsData(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "average_scattering_diagonal",
        "transmission_coefficients",
        "transmission_coefficients_standard_error",
    )

    energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        converter=to_increasing_energy_grid,
        repr=False,
    )
    channel_index: int = attrs.field(converter=int, validator=attrs.validators.ge(0))

    scattering_diagonal_sum: np.ndarray[tuple[int], np.dtype[np.complexfloating]] = (
        attrs.field(
            default=attrs.Factory(_create_scattering_diagonal_sum, takes_self=True),
            converter=np.copy,
            repr=False,
        )
    )
    realiz_feature_mean: np.ndarray[tuple[int, int], np.dtype[np.floating]] = attrs.field(
        default=attrs.Factory(_create_realiz_feature_mean, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: np.ndarray[tuple[int, int], np.dtype[np.floating]] = (
        attrs.field(
            default=attrs.Factory(
                _create_realiz_cross_products,
                takes_self=True,
            ),
            converter=np.copy,
            repr=False,
        )
    )

    average_scattering_diagonal: np.ndarray[tuple[int], np.dtype[np.complexfloating]] = (
        attrs.field(
            init=False,
            repr=False,
        )
    )
    transmission_coefficients: np.ndarray[tuple[int], np.dtype[np.floating]] = (
        attrs.field(
            init=False,
            repr=False,
        )
    )
    transmission_coefficients_standard_error: np.ndarray[
        tuple[int], np.dtype[np.floating]
    ] = attrs.field(
        init=False,
        repr=False,
    )

    def __attrs_post_init__(self) -> None:
        object.__setattr__(
            self,
            "average_scattering_diagonal",
            np.full(len(self.energies), np.nan, dtype=np.complex128),
        )
        object.__setattr__(
            self,
            "transmission_coefficients",
            np.full(len(self.energies), 0.0, dtype=np.float64),
        )

        object.__setattr__(
            self,
            "transmission_coefficients_standard_error",
            np.full(len(self.energies), np.nan, dtype=np.float64),
        )

        self._validate_accumulators()

    def _validate_accumulators(self) -> None:
        validate_array(
            self.scattering_diagonal_sum,
            shape=self.energies.shape,
            dtype=np.complexfloating,
        )
        validate_array(
            self.realiz_feature_mean,
            shape=(len(self.energies), 2),
            dtype=np.floating,
        )
        validate_array(
            self.realiz_cross_products,
            shape=(len(self.energies), 3),
            dtype=np.floating,
        )
        if np.any(self.realiz_cross_products[:, (0, 2)] < 0):
            raise ValueError("Scattering centered variances must be nonnegative.")

    @classmethod
    def create(
        cls,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
        channel_index: int,
    ) -> TransmissionCoefficientsData:
        return cls(
            file_name=f"transmission_coefficients_channel_{channel_index}",
            energies=energies,
            channel_index=channel_index,
        )

    @override
    def compute_statistics(self) -> None:
        if self.realizs:
            self.average_scattering_diagonal[:] = (
                self.scattering_diagonal_sum / self.realizs
            )
            self.transmission_coefficients[:] = np.clip(
                1 - np.abs(self.average_scattering_diagonal) ** 2,
                0.0,
                1.0,
            )
        else:
            self.average_scattering_diagonal.fill(0.0)
            self.transmission_coefficients.fill(0.0)

        self.transmission_coefficients_standard_error[:] = transmission_standard_error(
            self.average_scattering_diagonal,
            self.realiz_cross_products,
            self.realizs,
        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.average_scattering_diagonal.fill(np.nan)
        self.transmission_coefficients.fill(0)
        self.transmission_coefficients_standard_error.fill(np.nan)

        super().reset_statistics()

    def add_scattering_diagonal(
        self,
        scattering_diagonal: np.ndarray[tuple[int], np.dtype[np.complexfloating]],
        /,
    ) -> None:
        if scattering_diagonal.shape != self.energies.shape or not np.all(
            np.isfinite(scattering_diagonal),
        ):
            raise ValueError(
                f"Scattering diagonal must be a finite array of shape {self.energies.shape}.",
            )

        update_realization_cross_products(
            np.column_stack((scattering_diagonal.real, scattering_diagonal.imag)),
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
        )
        self.scattering_diagonal_sum[:] += scattering_diagonal
        object.__setattr__(self, "realizs", self.realizs + 1)
        self.reset_statistics()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(TransmissionCoefficientsData, contribution)
        merge_realization_cross_products(
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
            contribution.realiz_feature_mean,
            contribution.realiz_cross_products,
            contribution.realizs,
        )
        self.scattering_diagonal_sum[:] += contribution.scattering_diagonal_sum
        super().add_data_contribution(contribution)

    @override
    def validate_contribution(
        self,
        contribution: Data,
        /,
    ) -> None:
        super().validate_contribution(contribution)
        contribution = cast(TransmissionCoefficientsData, contribution)
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if contribution.channel_index != self.channel_index or not np.array_equal(
            contribution.energies,
            self.energies,
        ):
            raise ValueError(
                "Transmission contribution has incompatible energies or channel index.",
            )
