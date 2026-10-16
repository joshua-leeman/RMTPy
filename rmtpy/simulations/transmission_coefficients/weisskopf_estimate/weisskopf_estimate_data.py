from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....grids import to_increasing_energy_grid
from ....validators import validate_array
from ...base_data import Data
from ...statistics import (
    merge_realization_cross_products,
    project_realization_cross_products,
    update_realization_cross_products,
)
from ..transmission_coefficients_statistics import transmission_standard_error


def _create_scattering_diagonal_sum(
    data: WeisskopfEstimateData,
) -> np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]:
    return np.zeros((len(data.energies), data.num_open_channels), dtype=np.complex128)


def _create_realiz_feature_mean(
    data: WeisskopfEstimateData,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    return np.zeros((len(data.energies), 2 * data.num_open_channels))


def _create_realiz_cross_products(
    data: WeisskopfEstimateData,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    return np.zeros(
        (len(data.energies), data.num_open_channels * (2 * data.num_open_channels + 1)),
    )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WeisskopfEstimateData(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "average_scattering_diagonal",
        "transmission_coefficients",
        "weisskopf_estimate",
        "weisskopf_estimate_standard_error",
    )

    energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        converter=to_increasing_energy_grid,
        repr=False,
    )
    mean_level_spacings: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        converter=np.asarray,
        repr=False,
    )
    num_open_channels: int = attrs.field(converter=int, validator=attrs.validators.gt(0))

    scattering_diagonal_sum: np.ndarray[tuple[int, int], np.dtype[np.complexfloating]] = (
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

    average_scattering_diagonal: np.ndarray[
        tuple[int, int], np.dtype[np.complexfloating]
    ] = attrs.field(
        init=False,
        repr=False,
    )
    transmission_coefficients: np.ndarray[tuple[int, int], np.dtype[np.floating]] = (
        attrs.field(
            init=False,
            repr=False,
        )
    )
    weisskopf_estimate: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )
    weisskopf_estimate_standard_error: np.ndarray[tuple[int], np.dtype[np.floating]] = (
        attrs.field(
            init=False,
            repr=False,
        )
    )

    def __attrs_post_init__(self) -> None:
        object.__setattr__(
            self,
            "average_scattering_diagonal",
            np.full(
                (len(self.energies), self.num_open_channels), np.nan, dtype=np.complex128
            ),
        )
        object.__setattr__(
            self,
            "transmission_coefficients",
            np.full((len(self.energies), self.num_open_channels), 0.0, dtype=np.float64),
        )

        object.__setattr__(
            self, "weisskopf_estimate", np.full(len(self.energies), 0.0, dtype=np.float64)
        )
        object.__setattr__(
            self,
            "weisskopf_estimate_standard_error",
            np.full(len(self.energies), np.nan, dtype=np.float64),
        )

        spacings = np.array(self.mean_level_spacings, dtype=np.float64, copy=True)
        spacings.flags.writeable = False
        object.__setattr__(self, "mean_level_spacings", spacings)
        if (
            self.mean_level_spacings.shape != self.energies.shape
            or not np.issubdtype(self.mean_level_spacings.dtype, np.floating)
            or np.any(np.isinf(self.mean_level_spacings))
            or np.any(
                self.mean_level_spacings[np.isfinite(self.mean_level_spacings)] <= 0,
            )
        ):
            raise ValueError(
                "Mean level spacings must match energies, with positive finite values or NaN.",
            )

        self._validate_accumulators()

    def _validate_accumulators(self) -> None:
        validate_array(
            self.scattering_diagonal_sum,
            shape=(len(self.energies), self.num_open_channels),
            dtype=np.complexfloating,
        )
        validate_array(
            self.realiz_feature_mean,
            shape=(len(self.energies), 2 * self.num_open_channels),
            dtype=np.floating,
        )
        validate_array(
            self.realiz_cross_products,
            shape=(
                len(self.energies),
                self.num_open_channels * (2 * self.num_open_channels + 1),
            ),
            dtype=np.floating,
        )
        first, second = np.triu_indices(2 * self.num_open_channels)
        if np.any(self.realiz_cross_products[:, first == second] < 0):
            raise ValueError("Scattering centered variances must be nonnegative.")

    @classmethod
    def create(
        cls,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
        mean_level_spacings: np.ndarray[tuple[int], np.dtype[np.floating]],
        num_open_channels: int,
    ) -> WeisskopfEstimateData:
        return cls(
            file_name="weisskopf_estimate",
            energies=energies,
            mean_level_spacings=mean_level_spacings,
            num_open_channels=num_open_channels,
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

        self.weisskopf_estimate[:] = (
            self.mean_level_spacings / 2 * np.sum(self.transmission_coefficients, axis=1)
        )
        self.weisskopf_estimate_standard_error[:] = (
            self._compute_weisskopf_estimate_standard_error()
        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.average_scattering_diagonal.fill(np.nan)
        self.transmission_coefficients.fill(0)
        self.weisskopf_estimate.fill(0)
        self.weisskopf_estimate_standard_error.fill(np.nan)

        super().reset_statistics()

    def _compute_weisskopf_estimate_standard_error(
        self,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        errors = np.full(len(self.energies), np.nan)
        if self.realizs < 2:
            return errors

        feature_count = 2 * self.num_open_channels
        projection = -2 * np.stack(
            (
                self.average_scattering_diagonal.real,
                self.average_scattering_diagonal.imag,
            ),
            axis=-1,
        ).reshape(len(self.energies), feature_count)
        residual_sum = project_realization_cross_products(
            self.realiz_cross_products,
            projection,
        )

        real_indices = 2 * np.arange(self.num_open_channels)
        imaginary_indices = real_indices + 1
        real_diagonal = (
            real_indices * feature_count - real_indices * (real_indices - 1) // 2
        )
        imaginary_diagonal = (
            imaginary_indices * feature_count
            - imaginary_indices * (imaginary_indices - 1) // 2
        )
        channel_products = np.stack(
            (
                self.realiz_cross_products[:, real_diagonal],
                self.realiz_cross_products[:, real_diagonal + 1],
                self.realiz_cross_products[:, imaginary_diagonal],
            ),
            axis=-1,
        )
        channel_errors = transmission_standard_error(
            self.average_scattering_diagonal.reshape(-1),
            channel_products.reshape(-1, 3),
            self.realizs,
        ).reshape(len(self.energies), self.num_open_channels)

        total_amplitude_variance = cast(
            np.ndarray[tuple[int], np.dtype[np.floating]],
            np.sum(channel_products[:, :, 0] + channel_products[:, :, 2], axis=1),
        )
        roundoff = (
            64
            * np.finfo(np.float64).eps
            * cast(
                np.ndarray[tuple[int], np.dtype[np.floating]],
                np.sum(projection**2, axis=1),
            )
            * total_amplitude_variance
        )

        valid = np.asarray(
            np.isfinite(self.mean_level_spacings)
            & np.all(np.isfinite(channel_errors), axis=1)
            & ((residual_sum > roundoff) | (total_amplitude_variance == 0)),
            dtype=np.bool_,
        )

        errors[valid] = (
            self.mean_level_spacings[valid]
            / 2
            * np.sqrt(residual_sum[valid] / (self.realizs * (self.realizs - 1)))
        )

        return errors

    def add_scattering_diagonal(
        self,
        scattering_diagonal: np.ndarray[tuple[int, int], np.dtype[np.complexfloating]],
        /,
    ) -> None:
        expected_shape = (len(self.energies), self.num_open_channels)
        if scattering_diagonal.shape != expected_shape or not np.all(
            np.isfinite(scattering_diagonal),
        ):
            raise ValueError(
                f"Scattering diagonal must be a finite array of shape {expected_shape}.",
            )

        features = np.stack(
            (scattering_diagonal.real, scattering_diagonal.imag),
            axis=-1,
        ).reshape(len(self.energies), 2 * self.num_open_channels)
        update_realization_cross_products(
            features,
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
        contribution = cast(WeisskopfEstimateData, contribution)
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
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(WeisskopfEstimateData, contribution)
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.num_open_channels != self.num_open_channels
            or not np.array_equal(contribution.energies, self.energies)
            or (
                not np.array_equal(
                    contribution.mean_level_spacings,
                    self.mean_level_spacings,
                    equal_nan=True,
                )
            )
        ):
            raise ValueError(
                "Weisskopf contribution has incompatible scientific settings.",
            )
