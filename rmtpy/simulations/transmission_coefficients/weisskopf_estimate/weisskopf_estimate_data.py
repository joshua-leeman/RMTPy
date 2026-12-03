from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....grids import to_increasing_energy_grid
from ....scattering import RealSeries
from ....validators import is_finite_number, validate_array
from ...base_data import Data
from ...statistics import (
    TRANSMISSION_ESTIMATOR,
    merge_realization_cross_products,
    project_realization_cross_products,
    transmission_estimates,
    update_realization_cross_products,
)
from ..transmission_coefficients_statistics import transmission_standard_error
from ..transmission_prediction import (
    DIAGNOSTIC_COLUMNS,
    MODEL_IDENTIFIER,
    THEORY_BACKENDS,
)

type RealMatrix = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexMatrix = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]


def _create_scattering_diagonal_sum(
    data: WeisskopfEstimateData,
) -> ComplexMatrix:
    return np.zeros((len(data.energies), data.num_open_channels), dtype=np.complex128)


def _create_realiz_feature_mean(
    data: WeisskopfEstimateData,
) -> RealMatrix:
    return np.zeros((len(data.energies), 2 * data.num_open_channels))


def _create_realiz_cross_products(
    data: WeisskopfEstimateData,
) -> RealMatrix:
    return np.zeros(
        (len(data.energies), data.num_open_channels * (2 * data.num_open_channels + 1)),
    )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WeisskopfEstimateData(Data):
    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    _statistics: ClassVar[tuple[str, ...]] = (
        "average_scattering_diagonal",
        "transmission_coefficients",
        "transmission_coefficients_plugin",
        "weisskopf_estimate",
        "weisskopf_estimate_plugin",
        "weisskopf_estimate_standard_error",
        "theory_weisskopf_estimate",
        "theory_diagnostics",
    )

    coupling_multiplier: float = attrs.field(
        default=1.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    statistics_method_identifier: str = attrs.field(
        default=TRANSMISSION_ESTIMATOR,
        validator=attrs.validators.in_((TRANSMISSION_ESTIMATOR,)),
    )

    energies: RealSeries = attrs.field(converter=to_increasing_energy_grid, repr=False)
    theory_energies: RealSeries = attrs.field(
        default=attrs.Factory(lambda self: self.energies, takes_self=True),
        converter=to_increasing_energy_grid,
        repr=False,
    )
    num_open_channels: int = attrs.field(converter=int, validator=attrs.validators.gt(0))

    scattering_diagonal_sum: ComplexMatrix = attrs.field(
        default=attrs.Factory(_create_scattering_diagonal_sum, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_feature_mean: RealMatrix = attrs.field(
        default=attrs.Factory(_create_realiz_feature_mean, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: RealMatrix = attrs.field(
        default=attrs.Factory(
            _create_realiz_cross_products,
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )

    average_scattering_diagonal: ComplexMatrix = attrs.field(init=False, repr=False)
    transmission_coefficients: RealMatrix = attrs.field(init=False, repr=False)
    transmission_coefficients_plugin: RealMatrix = attrs.field(init=False, repr=False)
    weisskopf_estimate: RealSeries = attrs.field(init=False, repr=False)
    weisskopf_estimate_plugin: RealSeries = attrs.field(init=False, repr=False)
    weisskopf_estimate_standard_error: RealSeries = attrs.field(init=False, repr=False)
    theory_weisskopf_estimate: RealSeries = attrs.field(init=False, repr=False)
    theory_diagnostics: RealMatrix = attrs.field(init=False, repr=False)
    theory_model_identifier: str = attrs.field(
        default=MODEL_IDENTIFIER, validator=attrs.validators.in_((MODEL_IDENTIFIER,))
    )
    theory_backend: str = attrs.field(
        init=False,
        default="pending",
        validator=attrs.validators.in_(THEORY_BACKENDS),
    )

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw" or self.polynomial_degree is not None:
            raise ValueError(
                "Scattering measurements require raw data without a polynomial degree."
            )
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
            np.full(
                (len(self.energies), self.num_open_channels), np.nan, dtype=np.float64
            ),
        )
        object.__setattr__(
            self,
            "transmission_coefficients_plugin",
            np.zeros((len(self.energies), self.num_open_channels)),
        )

        object.__setattr__(
            self,
            "weisskopf_estimate",
            np.full(len(self.energies), np.nan, dtype=np.float64),
        )
        object.__setattr__(
            self, "weisskopf_estimate_plugin", np.zeros(len(self.energies))
        )
        object.__setattr__(
            self,
            "weisskopf_estimate_standard_error",
            np.full(len(self.energies), np.nan, dtype=np.float64),
        )

        if (
            self.theory_energies[0] > self.energies[0]
            or self.theory_energies[-1] < self.energies[-1]
        ):
            raise ValueError("The theory grid must cover the Monte Carlo energy range.")
        object.__setattr__(
            self, "theory_weisskopf_estimate", np.full(len(self.theory_energies), np.nan)
        )
        object.__setattr__(
            self,
            "theory_diagnostics",
            np.full((len(self.theory_energies), len(DIAGNOSTIC_COLUMNS)), np.nan),
        )

        self._validate_accumulators()

    @classmethod
    def create(
        cls,
        *,
        energies: RealSeries,
        num_open_channels: int,
        theory_energies: RealSeries | None = None,
    ) -> WeisskopfEstimateData:
        return cls(
            file_name="weisskopf_estimate",
            energies=energies,
            theory_energies=energies if theory_energies is None else theory_energies,
            num_open_channels=num_open_channels,
            theory_model_identifier=MODEL_IDENTIFIER,
        )

    @override
    def compute_statistics(self) -> None:
        if self.realizs:
            self.average_scattering_diagonal[:] = (
                self.realiz_feature_mean[:, 0::2] + 1j * self.realiz_feature_mean[:, 1::2]
            )
        else:
            self.average_scattering_diagonal.fill(0.0)
        channel_products = self._channel_cross_products()
        self.transmission_coefficients[:], self.transmission_coefficients_plugin[:] = (
            transmission_estimates(
                self.average_scattering_diagonal,
                channel_products[:, :, 0] + channel_products[:, :, 2],
                self.realizs,
            )
        )

        self.weisskopf_estimate[:] = np.sum(self.transmission_coefficients, axis=1) / (
            2 * np.pi
        )
        self.weisskopf_estimate_plugin[:] = np.sum(
            self.transmission_coefficients_plugin, axis=1
        ) / (2 * np.pi)
        self.weisskopf_estimate_standard_error[:] = (
            self._compute_weisskopf_estimate_standard_error()
        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.average_scattering_diagonal.fill(np.nan)
        self.transmission_coefficients.fill(np.nan)
        self.transmission_coefficients_plugin.fill(0)
        self.weisskopf_estimate.fill(np.nan)
        self.weisskopf_estimate_plugin.fill(0)
        self.weisskopf_estimate_standard_error.fill(np.nan)
        self.theory_weisskopf_estimate.fill(np.nan)
        self.theory_diagnostics.fill(np.nan)
        object.__setattr__(self, "theory_backend", "pending")

        super().reset_statistics()

    def add_scattering_diagonal(
        self,
        scattering_diagonal: ComplexMatrix,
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
        self._invalidate_statistics()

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
        if contribution.coupling_multiplier != self.coupling_multiplier:
            raise ValueError("Data contributions have different coupling multipliers.")
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.num_open_channels != self.num_open_channels
            or contribution.statistics_method_identifier
            != self.statistics_method_identifier
            or not np.array_equal(contribution.energies, self.energies)
            or not np.array_equal(contribution.theory_energies, self.theory_energies)
            or contribution.theory_model_identifier != self.theory_model_identifier
        ):
            raise ValueError(
                "Weisskopf contribution has incompatible scientific settings.",
            )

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

    def _compute_weisskopf_estimate_standard_error(
        self,
    ) -> RealSeries:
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

        channel_products = self._channel_cross_products()
        channel_errors = transmission_standard_error(
            self.average_scattering_diagonal.reshape(-1),
            channel_products.reshape(-1, 3),
            self.realizs,
        ).reshape(len(self.energies), self.num_open_channels)

        total_amplitude_variance = cast(
            RealSeries,
            np.sum(channel_products[:, :, 0] + channel_products[:, :, 2], axis=1),
        )
        roundoff = (
            64
            * np.finfo(np.float64).eps
            * cast(RealSeries, np.sum(projection**2, axis=1))
            * total_amplitude_variance
        )
        valid = np.asarray(
            np.all(np.isfinite(channel_errors), axis=1)
            & ((residual_sum > roundoff) | (total_amplitude_variance == 0)),
            dtype=np.bool_,
        )
        errors[valid] = np.sqrt(
            residual_sum[valid] / (self.realizs * (self.realizs - 1))
        ) / (2 * np.pi)
        return errors

    def _channel_cross_products(
        self,
    ) -> np.ndarray[tuple[int, int, int], np.dtype[np.floating]]:
        feature_count = 2 * self.num_open_channels
        real_indices = 2 * np.arange(self.num_open_channels)
        imaginary_indices = real_indices + 1
        real_diagonal = (
            real_indices * feature_count - real_indices * (real_indices - 1) // 2
        )
        imaginary_diagonal = (
            imaginary_indices * feature_count
            - imaginary_indices * (imaginary_indices - 1) // 2
        )
        return np.stack(
            (
                self.realiz_cross_products[:, real_diagonal],
                self.realiz_cross_products[:, real_diagonal + 1],
                self.realiz_cross_products[:, imaginary_diagonal],
            ),
            axis=-1,
        )
