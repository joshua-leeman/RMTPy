from typing import ClassVar, cast, override

import attrs
import numpy as np
from scipy.special import jn_zeros

from ....ensembles import ManyBodyEnsemble
from ....grids import Support, array_of_floats, is_support, to_support_pair
from ....validators import is_finite_number, validate_array
from ...base_data import Data
from ...statistics import (
    merge_realization_cross_products,
    project_realization_cross_products,
    update_realization_cross_products,
)
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT

type RealFloat1DSeries = np.ndarray[tuple[int], np.dtype[np.floating]]
type RealFloat2DSeries = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexFloat1DSeries = np.ndarray[tuple[int], np.dtype[np.complexfloating]]

NUM_TIMES: int = 3072
TIME_CHUNK_SIZE: int = 1024


def _create_complex_series(data: FormFactorsData) -> ComplexFloat1DSeries:
    return np.zeros(data.num_times, dtype=np.complex128)


def _create_real_series(data: FormFactorsData) -> RealFloat1DSeries:
    return np.zeros(data.num_times)


def _create_realiz_feature_mean(data: FormFactorsData) -> RealFloat2DSeries:
    return np.zeros((data.num_times, 4))


def _create_realiz_cross_products(data: FormFactorsData) -> RealFloat2DSeries:
    return np.zeros((data.num_times, 10))


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class FormFactorsData(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "form_factor",
        "connected_form_factor",
        "single_realiz_form_factor",
        "form_factor_standard_error",
        "connected_form_factor_standard_error",
    )

    dimension: int = attrs.field(
        converter=int,
        validator=attrs.validators.gt(1),
    )
    degeneracy: int = attrs.field(
        default=1,
        converter=int,
        validator=attrs.validators.gt(0),
    )
    gaussian_window_width: float | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(float),
        validator=attrs.validators.optional((is_finite_number, attrs.validators.gt(0.0))),
    )

    logD_time_support: Support = attrs.field(
        default=(-1.5, 0.5),
        converter=to_support_pair,
        validator=is_support,
    )
    scale: float = attrs.field(
        default=2 * np.pi,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    num_times: int = attrs.field(
        default=NUM_TIMES,
        converter=int,
        validator=attrs.validators.gt(0),
    )
    time_chunk_size: int = attrs.field(
        default=TIME_CHUNK_SIZE,
        converter=int,
        validator=attrs.validators.gt(0),
    )
    diagonal_weight_sum: float = attrs.field(
        default=0.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.ge(0.0)),
        repr=False,
    )

    times: RealFloat1DSeries = attrs.field(
        init=False,
        repr=False,
    )

    first_moment: ComplexFloat1DSeries = attrs.field(
        default=attrs.Factory(_create_complex_series, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    second_moment: RealFloat1DSeries = attrs.field(
        default=attrs.Factory(_create_real_series, takes_self=True),
        converter=np.copy,
        repr=False,
    )

    fourier_amplitude_reference: ComplexFloat1DSeries = attrs.field(
        default=attrs.Factory(_create_complex_series, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_feature_mean: RealFloat2DSeries = attrs.field(
        default=attrs.Factory(_create_realiz_feature_mean, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: RealFloat2DSeries = attrs.field(
        default=attrs.Factory(
            _create_realiz_cross_products,
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )

    form_factor: RealFloat1DSeries = attrs.field(
        init=False,
        repr=False,
    )
    form_factor_standard_error: RealFloat1DSeries = attrs.field(
        init=False,
        repr=False,
    )

    connected_form_factor: RealFloat1DSeries = attrs.field(
        init=False,
        repr=False,
    )
    connected_form_factor_standard_error: RealFloat1DSeries = attrs.field(
        init=False,
        repr=False,
    )

    single_realiz_form_factor: RealFloat1DSeries = attrs.field(
        init=False,
        repr=False,
    )

    def __attrs_post_init__(self) -> None:
        times = self.scale * array_of_floats(
            support=self.logD_time_support,
            num_pts=self.num_times,
            log_base=self.dimension,
        )
        times.flags.writeable = False
        object.__setattr__(self, "times", times)

        for name in self._statistics:
            fill = np.nan if name.endswith("standard_error") else 0.0
            object.__setattr__(
                self, name, np.full(self.num_times, fill, dtype=np.float64)
            )

        self._validate_accumulators()

    @classmethod
    def create_raw(
        cls, *, ensemble: ManyBodyEnsemble, file_name: str, degeneracy: int = 1
    ) -> FormFactorsData:
        return cls(
            file_name=file_name,
            dimension=ensemble.dimension,
            degeneracy=degeneracy,
            logD_time_support=LOG_D_TIME_SUPPORT,
            scale=cast(float, jn_zeros(1, 1)[0]) / ensemble.spectral_radius,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        file_name: str,
        dimension: int,
        unfolding: str,
        degeneracy: int = 1,
        polynomial_degree: int | None = None,
        gaussian_window_width: float | None = None,
    ) -> FormFactorsData:
        return cls(
            file_name=file_name,
            dimension=dimension,
            degeneracy=degeneracy,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
            gaussian_window_width=gaussian_window_width,
            logD_time_support=LOG_D_UNFOLDED_TIME_SUPPORT,
            scale=2 * np.pi,
        )

    @property
    def gaussian_window_width_fraction(self) -> float | None:
        if self.gaussian_window_width is None:
            return None

        return self.gaussian_window_width / self.dimension

    @property
    def _normalization(self) -> float:
        if self.gaussian_window_width is None or self.realizs == 0:
            return 1.0

        normalization = self.diagonal_weight_sum / self.realizs
        if not np.isfinite(normalization) or normalization <= 0.0:
            raise ValueError(
                "Gaussian window has zero diagonal weight; choose a wider window.",
            )

        return normalization

    @override
    def compute_statistics(self) -> None:
        normalization = self._normalization
        if self.realizs:
            self.form_factor[:] = self.second_moment / self.realizs / normalization
        else:
            self.form_factor.fill(0.0)

        if self.realizs >= 2:
            centered_variance = (
                self.realiz_cross_products[:, 0] + self.realiz_cross_products[:, 4]
            )
            self.connected_form_factor[:] = (
                centered_variance / (self.realizs - 1) / normalization
            )
        else:
            self.connected_form_factor.fill(0.0)

        self.single_realiz_form_factor[:] = (
            np.abs(self.fourier_amplitude_reference) ** 2 / normalization
        )
        self.form_factor_standard_error[:] = self._compute_form_factor_standard_error()
        self.connected_form_factor_standard_error[:] = (
            self._compute_connected_form_factor_standard_error()
        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.form_factor.fill(0)
        self.connected_form_factor.fill(0)
        self.single_realiz_form_factor.fill(0)
        self.form_factor_standard_error.fill(np.nan)
        self.connected_form_factor_standard_error.fill(np.nan)

        super().reset_statistics()

    def compute_moment_contributions(self, levels: RealFloat1DSeries, /) -> None:
        if levels.ndim != 1 or len(levels) == 0 or (not np.all(np.isfinite(levels))):
            raise ValueError("Form-factor levels must be a nonempty finite vector.")

        if self.gaussian_window_width is None:
            weights = np.ones(len(levels))
            amplitude_scale = len(levels)
            diagonal_weight = 1.0
        else:
            weights = np.exp(-0.5 * (levels / self.gaussian_window_width) ** 2)
            amplitude_scale = self.dimension
            diagonal_weight = float(cast(float, np.sum(weights**2))) / self.dimension

        object.__setattr__(
            self,
            "diagonal_weight_sum",
            self.diagonal_weight_sum + diagonal_weight,
        )

        for start in range(0, len(self.times), self.time_chunk_size):
            stop = min(start + self.time_chunk_size, len(self.times))
            scaled_times = self.times[start:stop] / self.degeneracy
            amplitude_sum = cast(
                np.ndarray[tuple[int], np.dtype[np.complexfloating]],
                np.sum(
                    weights[:, None] * np.exp(-1j * np.outer(levels, scaled_times)),
                    axis=0,
                ),
            )
            amplitude_contribution = cast(
                np.ndarray[tuple[int], np.dtype[np.complexfloating]],
                amplitude_sum / (amplitude_scale * np.sqrt(self.degeneracy)),
            )
            form_factor_contribution = np.abs(amplitude_contribution) ** 2

            if self.realizs == 0:
                self.fourier_amplitude_reference[start:stop] = amplitude_contribution
            shifted_amplitude = (
                amplitude_contribution - self.fourier_amplitude_reference[start:stop]
            )

            realiz_features = np.column_stack(
                (
                    shifted_amplitude.real,
                    shifted_amplitude.imag,
                    np.abs(shifted_amplitude) ** 2,
                    np.full(stop - start, diagonal_weight),
                ),
            )
            update_realization_cross_products(
                realiz_features,
                self.realiz_feature_mean[start:stop],
                self.realiz_cross_products[start:stop],
                self.realizs,
            )
            self.first_moment[start:stop] += amplitude_contribution
            self.second_moment[start:stop] += form_factor_contribution

        object.__setattr__(self, "realizs", self.realizs + 1)
        self.reset_statistics()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(FormFactorsData, contribution)
        if contribution.realizs > 0:
            if self.realizs == 0:
                self.fourier_amplitude_reference[:] = (
                    contribution.fourier_amplitude_reference
                )
            reference_difference = (
                contribution.fourier_amplitude_reference
                - self.fourier_amplitude_reference
            )

            feature_transformation = np.broadcast_to(
                np.eye(4),
                (self.num_times, 4, 4),
            ).copy()
            feature_transformation[:, 2, 0] = 2 * reference_difference.real
            feature_transformation[:, 2, 1] = 2 * reference_difference.imag
            feature_offset = np.column_stack(
                (
                    reference_difference.real,
                    reference_difference.imag,
                    np.abs(reference_difference) ** 2,
                    np.zeros(self.num_times),
                ),
            )

            translated_feature_mean = cast(
                np.ndarray[tuple[int, int], np.dtype[np.floating]],
                np.einsum(
                    "tij,tj->ti",
                    feature_transformation,
                    contribution.realiz_feature_mean,
                )
                + feature_offset,
            )
            row_indices, column_indices = np.triu_indices(4)

            contribution_products = np.zeros((self.num_times, 4, 4))
            contribution_products[:, row_indices, column_indices] = (
                contribution.realiz_cross_products
            )
            contribution_products[:, column_indices, row_indices] = (
                contribution.realiz_cross_products
            )
            translated_products = (
                feature_transformation
                @ contribution_products
                @ feature_transformation.transpose(0, 2, 1)
            )

            merge_realization_cross_products(
                self.realiz_feature_mean,
                self.realiz_cross_products,
                self.realizs,
                translated_feature_mean,
                translated_products[:, row_indices, column_indices],
                contribution.realizs,
            )

        object.__setattr__(
            self,
            "diagonal_weight_sum",
            self.diagonal_weight_sum + contribution.diagonal_weight_sum,
        )
        self.first_moment[:] += contribution.first_moment
        self.second_moment[:] += contribution.second_moment
        super().add_data_contribution(contribution)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)

        contribution = cast(FormFactorsData, contribution)
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.dimension,
            contribution.degeneracy,
            contribution.gaussian_window_width,
            contribution.logD_time_support,
            contribution.scale,
            contribution.num_times,
        ) != (
            self.dimension,
            self.degeneracy,
            self.gaussian_window_width,
            self.logD_time_support,
            self.scale,
            self.num_times,
        ):
            raise ValueError(
                f"Form-factor contribution `{self.file_name}` has an incompatible time grid.",
            )

    def _validate_accumulators(self) -> None:
        for array in (self.first_moment, self.fourier_amplitude_reference):
            validate_array(array, shape=(self.num_times,), dtype=np.complexfloating)

        validate_array(self.second_moment, shape=(self.num_times,), dtype=np.floating)
        validate_array(
            self.realiz_feature_mean, shape=(self.num_times, 4), dtype=np.floating
        )
        validate_array(
            self.realiz_cross_products, shape=(self.num_times, 10), dtype=np.floating
        )
        if np.any(self.second_moment < 0) or np.any(
            self.realiz_cross_products[:, (0, 4, 7, 9)] < 0,
        ):
            raise ValueError(
                "Form-factor moments and centered variances must be nonnegative.",
            )

    def _compute_form_factor_standard_error(self) -> RealFloat1DSeries:
        if self.realizs < 2:
            return np.full(self.num_times, np.nan)

        normalization = self._normalization
        real_projection = 2 * self.fourier_amplitude_reference.real / normalization
        imaginary_projection = 2 * self.fourier_amplitude_reference.imag / normalization
        power_projection = np.full(self.num_times, 1 / normalization)
        if self.gaussian_window_width is not None:
            weight_projection = -self.form_factor / normalization
        else:
            weight_projection = np.zeros(self.num_times)

        projection = np.column_stack(
            (
                real_projection,
                imaginary_projection,
                power_projection,
                weight_projection,
            ),
        )
        residual_sum = project_realization_cross_products(
            self.realiz_cross_products,
            projection,
        )

        return np.sqrt(residual_sum / (self.realizs * (self.realizs - 1)))

    def _compute_connected_form_factor_standard_error(self) -> RealFloat1DSeries:
        if self.realizs < 3:
            return np.full(self.num_times, np.nan)

        projection = np.column_stack(
            (
                -2 * self.realiz_feature_mean[:, 0],
                -2 * self.realiz_feature_mean[:, 1],
                np.ones(self.num_times),
                np.zeros(self.num_times),
            ),
        )
        if self.gaussian_window_width is None:
            residual_sum = project_realization_cross_products(
                self.realiz_cross_products,
                projection,
            )
            return np.sqrt(
                self.realizs
                / ((self.realizs - 1) * (self.realizs - 2) ** 2)
                * residual_sum,
            )

        normalization = self._normalization
        projection[:, :3] *= self.realizs / (self.realizs - 1) / normalization
        projection[:, 3] = -self.connected_form_factor / normalization
        residual_sum = project_realization_cross_products(
            self.realiz_cross_products,
            projection,
        )

        return np.sqrt(residual_sum / (self.realizs * (self.realizs - 1)))
