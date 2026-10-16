import math
from typing import ClassVar, cast, override

import attrs
import numpy as np

from ..density import compute_histogram
from ..grids import (
    Support,
    array_of_floats,
    compute_bin_centers,
    is_support,
    to_support_pair,
)
from ..validators import is_finite_number, validate_array
from .base_data import Data
from .statistics import (
    merge_realization_cross_products,
    project_realization_cross_products,
    update_realization_cross_products,
)

DEFAULT_NUM_BINS: int = 100


def _create_histogram_counts(
    histogram: Histogram,
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    return np.zeros(histogram.num_bins, dtype=np.int64)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class Histogram(Data):
    _statistics: ClassVar[tuple[str, ...]] = ("histogram",)

    support: Support = attrs.field(
        converter=to_support_pair,
        validator=is_support,
    )
    log_base: float | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(float),
        validator=attrs.validators.optional((is_finite_number, attrs.validators.gt(1.0))),
    )
    num_bins: int = attrs.field(
        default=DEFAULT_NUM_BINS,
        validator=(attrs.validators.instance_of(int), attrs.validators.gt(0)),
        repr=False,
    )

    counts: np.ndarray[tuple[int], np.dtype[np.int64]] = attrs.field(
        default=attrs.Factory(_create_histogram_counts, takes_self=True),
        converter=np.copy,
        repr=False,
    )

    bins: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )
    histogram: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )

    def __attrs_post_init__(self) -> None:
        bins = array_of_floats(
            support=self.support,
            num_pts=self.num_bins + 1,
            log_base=self.log_base,
        )
        bins.flags.writeable = False
        object.__setattr__(self, "bins", bins)
        object.__setattr__(
            self, "histogram", np.full(self.num_bins, 0.0, dtype=np.float64)
        )

        self._validate_accumulators()

    def _validate_accumulators(self) -> None:
        validate_array(self.counts, shape=(self.num_bins,), dtype=np.integer)
        if np.any(self.counts < 0):
            raise ValueError("Histogram counts must be nonnegative.")

    @override
    def compute_statistics(self) -> None:
        self.histogram[:] = self._compute_histogram()

        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.histogram.fill(0.0)

        super().reset_statistics()

    def _compute_histogram(self) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        if np.sum(self.counts) == 0:
            return np.zeros(self.num_bins, dtype=np.float64)

        return compute_histogram(self.counts, bins=self.bins)

    def add_histogram_contribution(
        self,
        data: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> None:
        values = np.atleast_1d(data)
        self._accumulate_counts(values, bins=self.bins)
        object.__setattr__(self, "realizs", self.realizs + 1)
        self.reset_statistics()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(Histogram, contribution)
        self.counts[:] += contribution.counts
        super().add_data_contribution(contribution)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(Histogram, contribution)
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.support != self.support
            or contribution.log_base != self.log_base
            or contribution.num_bins != self.num_bins
        ):
            raise ValueError(
                f"Histogram contribution `{self.file_name}` has an incompatible grid.",
            )

    def _accumulate_counts(
        self,
        values: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        bins: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> None:
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Histogram samples must be a finite vector.")

        indices = np.searchsorted(bins, values, side="right") - 1
        valid = (indices >= 0) & (indices < self.num_bins)
        np.add.at(self.counts, indices[valid], 1)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CoefficientsHistogram(Histogram):
    coefficient_name: ClassVar[str]
    _statistics: ClassVar[tuple[str, ...]] = (
        *Histogram._statistics,
        "average_coefficient",
    )

    degree: int = attrs.field(converter=int, validator=attrs.validators.ge(1))
    dimension: int = attrs.field(converter=int, validator=attrs.validators.ge(1))
    sample_sum: float = attrs.field(
        default=0.0,
        converter=float,
        validator=is_finite_number,
        repr=False,
    )
    sample_count: int = attrs.field(
        default=0,
        converter=int,
        validator=attrs.validators.ge(0),
        repr=False,
    )
    underflow: int = attrs.field(
        default=0,
        converter=int,
        validator=attrs.validators.ge(0),
        repr=False,
    )
    overflow: int = attrs.field(
        default=0,
        converter=int,
        validator=attrs.validators.ge(0),
        repr=False,
    )

    average_coefficient: float | None = attrs.field(
        default=None,
        init=False,
        repr=False,
        validator=attrs.validators.optional(
            (attrs.validators.instance_of(float), is_finite_number),
        ),
    )

    @classmethod
    def create[HistogramType: CoefficientsHistogram](
        cls: type[HistogramType],
        *,
        degree: int,
        dimension: int,
    ) -> HistogramType:
        if degree < 1 or dimension < 1:
            raise ValueError("Coefficient degree and dimension must be positive.")

        half_width = (degree + 1) / math.sqrt(dimension)

        return cls(
            file_name=f"{cls.coefficient_name}_coeff_{degree}_histogram",
            degree=degree,
            dimension=dimension,
            support=(-half_width, half_width),
            num_bins=max(DEFAULT_NUM_BINS, math.ceil(math.sqrt(dimension))),
        )

    @override
    def compute_statistics(self) -> None:
        average = self.sample_sum / self.sample_count if self.sample_count else None
        object.__setattr__(self, "average_coefficient", average)
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        super().reset_statistics()
        object.__setattr__(self, "average_coefficient", None)

    @override
    def add_histogram_contribution(
        self,
        data: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> None:
        values = np.atleast_1d(data)
        sample_sum = self.sample_sum + float(np.sum(values, dtype=np.float64))
        if not np.isfinite(sample_sum):
            raise ValueError("Coefficient sum must be finite.")

        super().add_histogram_contribution(values)
        object.__setattr__(self, "sample_sum", sample_sum)
        object.__setattr__(self, "sample_count", self.sample_count + values.size)

        lower_edge = float(cast(np.floating, self.bins[0]))
        underflow_count = int(np.count_nonzero(values < lower_edge))
        object.__setattr__(
            self,
            "underflow",
            self.underflow + underflow_count,
        )

        upper_edge = float(cast(np.floating, self.bins[-1]))
        overflow_count = int(np.count_nonzero(values >= upper_edge))
        object.__setattr__(
            self,
            "overflow",
            self.overflow + overflow_count,
        )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(CoefficientsHistogram, contribution)
        sample_sum = self.sample_sum + contribution.sample_sum
        if not np.isfinite(sample_sum):
            raise ValueError("Coefficient sum must be finite.")

        super().add_data_contribution(contribution)
        object.__setattr__(self, "sample_sum", sample_sum)
        object.__setattr__(
            self,
            "sample_count",
            self.sample_count + contribution.sample_count,
        )
        object.__setattr__(self, "underflow", self.underflow + contribution.underflow)
        object.__setattr__(self, "overflow", self.overflow + contribution.overflow)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(CoefficientsHistogram, contribution)
        if contribution.degree != self.degree or contribution.dimension != self.dimension:
            raise ValueError(
                "Coefficient contribution has incompatible scientific settings.",
            )


def finalized_coefficient_means(
    histograms: tuple[CoefficientsHistogram, ...],
    *,
    max_degree: int,
) -> np.ndarray[tuple[int], np.dtype[np.float64]] | None:
    if not histograms:
        return None

    by_degree = {histogram.degree: histogram for histogram in histograms}
    if len(by_degree) != len(histograms) or set(by_degree) != set(
        range(1, max_degree + 1),
    ):
        raise ValueError(
            "Coefficient results must cover every configured degree exactly once.",
        )

    means = [by_degree[degree].average_coefficient for degree in range(1, max_degree + 1)]
    if any(mean is None for mean in means):
        return None

    return np.array([1.0, *means], dtype=np.float64)


def _create_histogram2d_counts(
    histogram: Histogram2D,
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    return np.zeros((histogram.x_num_bins, histogram.y_num_bins), dtype=np.int64)


def _create_histogram2d_realiz_feature_mean(
    histogram: Histogram2D,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    return np.zeros((histogram.x_num_bins, 2))


def _create_histogram2d_realiz_cross_products(
    histogram: Histogram2D,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    return np.zeros((histogram.x_num_bins, 3))


def _create_histogram2d_occupied_realiz_counts(
    histogram: Histogram2D,
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    return np.zeros(histogram.x_num_bins, dtype=np.int64)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class Histogram2D(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "histogram",
        "selected_observation_counts",
        "conditional_average_vertical_values",
        "conditional_average_vertical_values_standard_error",
    )

    x_support: Support = attrs.field(converter=to_support_pair, validator=is_support)
    x_log_base: float | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(float),
        validator=attrs.validators.optional((is_finite_number, attrs.validators.gt(1.0))),
    )
    x_num_bins: int = attrs.field(
        default=DEFAULT_NUM_BINS,
        validator=(attrs.validators.instance_of(int), attrs.validators.gt(0)),
        repr=False,
    )
    y_support: Support = attrs.field(converter=to_support_pair, validator=is_support)
    y_log_base: float | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(float),
        validator=attrs.validators.optional((is_finite_number, attrs.validators.gt(1.0))),
    )
    y_num_bins: int = attrs.field(
        default=DEFAULT_NUM_BINS,
        validator=(attrs.validators.instance_of(int), attrs.validators.gt(0)),
        repr=False,
    )

    counts: np.ndarray[tuple[int, int], np.dtype[np.int64]] = attrs.field(
        default=attrs.Factory(_create_histogram2d_counts, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_feature_mean: np.ndarray[tuple[int, int], np.dtype[np.floating]] = attrs.field(
        default=attrs.Factory(
            _create_histogram2d_realiz_feature_mean,
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: np.ndarray[tuple[int, int], np.dtype[np.floating]] = (
        attrs.field(
            default=attrs.Factory(
                _create_histogram2d_realiz_cross_products,
                takes_self=True,
            ),
            converter=np.copy,
            repr=False,
        )
    )
    occupied_realiz_counts: np.ndarray[tuple[int], np.dtype[np.int64]] = attrs.field(
        default=attrs.Factory(
            _create_histogram2d_occupied_realiz_counts,
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )

    x_bins: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )
    y_bins: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )
    histogram: np.ndarray[tuple[int, int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )
    selected_observation_counts: np.ndarray[tuple[int], np.dtype[np.int64]] = attrs.field(
        init=False,
        repr=False,
    )
    conditional_average_vertical_values: np.ndarray[tuple[int], np.dtype[np.floating]] = (
        attrs.field(
            init=False,
            repr=False,
        )
    )
    conditional_average_vertical_values_standard_error: np.ndarray[
        tuple[int], np.dtype[np.floating]
    ] = attrs.field(
        init=False,
        repr=False,
    )

    def __attrs_post_init__(self) -> None:
        bins = array_of_floats(
            support=self.x_support,
            num_pts=self.x_num_bins + 1,
            log_base=self.x_log_base,
        )
        bins.flags.writeable = False
        object.__setattr__(self, "x_bins", bins)

        bins = array_of_floats(
            support=self.y_support,
            num_pts=self.y_num_bins + 1,
            log_base=self.y_log_base,
        )
        bins.flags.writeable = False
        object.__setattr__(self, "y_bins", bins)
        object.__setattr__(
            self,
            "histogram",
            np.full((self.x_num_bins, self.y_num_bins), 0.0, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "selected_observation_counts",
            np.full(self.x_num_bins, 0, dtype=np.int64),
        )

        object.__setattr__(
            self,
            "conditional_average_vertical_values",
            np.full(self.x_num_bins, np.nan, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "conditional_average_vertical_values_standard_error",
            np.full(self.x_num_bins, np.nan, dtype=np.float64),
        )

        self._validate_accumulators()

    def _validate_accumulators(self) -> None:
        validate_array(
            self.counts,
            shape=(self.x_num_bins, self.y_num_bins),
            dtype=np.integer,
        )
        validate_array(
            self.realiz_feature_mean,
            shape=(self.x_num_bins, 2),
            dtype=np.floating,
        )
        validate_array(
            self.realiz_cross_products,
            shape=(self.x_num_bins, 3),
            dtype=np.floating,
        )
        validate_array(
            self.occupied_realiz_counts,
            shape=(self.x_num_bins,),
            dtype=np.integer,
        )
        if (
            np.any(self.counts < 0)
            or np.any(self.occupied_realiz_counts < 0)
            or np.any(self.occupied_realiz_counts > self.realizs)
            or np.any(self.realiz_cross_products[:, (0, 2)] < 0)
        ):
            raise ValueError("Histogram counts or centered variances are invalid.")

    @override
    def compute_statistics(self) -> None:
        self.histogram[:] = self._compute_histogram()
        self.selected_observation_counts[:] = np.sum(self.counts, axis=1)
        vertical_sum = self.counts @ compute_bin_centers(self.y_bins)
        _ = np.divide(
            vertical_sum,
            self.selected_observation_counts,
            out=self.conditional_average_vertical_values,
            where=self.selected_observation_counts > 0,
        )
        self.conditional_average_vertical_values[
            self.selected_observation_counts == 0
        ] = np.nan

        errors = self.conditional_average_vertical_values_standard_error
        errors.fill(np.nan)
        if self.realizs >= 2:
            supported = (self.selected_observation_counts > 0) & (
                self.occupied_realiz_counts >= 2
            )
            projection = np.column_stack(
                (
                    np.ones(self.x_num_bins),
                    -np.nan_to_num(self.conditional_average_vertical_values),
                ),
            )
            residual_sum = project_realization_cross_products(
                self.realiz_cross_products,
                projection,
            )
            errors[supported] = (
                np.sqrt(self.realizs / (self.realizs - 1) * residual_sum[supported])
                / self.selected_observation_counts[supported]
            )

        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.histogram.fill(0)
        self.selected_observation_counts.fill(0)
        self.conditional_average_vertical_values.fill(np.nan)
        self.conditional_average_vertical_values_standard_error.fill(np.nan)

        super().reset_statistics()

    def _compute_histogram(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        total = np.sum(self.counts)
        if total == 0:
            return np.zeros_like(self.counts, dtype=np.float64)

        return self.counts / (
            total * np.outer(np.diff(self.x_bins), np.diff(self.y_bins))
        )

    def add_histogram_contribution(
        self,
        *,
        x_data: np.ndarray[tuple[int], np.dtype[np.floating]],
        y_data: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> None:
        if (
            x_data.ndim != 1
            or x_data.shape != y_data.shape
            or (not (np.all(np.isfinite(x_data)) and np.all(np.isfinite(y_data))))
        ):
            raise ValueError("2-D histogram samples must be matching finite vectors.")

        x_indices = np.searchsorted(self.x_bins, x_data, side="right") - 1
        y_indices = np.searchsorted(self.y_bins, y_data, side="right") - 1
        valid = (
            (x_indices >= 0)
            & (x_indices < self.x_num_bins)
            & (y_indices >= 0)
            & (y_indices < self.y_num_bins)
        )
        realization_counts = np.bincount(x_indices[valid], minlength=self.x_num_bins)
        vertical_sums = np.bincount(
            x_indices[valid],
            weights=compute_bin_centers(self.y_bins)[y_indices[valid]],
            minlength=self.x_num_bins,
        )
        realization_features = np.asarray(
            np.column_stack((vertical_sums, realization_counts)),
            dtype=np.float64,
        )

        update_realization_cross_products(
            realization_features,
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
        )
        self.occupied_realiz_counts[:] += realization_counts > 0
        np.add.at(self.counts, (x_indices[valid], y_indices[valid]), 1)
        object.__setattr__(self, "realizs", self.realizs + 1)
        self.reset_statistics()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(Histogram2D, contribution)
        merge_realization_cross_products(
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
            contribution.realiz_feature_mean,
            contribution.realiz_cross_products,
            contribution.realizs,
        )
        self.counts[:] += contribution.counts
        self.occupied_realiz_counts[:] += contribution.occupied_realiz_counts
        super().add_data_contribution(contribution)

    def compute_average_x_curve(
        self,
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.floating]],
        np.ndarray[tuple[int], np.dtype[np.floating]],
    ]:
        return (
            compute_bin_centers(self.x_bins),
            self.conditional_average_vertical_values,
        )

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(Histogram2D, contribution)
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.x_support,
            contribution.x_log_base,
            contribution.x_num_bins,
            contribution.y_support,
            contribution.y_log_base,
            contribution.y_num_bins,
        ) != (
            self.x_support,
            self.x_log_base,
            self.x_num_bins,
            self.y_support,
            self.y_log_base,
            self.y_num_bins,
        ):
            raise ValueError(
                f"2-D histogram contribution `{self.file_name}` has an incompatible grid.",
            )
