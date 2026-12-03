from typing import ClassVar, cast, override

import attrs
import numpy as np

from ...base_data import Data
from ...histograms import Histogram
from ...statistics import (
    merge_realization_cross_products,
    project_realization_cross_products,
    update_realization_cross_products,
)

WIDTH_SUPPORT: tuple[float, float] = (0.0, 10.0)
WIDTH_NUM_BINS: int = 200
WIDTH_NORMALIZATION: str = "local_weisskopf_v1"


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WidthHistogram(Histogram):
    _statistics: ClassVar[tuple[str, ...]] = (
        *Histogram._statistics,
        "histogram_standard_error",
    )
    width_normalization: str = attrs.field(
        default=WIDTH_NORMALIZATION,
        validator=attrs.validators.in_((WIDTH_NORMALIZATION,)),
    )
    eligible_count: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    excluded_count: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    underflow: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    overflow: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    zero_width_count: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    normalization_reference_digest: str = attrs.field(default="")
    realiz_feature_mean: np.ndarray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros((instance.num_bins, 2)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: np.ndarray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros((instance.num_bins, 3)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    histogram_standard_error: np.ndarray = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw" or self.log_base is not None:
            raise ValueError("Width histograms require raw, linear Weisskopf units.")
        if self.support[0] < 0:
            raise ValueError("Normalized width support must be nonnegative.")
        super().__attrs_post_init__()
        for name, shape in (
            ("realiz_feature_mean", (self.num_bins, 2)),
            ("realiz_cross_products", (self.num_bins, 3)),
        ):
            values = getattr(self, name)
            if values.shape != shape or not np.all(np.isfinite(values)):
                raise ValueError(f"Invalid width histogram accumulator {name}.")
        if int(self.counts.sum()) + self.underflow + self.overflow != self.eligible_count:
            raise ValueError("Width histogram counts do not match eligible poles.")
        object.__setattr__(
            self, "histogram_standard_error", np.full(self.num_bins, np.nan)
        )

    @classmethod
    def create_raw(
        cls,
        *,
        support: tuple[float, float] = WIDTH_SUPPORT,
        num_bins: int = WIDTH_NUM_BINS,
    ) -> WidthHistogram:
        return cls(file_name="width_histogram", support=support, num_bins=num_bins)

    @override
    def add_histogram_contribution(
        self, data: np.ndarray, /, *, excluded_count: int = 0
    ) -> None:
        values = np.atleast_1d(data)
        if (
            values.ndim != 1
            or not np.all(np.isfinite(values))
            or np.any(values < 0)
            or excluded_count < 0
        ):
            raise ValueError("Normalized widths must be finite and nonnegative.")
        indices = np.searchsorted(self.bins, values, side="right") - 1
        valid = (indices >= 0) & (indices < self.num_bins)
        counts = np.bincount(indices[valid], minlength=self.num_bins)
        features = np.column_stack((counts, np.full(self.num_bins, values.size)))
        update_realization_cross_products(
            features, self.realiz_feature_mean, self.realiz_cross_products, self.realizs
        )
        self.counts[:] += counts
        for name, increment in (
            ("eligible_count", values.size),
            ("excluded_count", excluded_count),
            ("underflow", int(np.count_nonzero(indices < 0))),
            ("overflow", int(np.count_nonzero(indices >= self.num_bins))),
            ("zero_width_count", int(np.count_nonzero(values == 0))),
        ):
            object.__setattr__(self, name, getattr(self, name) + increment)
        object.__setattr__(self, "realizs", self.realizs + 1)
        self.reset_statistics()

    @override
    def compute_statistics(self) -> None:
        super().compute_statistics()
        self.histogram_standard_error.fill(np.nan)
        if self.realizs < 2 or self.eligible_count == 0:
            return
        means = self.realiz_feature_mean
        projection = (
            np.column_stack((1 / means[:, 1], -means[:, 0] / means[:, 1] ** 2))
            / np.diff(self.bins)[:, None]
        )
        variance = project_realization_cross_products(
            self.realiz_cross_products, projection
        )
        self.histogram_standard_error[:] = np.sqrt(
            variance / (self.realizs * (self.realizs - 1))
        )

    @override
    def reset_statistics(self) -> None:
        super().reset_statistics()
        self.histogram_standard_error.fill(np.nan)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(WidthHistogram, contribution)
        if (
            self.normalization_reference_digest
            and self.normalization_reference_digest
            != contribution.normalization_reference_digest
        ):
            raise ValueError(
                "Width histograms use different Weisskopf normalization references."
            )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(WidthHistogram, contribution)
        if not self.realizs:
            object.__setattr__(
                self,
                "normalization_reference_digest",
                contribution.normalization_reference_digest,
            )
        merge_realization_cross_products(
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
            contribution.realiz_feature_mean,
            contribution.realiz_cross_products,
            contribution.realizs,
        )
        for name in (
            "eligible_count",
            "excluded_count",
            "underflow",
            "overflow",
            "zero_width_count",
        ):
            object.__setattr__(
                self, name, getattr(self, name) + getattr(contribution, name)
            )
        super().add_data_contribution(contribution)

    @override
    def _compute_histogram(self) -> np.ndarray:
        if self.eligible_count == 0:
            return np.zeros(self.num_bins)
        return self.counts / (self.eligible_count * np.diff(self.bins))
