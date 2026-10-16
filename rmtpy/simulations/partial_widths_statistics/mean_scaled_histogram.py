from typing import ClassVar, cast, override

import attrs
import numpy as np

from ...validators import is_finite_number
from ..base_data import Data
from ..histograms import Histogram


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class MeanScaledHistogram(Histogram):
    _statistics: ClassVar[tuple[str, ...]] = ("average_width", "bins", "histogram")

    state_index: int = attrs.field(converter=int, validator=attrs.validators.ge(0))
    sample_sum: float = attrs.field(
        default=0.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.ge(0.0)),
        repr=False,
    )

    average_width: float = attrs.field(
        default=float("nan"),
        init=False,
        repr=False,
        validator=attrs.validators.instance_of(float),
    )
    _raw_bins: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        bins = self.bins.copy()
        bins.flags.writeable = False
        object.__setattr__(self, "_raw_bins", bins)

    @override
    def compute_statistics(self) -> None:
        average = self.sample_sum / self.realizs if self.realizs else 0.0
        if self.realizs and average <= 0.0:
            raise ValueError("Average width must be positive.")

        bins = self._raw_bins.copy()
        if self.realizs:
            bins /= average
        bins.flags.writeable = False

        object.__setattr__(self, "average_width", average)
        object.__setattr__(self, "bins", bins)
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        super().reset_statistics()
        object.__setattr__(self, "average_width", float("nan"))
        bins = self._raw_bins.copy()
        bins.flags.writeable = False
        object.__setattr__(self, "bins", bins)

    @property
    def index(self) -> tuple[int, ...]:
        return (self.state_index,)

    @override
    def add_histogram_contribution(
        self,
        data: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> None:
        values = np.atleast_1d(data)
        if values.size != 1 or not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(
                "A width contribution must contain one finite nonnegative value.",
            )

        sample_sum = self.sample_sum + float(np.sum(values))
        if not np.isfinite(sample_sum):
            raise ValueError("Width sum must be finite.")

        self._accumulate_counts(values, bins=self._raw_bins)
        object.__setattr__(self, "sample_sum", sample_sum)
        object.__setattr__(self, "realizs", self.realizs + 1)
        self.reset_statistics()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(MeanScaledHistogram, contribution)
        sample_sum = self.sample_sum + contribution.sample_sum
        if not np.isfinite(sample_sum):
            raise ValueError("Width sum must be finite.")

        super().add_data_contribution(contribution)
        object.__setattr__(self, "sample_sum", sample_sum)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(MeanScaledHistogram, contribution)
        if contribution.state_index != self.state_index:
            raise ValueError("Width contribution has an incompatible state index.")
