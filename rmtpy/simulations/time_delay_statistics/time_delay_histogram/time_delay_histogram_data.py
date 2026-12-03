import math
from typing import cast, override

import attrs
import numpy as np
from scipy.special import jn_zeros

from ....ensembles import ManyBodyEnsemble
from ....validators import is_finite_number
from ...base_data import Data
from ...histograms import Histogram
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from ...transmission_coefficients.transmission_prediction import (
    MODEL_IDENTIFIER,
    THEORY_BACKENDS,
)

TIME_DELAY_NUM_BINS: int = 100


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayHistogram(Histogram):
    transmission_model_identifier: str = attrs.field(
        default=MODEL_IDENTIFIER, validator=attrs.validators.in_((MODEL_IDENTIFIER,))
    )
    transmission_backend: str = attrs.field(
        default="pending", init=False, validator=attrs.validators.in_(THEORY_BACKENDS)
    )
    quantity: str = attrs.field(
        default="proper", validator=attrs.validators.in_(("proper", "collision"))
    )
    transmission_coefficients: np.ndarray = attrs.field(
        factory=lambda: np.empty(0, dtype=np.float64), converter=np.copy, repr=False
    )
    heisenberg_time: float | None = attrs.field(default=None)
    proper_reference_time_sum: float = attrs.field(default=0.0, converter=float)
    proper_reference_time_count: int = attrs.field(default=0)
    coupling_multiplier: float = attrs.field(
        default=1.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    sample_count: int = attrs.field(
        default=0, validator=(attrs.validators.instance_of(int), attrs.validators.ge(0))
    )
    underflow: int = attrs.field(
        default=0, validator=(attrs.validators.instance_of(int), attrs.validators.ge(0))
    )
    overflow: int = attrs.field(
        default=0, validator=(attrs.validators.instance_of(int), attrs.validators.ge(0))
    )
    rejected_count: int = attrs.field(
        default=0, validator=(attrs.validators.instance_of(int), attrs.validators.ge(0))
    )
    time_delay_sum: float = attrs.field(
        default=0.0,
        converter=float,
        validator=is_finite_number,
        repr=False,
    )
    time_delay_m2: float = attrs.field(
        default=0.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.ge(0.0)),
        repr=False,
    )
    weisskopf_time_sum: float = attrs.field(
        default=0.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.ge(0.0)),
        repr=False,
    )
    weisskopf_time_count: int = attrs.field(
        default=0,
        validator=(attrs.validators.instance_of(int), attrs.validators.ge(0)),
        repr=False,
    )
    scale: float = attrs.field(
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    energy: float = attrs.field(converter=float, validator=is_finite_number)
    energy_index: int = attrs.field(converter=int, validator=attrs.validators.ge(0))

    @classmethod
    def create_raw(
        cls,
        *,
        ensemble: ManyBodyEnsemble,
        energy_index: int,
        energy: float,
        log_range: tuple[float, float] = LOG_D_TIME_SUPPORT,
        num_bins: int = TIME_DELAY_NUM_BINS,
        quantity: str = "proper",
    ) -> TimeDelayHistogram:
        first_bessel_zero = cast(float, jn_zeros(1, 1)[0])
        scale = first_bessel_zero / ensemble.spectral_radius
        support = (
            log_range[0] + math.log(scale, ensemble.dimension),
            log_range[1] + math.log(scale, ensemble.dimension),
        )
        return cls(
            file_name=f"{'collision_time' if quantity == 'collision' else 'time_delay'}_energy_{energy_index}_histogram",
            quantity=quantity,
            support=support,
            log_base=ensemble.dimension,
            num_bins=num_bins,
            energy_index=energy_index,
            energy=energy,
            scale=scale,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        ensemble: ManyBodyEnsemble,
        energy_index: int,
        energy: float,
        unfolding: str,
        polynomial_degree: int | None = None,
        log_range: tuple[float, float] = LOG_D_UNFOLDED_TIME_SUPPORT,
        num_bins: int = TIME_DELAY_NUM_BINS,
        quantity: str = "proper",
    ) -> TimeDelayHistogram:
        scale = 2 * np.pi
        support = (
            log_range[0] + math.log(scale, ensemble.dimension),
            log_range[1] + math.log(scale, ensemble.dimension),
        )
        suffix = f"_degree_{polynomial_degree}" if polynomial_degree is not None else ""
        return cls(
            file_name=f"{'collision_time' if quantity == 'collision' else 'time_delay'}_energy_{energy_index}_histogram_"
            + f"{unfolding}_unfolded{suffix}",
            quantity=quantity,
            support=support,
            log_base=ensemble.dimension,
            num_bins=num_bins,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
            energy_index=energy_index,
            energy=energy,
            scale=scale,
        )

    @property
    def mean_time_delay(self) -> float | None:
        count = self.sample_count - self.rejected_count
        return self.time_delay_sum / count if count else None

    @property
    def mean_time_delay_standard_error(self) -> float | None:
        count = self.sample_count - self.rejected_count
        return (
            math.sqrt(self.time_delay_m2 / (count * (count - 1))) if count > 1 else None
        )

    def _merged_time_delay_m2(self, count: int, total: float, m2: float) -> float:
        previous_count = self.sample_count - self.rejected_count
        result = self.time_delay_m2 + m2
        if previous_count and count:
            difference = total / count - self.time_delay_sum / previous_count
            result += (
                difference
                * difference
                * (previous_count / (previous_count + count))
                * count
            )
        if not math.isfinite(result):
            raise ValueError("Time-delay centered second moment must be finite.")
        return result

    @property
    def weisskopf_time(self) -> float | None:
        if not self.weisskopf_time_count:
            return None
        return self.weisskopf_time_sum / self.weisskopf_time_count

    @property
    def reference_time(self) -> float | None:
        if self.quantity == "collision":
            return self.weisskopf_time
        if not self.proper_reference_time_count:
            return None
        return self.proper_reference_time_sum / self.proper_reference_time_count

    @property
    def mean_transmission(self) -> float | None:
        values = self.transmission_coefficients
        if not values.size or not np.all(np.isfinite(values)):
            return None
        return float(np.mean(values))

    def prepare_reference(
        self,
        *,
        transmissions: np.ndarray,
        heisenberg_time: float | None,
        backend: str = "pending",
    ) -> None:
        if self.realizs:
            raise ValueError("References must be prepared before sampling.")
        if backend not in THEORY_BACKENDS:
            raise ValueError("Unsupported transmission reference backend.")
        values = np.array(transmissions, dtype=np.float64, copy=True)
        values.flags.writeable = False
        object.__setattr__(self, "transmission_coefficients", values)
        object.__setattr__(self, "heisenberg_time", heisenberg_time)
        object.__setattr__(self, "transmission_backend", backend)
        self._validate_accumulators()

    @override
    def restore(self, saved_data: Data, /) -> None:
        if not isinstance(saved_data, TimeDelayHistogram):
            raise TypeError("Expected time-delay histogram data.")
        self._adopt_reference_configuration(saved_data)
        super().restore(saved_data)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(TimeDelayHistogram, contribution)
        if (
            self.quantity != contribution.quantity
            or self.transmission_model_identifier
            != contribution.transmission_model_identifier
            or self.transmission_backend != contribution.transmission_backend
            or self.heisenberg_time != contribution.heisenberg_time
            or not np.array_equal(
                self.transmission_coefficients,
                contribution.transmission_coefficients,
                equal_nan=True,
            )
        ):
            raise ValueError("Delay histogram quantity or theory metadata differ.")
        if contribution.coupling_multiplier != self.coupling_multiplier:
            raise ValueError(
                "Time-delay contributions have different coupling multipliers."
            )
        if (contribution.energy_index, contribution.energy, contribution.scale) != (
            self.energy_index,
            self.energy,
            self.scale,
        ):
            raise ValueError("Time-delay contribution has incompatible energy or scale.")

    @override
    def add_histogram_contribution(
        self,
        data: np.ndarray,
        /,
        *,
        rejected_count: int = 0,
        weisskopf_time: float | None = None,
        proper_reference_time: float | None = None,
    ) -> None:
        if (
            isinstance(rejected_count, bool)
            or not isinstance(rejected_count, int)
            or rejected_count < 0
        ):
            raise ValueError("Rejected count must be a nonnegative integer.")
        values = np.atleast_1d(data)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Histogram samples must be a finite vector.")
        total = float(np.sum(values, dtype=np.float64))
        if not math.isfinite(self.time_delay_sum + total):
            raise ValueError("Time-delay sum must be finite.")
        centered = np.asarray(values, dtype=np.float64)
        if values.size:
            centered = centered - total / values.size
        m2 = self._merged_time_delay_m2(
            values.size, total, float(np.sum(centered**2, dtype=np.float64))
        )
        super().add_histogram_contribution(values)
        object.__setattr__(
            self,
            "time_delay_sum",
            self.time_delay_sum + total,
        )
        object.__setattr__(self, "time_delay_m2", m2)
        object.__setattr__(
            self, "sample_count", self.sample_count + values.size + rejected_count
        )
        object.__setattr__(
            self,
            "underflow",
            self.underflow + int(np.count_nonzero(values < self.bins[0])),
        )
        object.__setattr__(
            self,
            "overflow",
            self.overflow + int(np.count_nonzero(values >= self.bins[-1])),
        )
        object.__setattr__(self, "rejected_count", self.rejected_count + rejected_count)
        for prefix, value in (
            ("weisskopf_time", weisskopf_time),
            ("proper_reference_time", proper_reference_time),
        ):
            if value is not None and math.isfinite(value) and value > 0:
                object.__setattr__(
                    self, prefix + "_sum", getattr(self, prefix + "_sum") + value
                )
                object.__setattr__(
                    self, prefix + "_count", getattr(self, prefix + "_count") + 1
                )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        if not isinstance(contribution, TimeDelayHistogram):
            raise TypeError("Expected time-delay histogram data.")
        self._adopt_reference_configuration(contribution)
        m2 = self._merged_time_delay_m2(
            contribution.sample_count - contribution.rejected_count,
            contribution.time_delay_sum,
            contribution.time_delay_m2,
        )
        if not math.isfinite(self.time_delay_sum + contribution.time_delay_sum):
            raise ValueError("Time-delay sum must be finite.")
        super().add_data_contribution(contribution)
        object.__setattr__(self, "time_delay_m2", m2)
        contribution = cast(TimeDelayHistogram, contribution)
        for name in (
            "sample_count",
            "underflow",
            "overflow",
            "rejected_count",
            "time_delay_sum",
            "weisskopf_time_sum",
            "weisskopf_time_count",
            "proper_reference_time_sum",
            "proper_reference_time_count",
        ):
            object.__setattr__(
                self, name, getattr(self, name) + getattr(contribution, name)
            )

    def _adopt_reference_configuration(self, contribution: TimeDelayHistogram) -> None:
        if self.realizs or self.transmission_coefficients.size:
            return
        Data.validate_contribution(self, contribution)
        if (
            self.quantity != contribution.quantity
            or self.log_base != contribution.log_base
            or self.num_bins != contribution.num_bins
            or self.energy_index != contribution.energy_index
            or self.energy != contribution.energy
            or self.scale != contribution.scale
            or self.coupling_multiplier != contribution.coupling_multiplier
            or self.support != contribution.support
        ):
            raise ValueError("Delay histogram reference configurations differ.")
        attrs.validate(contribution)
        contribution._validate_accumulators()
        values = contribution.transmission_coefficients.copy()
        values.flags.writeable = False
        object.__setattr__(self, "transmission_coefficients", values)
        object.__setattr__(self, "heisenberg_time", contribution.heisenberg_time)
        object.__setattr__(
            self, "transmission_backend", contribution.transmission_backend
        )

    @override
    def _validate_accumulators(self) -> None:
        super()._validate_accumulators()
        if (
            self.log_base is None
            or not np.all(np.isfinite(self.bins))
            or np.any(self.bins <= 0)
            or np.any(np.diff(self.bins) <= 0)
        ):
            raise ValueError(
                "Delay histograms require logarithmic bins with finite, positive, increasing edges."
            )
        transmissions = self.transmission_coefficients
        if (
            transmissions.ndim != 1
            or np.any(np.isinf(transmissions))
            or np.any(
                np.isfinite(transmissions) & ((transmissions < 0) | (transmissions > 1))
            )
        ):
            raise ValueError(
                "Channel transmissions must be a vector in [0, 1] or unavailable."
            )
        if self.heisenberg_time is not None and (
            not math.isfinite(self.heisenberg_time) or self.heisenberg_time <= 0
        ):
            raise ValueError(
                "Heisenberg time must be finite and positive when available."
            )
        counters = (self.sample_count, self.underflow, self.overflow, self.rejected_count)
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in counters):
            raise ValueError("Delay sample counters must be nonnegative integers.")
        if (
            int(self.counts.sum()) + self.underflow + self.overflow + self.rejected_count
            != self.sample_count
        ):
            raise ValueError("Delay sample counters do not account for all samples.")
        if not math.isfinite(self.time_delay_sum) or (
            self.sample_count == self.rejected_count and self.time_delay_sum != 0.0
        ):
            raise ValueError("Time-delay sum is inconsistent with accepted samples.")
        if (
            not math.isfinite(self.time_delay_m2)
            or self.time_delay_m2 < 0.0
            or (self.sample_count - self.rejected_count < 2 and self.time_delay_m2 != 0.0)
        ):
            raise ValueError("Time-delay centered second moment is inconsistent.")
        for caption, total, count in (
            ("Weisskopf", self.weisskopf_time_sum, self.weisskopf_time_count),
            (
                "Proper-delay",
                self.proper_reference_time_sum,
                self.proper_reference_time_count,
            ),
        ):
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or not 0 <= count <= self.realizs
                or not math.isfinite(total)
                or total < 0
                or (count == 0) != (total == 0)
            ):
                raise ValueError(f"{caption} reference sum and count are inconsistent.")

    @override
    def _compute_histogram(self) -> np.ndarray:
        if not self.sample_count:
            return np.zeros(self.num_bins, dtype=np.float64)
        return self.counts / (self.sample_count * np.diff(self.bins))
