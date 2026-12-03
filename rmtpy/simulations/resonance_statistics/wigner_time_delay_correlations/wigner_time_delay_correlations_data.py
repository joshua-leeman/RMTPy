from functools import cached_property
from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....grids import to_increasing_energy_grid
from ....validators import is_finite_number
from ...base_data import Data
from ...scattering_correlations.fluctuation_statistics import (
    jackknife_standard_error,
    packed_entry,
    pool_groups,
    to_jackknife_blocks,
)
from ...scattering_diagnostics import initialize_accuracy, reset_accuracy
from ...statistics import (
    merge_realization_cross_products,
    update_realization_cross_products,
)
from ...transmission_coefficients.transmission_prediction import DIAGNOSTIC_COLUMNS
from ..wigner_time_delay.wigner_time_delay_data import (
    FloatVector,
    pointwise_wigner_time_delay,
)

type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type IntegerArray = np.ndarray[tuple[int, ...], np.dtype[np.integer]]


def _messages(values: object) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(str(item) for item in row) for row in np.asarray(values, dtype=str)
    )


def _normalized_covariance(mean: RealArray, products: RealArray, count: int) -> RealArray:
    result = np.full(mean.shape[:-1], np.nan)
    if count < 2:
        return result
    center = mean[..., 2]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        np.divide(
            packed_entry(products, 3, 0, 1) / (count - 1),
            center,
            out=result,
            where=center > 0,
        )
        np.divide(result, center, out=result, where=center > 0)
    result[~np.isfinite(result)] = np.nan
    return result


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WignerTimeDelayCorrelationsData(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "theory_inner_error_estimate",
        "theory_accuracy_status",
        "theory_inner_order_used",
        "theory_inner_evaluations",
        "mean_first",
        "mean_second",
        "mean_delay_at_center",
        "connected_correlation",
        "standard_error",
        "theory_correlation",
        "theory_outer_error",
        "ericson_correlation",
        "ericson_outer_error",
        "theory_transmission_coefficients",
        "theory_transmission_diagnostics",
        "theory_mean_s",
    )
    num_open_channels: int = attrs.field(converter=int, validator=attrs.validators.gt(0))
    center_energy: float = attrs.field(converter=float, validator=is_finite_number)
    mean_level_spacing: float = attrs.field(
        converter=float, validator=(is_finite_number, attrs.validators.gt(0))
    )
    epsilon_over_d: FloatVector = attrs.field(
        converter=to_increasing_energy_grid, repr=False
    )
    theory_epsilon_over_d: FloatVector = attrs.field(
        converter=to_increasing_energy_grid, repr=False
    )
    jackknife_blocks: int = attrs.field(default=16, converter=to_jackknife_blocks)
    estimator: str = attrs.field(
        default="connected_wigner_delay_v1",
        validator=attrs.validators.in_(("connected_wigner_delay_v1",)),
    )
    normalization: str = attrs.field(
        default="unbiased endpoint covariance / measured center mean squared",
        validator=attrs.validators.in_(
            ("unbiased endpoint covariance / measured center mean squared",)
        ),
    )
    group_counts: IntegerArray = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(self.jackknife_blocks, dtype=np.int64), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    group_mean: RealArray = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((self.jackknife_blocks, len(self.epsilon_over_d), 3)),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    group_products: RealArray = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((self.jackknife_blocks, len(self.epsilon_over_d), 6)),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    transmission_theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )
    theory_inner_order: int = attrs.field(default=0, converter=int)
    theory_messages: tuple[tuple[str, ...], ...] = attrs.field(
        default=(), converter=_messages, repr=False
    )
    ericson_messages: tuple[tuple[str, ...], ...] = attrs.field(
        default=(), converter=_messages, repr=False
    )
    theory_backend: str = attrs.field(default="pending", init=False)
    theory_model_identifier: str = attrs.field(default="pending", init=False)
    theory_reference_energy: float = attrs.field(default=0.0, init=False)
    theory_transmission_coefficients: FloatVector = attrs.field(init=False, repr=False)
    theory_mean_s: np.ndarray[tuple[int], np.dtype[np.complexfloating]] = attrs.field(
        init=False, repr=False
    )
    theory_transmission_diagnostics: FloatVector = attrs.field(init=False, repr=False)
    theory_correlation: RealArray = attrs.field(init=False, repr=False)
    theory_outer_error: RealArray = attrs.field(init=False, repr=False)
    ericson_correlation: RealArray = attrs.field(init=False, repr=False)
    ericson_outer_error: RealArray = attrs.field(init=False, repr=False)
    mean_first: FloatVector = attrs.field(init=False, repr=False)
    mean_second: FloatVector = attrs.field(init=False, repr=False)
    mean_delay_at_center: float = attrs.field(default=float("nan"), init=False)
    connected_correlation: FloatVector = attrs.field(init=False, repr=False)
    standard_error: FloatVector = attrs.field(init=False, repr=False)

    theory_inner_error_estimate: np.ndarray = attrs.field(init=False, repr=False)
    theory_accuracy_status: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_order_used: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_evaluations: np.ndarray = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw":
            raise ValueError(
                "Delay correlations use physical energies and local closed-system spacing."
            )
        if (
            self.theory_epsilon_over_d[0] > self.epsilon_over_d[0]
            or self.theory_epsilon_over_d[-1] < self.epsilon_over_d[-1]
        ):
            raise ValueError(
                "The theory separation grid must cover the measurement grid."
            )
        if (
            self.group_counts.shape != (self.jackknife_blocks,)
            or self.group_counts.dtype.kind not in "iu"
            or np.any(self.group_counts < 0)
            or int(self.group_counts.sum()) != self.realizs
        ):
            raise ValueError("Invalid Wigner delay group counts.")
        for name, width in (("group_mean", 3), ("group_products", 6)):
            values = getattr(self, name)
            if values.shape != (
                self.jackknife_blocks,
                len(self.epsilon_over_d),
                width,
            ) or not np.all(np.isfinite(values)):
                raise ValueError(f"Invalid delay correlation accumulator {name}.")
        for name in self._statistics:
            if name == "mean_delay_at_center":
                continue
            shape = (len(self.epsilon_over_d),)
            dtype = float
            if name in (
                "theory_correlation",
                "theory_outer_error",
                "ericson_correlation",
                "ericson_outer_error",
            ):
                shape = (2, len(self.theory_epsilon_over_d))
            elif name in ("theory_transmission_coefficients", "theory_mean_s"):
                shape = (self.num_open_channels,)
                dtype = complex if name == "theory_mean_s" else float
            elif name == "theory_transmission_diagnostics":
                shape = (len(DIAGNOSTIC_COLUMNS),)
            object.__setattr__(self, name, np.full(shape, np.nan, dtype=dtype))
        initialize_accuracy(
            self, "theory", (2, len(self.theory_epsilon_over_d)), work_shape=(2,)
        )

    @cached_property
    def first_energies(self) -> FloatVector:
        return self.center_energy - self.mean_level_spacing * self.epsilon_over_d / 2

    @cached_property
    def second_energies(self) -> FloatVector:
        return self.center_energy + self.mean_level_spacing * self.epsilon_over_d / 2

    @cached_property
    def energies(self) -> FloatVector:
        return np.unique(
            np.r_[self.first_energies, self.second_energies, self.center_energy]
        )

    def add_resonance_contribution(
        self, centers: FloatVector, widths: FloatVector
    ) -> None:
        values = pointwise_wigner_time_delay(
            self.energies, centers, widths, num_open_channels=self.num_open_channels
        )
        self.accumulate_delays(
            values[np.searchsorted(self.energies, self.first_energies)],
            values[np.searchsorted(self.energies, self.second_energies)],
            float(values[np.searchsorted(self.energies, self.center_energy)]),
        )

    def accumulate_delays(
        self, first: FloatVector, second: FloatVector, center: float
    ) -> None:
        first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        if first.shape != self.epsilon_over_d.shape or second.shape != first.shape:
            raise ValueError("Endpoint delays must match the separation grid.")
        features = np.column_stack((first, second, np.full(len(first), center)))
        if not np.all(np.isfinite(features)) or np.any(features < 0):
            raise ValueError("Physical Wigner delays must be finite and nonnegative.")
        group = self.realizs % self.jackknife_blocks
        update_realization_cross_products(
            features,
            self.group_mean[group],
            self.group_products[group],
            int(self.group_counts[group]),
        )
        self.group_counts[group] += 1
        object.__setattr__(self, "realizs", self.realizs + 1)
        self._invalidate_statistics()

    @override
    def compute_statistics(self) -> None:
        mean, products, count = pool_groups(
            self.group_mean, self.group_products, self.group_counts
        )
        if count:
            self.mean_first[:] = mean[:, 0]
            self.mean_second[:] = mean[:, 1]
            object.__setattr__(self, "mean_delay_at_center", float(mean[0, 2]))
        self.connected_correlation[:] = _normalized_covariance(mean, products, count)
        active = np.flatnonzero(self.group_counts)
        if len(active) >= 3:
            replicates = []
            for group in active:
                m, p, n = pool_groups(
                    self.group_mean,
                    self.group_products,
                    self.group_counts,
                    exclude=int(group),
                )
                replicates.append(_normalized_covariance(m, p, n))
            self.standard_error[:] = jackknife_standard_error(
                self.connected_correlation,
                np.asarray(replicates),
                self.group_counts[active],
                count,
            )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        reset_accuracy(self)
        super().reset_statistics()
        for name in (
            "mean_first",
            "mean_second",
            "connected_correlation",
            "standard_error",
        ):
            getattr(self, name).fill(np.nan)
        object.__setattr__(self, "mean_delay_at_center", np.nan)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(WignerTimeDelayCorrelationsData, contribution)
        if any(
            getattr(self, name) != getattr(contribution, name)
            for name in (
                "num_open_channels",
                "center_energy",
                "mean_level_spacing",
                "jackknife_blocks",
                "estimator",
                "normalization",
            )
        ) or any(
            not np.array_equal(getattr(self, name), getattr(contribution, name))
            for name in ("epsilon_over_d", "theory_epsilon_over_d")
        ):
            raise ValueError("Wigner delay correlation settings are incompatible.")

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(WignerTimeDelayCorrelationsData, contribution)
        for source in range(self.jackknife_blocks):
            target = (source + self.realizs) % self.jackknife_blocks
            merge_realization_cross_products(
                self.group_mean[target],
                self.group_products[target],
                int(self.group_counts[target]),
                contribution.group_mean[source],
                contribution.group_products[source],
                int(contribution.group_counts[source]),
            )
            self.group_counts[target] += contribution.group_counts[source]
        super().add_data_contribution(contribution)
