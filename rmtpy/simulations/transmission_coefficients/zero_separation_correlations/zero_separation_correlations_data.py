from collections.abc import Iterable
from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....grids import to_increasing_energy_grid
from ....scattering import ChannelIndices, RealSeries
from ....validators import is_finite_number, validate_array
from ...base_data import Data
from ...correlation_statistics import (
    connected_covariance,
    correlation_features,
    correlation_standard_errors,
    to_correlation_indices,
)
from ...scattering_diagnostics import initialize_accuracy, reset_accuracy
from ...statistics import (
    merge_realization_cross_products,
    update_realization_cross_products,
)
from ..transmission_prediction import DIAGNOSTIC_COLUMNS, MODEL_IDENTIFIER

type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]


def _create_feature_mean(data: ZeroSeparationCorrelationsData) -> RealArray:
    return np.zeros((*data.component_shape, 6))


def _create_cross_products(data: ZeroSeparationCorrelationsData) -> RealArray:
    return np.zeros((*data.component_shape, 21))


def _to_messages(
    values: Iterable[Iterable[Iterable[str]]],
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    return tuple(
        tuple(tuple(str(note) for note in row) for row in rows) for rows in values
    )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ZeroSeparationCorrelationsData(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "theory_inner_error_estimate",
        "theory_accuracy_status",
        "theory_inner_order_used",
        "theory_inner_evaluations",
        "connected_correlation",
        "real_standard_error",
        "imag_standard_error",
        "theory_correlation",
        "theory_outer_error",
        "theory_mean_s",
        "theory_transmission_coefficients",
        "theory_diagnostics",
    )

    transmission_theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )
    coupling_multiplier: float = attrs.field(
        default=1.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    energies: RealSeries = attrs.field(converter=to_increasing_energy_grid, repr=False)
    theory_energies: RealSeries = attrs.field(
        converter=to_increasing_energy_grid, repr=False
    )
    num_open_channels: int = attrs.field(
        validator=(attrs.validators.instance_of(int), attrs.validators.gt(0))
    )
    correlation_indices: tuple[ChannelIndices, ...] = attrs.field(
        converter=to_correlation_indices
    )
    realiz_feature_mean: RealArray = attrs.field(
        default=attrs.Factory(_create_feature_mean, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: RealArray = attrs.field(
        default=attrs.Factory(_create_cross_products, takes_self=True),
        converter=np.copy,
        repr=False,
    )
    connected_correlation: ComplexArray = attrs.field(init=False, repr=False)
    real_standard_error: RealArray = attrs.field(init=False, repr=False)
    imag_standard_error: RealArray = attrs.field(init=False, repr=False)
    theory_correlation: ComplexArray = attrs.field(init=False, repr=False)
    theory_outer_error: RealArray = attrs.field(init=False, repr=False)
    theory_mean_s: ComplexArray = attrs.field(init=False, repr=False)
    theory_transmission_coefficients: RealArray = attrs.field(init=False, repr=False)
    theory_diagnostics: RealArray = attrs.field(init=False, repr=False)
    theory_model_identifier: str = attrs.field(
        default=MODEL_IDENTIFIER, validator=attrs.validators.in_((MODEL_IDENTIFIER,))
    )
    theory_backend: str = attrs.field(init=False, default="pending")
    theory_inner_order: int = attrs.field(default=0, converter=int)
    theory_messages: tuple[tuple[tuple[str, ...], ...], ...] = attrs.field(
        default=(),
        converter=_to_messages,
        repr=False,
    )

    theory_inner_error_estimate: np.ndarray = attrs.field(init=False, repr=False)
    theory_accuracy_status: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_order_used: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_evaluations: np.ndarray = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw" or self.polynomial_degree is not None:
            raise ValueError(
                "Scattering measurements require raw data without a polynomial degree."
            )
        if any(
            index >= self.num_open_channels
            for row in self.correlation_indices
            for index in row
        ):
            raise ValueError("Correlation indices are outside the channel space.")
        if (
            self.theory_energies[0] > self.energies[0]
            or self.theory_energies[-1] < self.energies[-1]
        ):
            raise ValueError("The theory grid must cover the Monte Carlo energy range.")
        layouts = (
            (
                ("connected_correlation", "real_standard_error", "imag_standard_error"),
                self.component_shape,
            ),
            (("theory_correlation", "theory_outer_error"), self.theory_shape),
            (
                ("theory_mean_s", "theory_transmission_coefficients"),
                (self.num_open_channels, len(self.theory_energies)),
            ),
            (
                ("theory_diagnostics",),
                (len(self.theory_energies), len(DIAGNOSTIC_COLUMNS)),
            ),
        )
        for names, shape in layouts:
            for name in names:
                dtype = (
                    np.complex128
                    if name
                    in ("connected_correlation", "theory_correlation", "theory_mean_s")
                    else np.float64
                )
                object.__setattr__(self, name, np.full(shape, np.nan, dtype=dtype))
        initialize_accuracy(
            self, "theory", self.theory_shape, work_shape=(2, len(self.theory_energies))
        )
        self._validate_accumulators()

    @property
    def component_shape(self) -> tuple[int, int]:
        return len(self.correlation_indices), len(self.energies)

    @property
    def theory_shape(self) -> tuple[int, int, int]:
        return 2, len(self.correlation_indices), len(self.theory_energies)

    def accumulate_scattering(self, matrices: ComplexArray, /) -> None:
        validate_array(
            matrices,
            shape=(len(self.energies), self.num_open_channels, self.num_open_channels),
            dtype=np.complexfloating,
        )
        for component, (a, b, c, d) in enumerate(self.correlation_indices):
            update_realization_cross_products(
                correlation_features(matrices[:, a, b], matrices[:, c, d]),
                self.realiz_feature_mean[component],
                self.realiz_cross_products[component],
                self.realizs,
            )
        object.__setattr__(self, "realizs", self.realizs + 1)
        self._invalidate_statistics()

    @override
    def compute_statistics(self) -> None:
        self.connected_correlation[:] = connected_covariance(
            self.realiz_cross_products, self.realizs
        )
        for component in range(len(self.correlation_indices)):
            self.real_standard_error[component], self.imag_standard_error[component] = (
                correlation_standard_errors(
                    self.realiz_feature_mean[component],
                    self.realiz_cross_products[component],
                    self.realizs,
                )
            )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        reset_accuracy(self)
        for name in self._statistics:
            cast(RealArray | ComplexArray, getattr(self, name)).fill(
                0 if getattr(self, name).dtype.kind in "iu" else np.nan
            )
        object.__setattr__(self, "theory_backend", "pending")
        object.__setattr__(self, "theory_inner_order", 0)
        object.__setattr__(self, "theory_messages", ())
        super().reset_statistics()

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(ZeroSeparationCorrelationsData, contribution)
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.coupling_multiplier != self.coupling_multiplier
            or contribution.num_open_channels != self.num_open_channels
            or contribution.correlation_indices != self.correlation_indices
            or contribution.theory_model_identifier != self.theory_model_identifier
            or not np.array_equal(contribution.energies, self.energies)
            or not np.array_equal(contribution.theory_energies, self.theory_energies)
        ):
            raise ValueError(
                "Correlation contribution has incompatible channels or energies."
            )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(ZeroSeparationCorrelationsData, contribution)
        for component in range(len(self.correlation_indices)):
            merge_realization_cross_products(
                self.realiz_feature_mean[component],
                self.realiz_cross_products[component],
                self.realizs,
                contribution.realiz_feature_mean[component],
                contribution.realiz_cross_products[component],
                contribution.realizs,
            )
        super().add_data_contribution(contribution)

    def _validate_accumulators(self) -> None:
        validate_array(
            self.realiz_feature_mean, shape=(*self.component_shape, 6), dtype=np.floating
        )
        validate_array(
            self.realiz_cross_products,
            shape=(*self.component_shape, 21),
            dtype=np.floating,
        )
        if np.any(self.realiz_cross_products[..., (0, 6, 11, 15, 18, 20)] < 0):
            raise ValueError("Scattering centered variances must be nonnegative.")
        if self.theory_messages and (
            len(self.theory_messages) != 2
            or any(len(rows) != self.theory_shape[1] for rows in self.theory_messages)
            or any(
                len(row) != self.theory_shape[2]
                for rows in self.theory_messages
                for row in rows
            )
        ):
            raise ValueError(
                "Theory messages must follow the reference, component, and energy axes."
            )
