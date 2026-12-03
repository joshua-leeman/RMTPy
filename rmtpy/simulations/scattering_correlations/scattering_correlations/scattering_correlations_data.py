from collections.abc import Callable, Iterable
from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....compounds.base_compound import MatrixFloatFunction
from ....scattering import (
    ChannelIndices,
    ComplexSeries,
    RealSeries,
    to_absorption,
)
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
    SCATTERING_ESTIMATOR,
    merge_complex_variance,
    merge_realization_cross_products,
    transmission_estimates,
    update_complex_variance,
    update_realization_cross_products,
)
from ...transmission_coefficients.transmission_prediction import DIAGNOSTIC_COLUMNS
from ..coordinates import to_weisskopf_grid
from ..fluctuation_statistics import (
    ComplexArray,
    IntegerArray,
    RealArray,
    inelastic_statistics,
    jackknife_standard_error,
    pool_groups,
    to_inelastic_indices,
    to_jackknife_blocks,
)

type RealTensor = np.ndarray[tuple[int, int, int], np.dtype[np.floating]]
type ComplexTensor = np.ndarray[tuple[int, int, int], np.dtype[np.complexfloating]]
type RealComponents = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexComponents = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]


def _to_messages(
    theories: Iterable[Iterable[Iterable[str]]],
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    return tuple(
        tuple(tuple(str(note) for note in row) for row in rows) for rows in theories
    )


def _convert_inelastic_indices(
    values: Iterable[tuple[int, int]] | None, data: attrs.AttrsInstance
) -> tuple[tuple[int, int], ...]:
    if not isinstance(data, ScatteringCorrelationsData):
        raise TypeError("Expected scattering correlation data.")
    if values is not None:
        return to_inelastic_indices(values)
    return tuple(
        dict.fromkeys(
            pair
            for a, b, c, d in data.correlation_indices
            for pair in ((a, b), (c, d))
            if pair[0] != pair[1]
        )
    )


def _create_inelastic_means(data: ScatteringCorrelationsData) -> RealArray:
    return np.zeros((data.jackknife_blocks, *data.inelastic_shape, 6))


def _create_inelastic_cross_products(data: ScatteringCorrelationsData) -> RealArray:
    return np.zeros((data.jackknife_blocks, *data.inelastic_shape, 21))


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ScatteringCorrelationsData(Data):
    # These define the experiment and must survive recomputing sample statistics.
    _sampling_fields: ClassVar[tuple[str, ...]] = (
        "theory_weisskopf_estimate",
        "physical_separations",
        "theory_physical_separations",
        "theory_mean_s",
        "theory_transmission_coefficients",
        "theory_transmission_diagnostics",
        "theory_backend",
        "theory_model_identifier",
        "theory_reference_energy",
        "transmission_theory_computed",
    )

    transmission_theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    _statistics: ClassVar[tuple[str, ...]] = (
        "theory_inner_error_estimate",
        "theory_accuracy_status",
        "theory_inner_order_used",
        "theory_inner_evaluations",
        "theory_inelastic_inner_error_estimate",
        "theory_inelastic_accuracy_status",
        "theory_inelastic_inner_order_used",
        "physical_separations",
        "theory_physical_separations",
        "mean_s",
        "transmission_coefficients",
        "transmission_coefficients_plugin",
        "connected_correlation",
        "real_standard_error",
        "imag_standard_error",
        "theory_correlation",
        "theory_outer_error",
        "theory_inelastic_correlation",
        "theory_cross_section_correlation",
        "theory_inelastic_outer_error",
        "inelastic_correlation",
        "anomalous_correlation",
        "cross_section_correlation",
        "gaussian_cross_section",
        "gaussian_cross_section_plugin",
        "non_gaussian_residual",
        "non_gaussian_residual_plugin",
        "cross_section_standard_error",
        "non_gaussian_standard_error",
        "theory_mean_s",
        "theory_transmission_coefficients",
        "theory_transmission_diagnostics",
    )

    coupling_multiplier: float = attrs.field(
        default=1.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    statistics_method_identifier: str = attrs.field(
        default=SCATTERING_ESTIMATOR,
        validator=attrs.validators.in_((SCATTERING_ESTIMATOR,)),
    )

    theory_weisskopf_estimate: float = attrs.field(default=float("nan"), init=False)
    physical_separations: RealSeries = attrs.field(init=False, repr=False)
    theory_physical_separations: RealSeries = attrs.field(init=False, repr=False)

    num_open_channels: int = attrs.field(converter=int, validator=attrs.validators.gt(0))
    correlation_indices: tuple[ChannelIndices, ...] = attrs.field(
        converter=to_correlation_indices
    )
    epsilon_over_gamma_w: RealSeries = attrs.field(
        converter=to_weisskopf_grid, repr=False
    )
    theory_epsilon_over_gamma_w: RealSeries = attrs.field(
        converter=to_weisskopf_grid, repr=False
    )
    center_energy: float = attrs.field(converter=float, validator=is_finite_number)
    mean_level_spacing: float = attrs.field(
        converter=float, validator=(is_finite_number, attrs.validators.gt(0))
    )
    absorption: float = attrs.field(default=0.0, converter=to_absorption)
    inelastic_indices: tuple[tuple[int, int], ...] = attrs.field(
        default=None,
        converter=cast(
            Callable[[Iterable[tuple[int, int]] | None], tuple[tuple[int, int], ...]],
            attrs.Converter(_convert_inelastic_indices, takes_self=True),
        ),
    )
    jackknife_blocks: int = attrs.field(default=16, converter=to_jackknife_blocks)
    group_counts: IntegerArray = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(self.jackknife_blocks, dtype=np.int64), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    group_inelastic_mean: RealArray = attrs.field(
        default=attrs.Factory(
            _create_inelastic_means,
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    group_inelastic_products: RealArray = attrs.field(
        default=attrs.Factory(
            _create_inelastic_cross_products,
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    theory_inelastic_correlation: ComplexArray = attrs.field(init=False, repr=False)
    theory_cross_section_correlation: RealArray = attrs.field(init=False, repr=False)
    theory_inelastic_outer_error: RealArray = attrs.field(init=False, repr=False)
    inelastic_correlation: ComplexArray = attrs.field(init=False, repr=False)
    anomalous_correlation: ComplexArray = attrs.field(init=False, repr=False)
    cross_section_correlation: RealArray = attrs.field(init=False, repr=False)
    gaussian_cross_section: RealArray = attrs.field(init=False, repr=False)
    gaussian_cross_section_plugin: RealArray = attrs.field(init=False, repr=False)
    non_gaussian_residual: RealArray = attrs.field(init=False, repr=False)
    non_gaussian_residual_plugin: RealArray = attrs.field(init=False, repr=False)
    cross_section_standard_error: RealArray = attrs.field(init=False, repr=False)
    non_gaussian_standard_error: RealArray = attrs.field(init=False, repr=False)

    scattering_diagonal_sum: ComplexSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(self.num_open_channels, dtype=np.complex128),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    scattering_diagonal_mean: ComplexSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(self.num_open_channels, complex), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    scattering_diagonal_norm_sum: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(self.num_open_channels), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    realiz_feature_mean: RealTensor = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(
                (len(self.correlation_indices), len(self.epsilon_over_gamma_w), 6)
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: RealTensor = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(
                (len(self.correlation_indices), len(self.epsilon_over_gamma_w), 21)
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    theory_inner_order: int = attrs.field(default=0, converter=int, repr=False)
    theory_messages: tuple[tuple[tuple[str, ...], ...], ...] = attrs.field(
        default=(),
        converter=_to_messages,
        repr=False,
    )
    theory_inelastic_messages: tuple[tuple[tuple[str, ...], ...], ...] = attrs.field(
        default=(), converter=_to_messages, repr=False
    )
    theory_mean_s: ComplexSeries = attrs.field(init=False, repr=False)
    theory_transmission_coefficients: RealSeries = attrs.field(init=False, repr=False)
    theory_transmission_diagnostics: RealSeries = attrs.field(init=False, repr=False)
    theory_model_identifier: str = attrs.field(default="pending", init=False)
    theory_backend: str = attrs.field(default="pending", init=False)
    theory_reference_energy: float = attrs.field(default=0.0, init=False)
    mean_s: ComplexSeries = attrs.field(init=False, repr=False)
    transmission_coefficients: RealSeries = attrs.field(init=False, repr=False)
    transmission_coefficients_plugin: RealSeries = attrs.field(init=False, repr=False)
    connected_correlation: ComplexComponents = attrs.field(init=False, repr=False)
    real_standard_error: RealComponents = attrs.field(init=False, repr=False)
    imag_standard_error: RealComponents = attrs.field(init=False, repr=False)
    theory_correlation: ComplexTensor = attrs.field(init=False, repr=False)
    theory_outer_error: RealTensor = attrs.field(init=False, repr=False)

    theory_inner_error_estimate: np.ndarray = attrs.field(init=False, repr=False)
    theory_accuracy_status: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_order_used: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_evaluations: np.ndarray = attrs.field(init=False, repr=False)
    theory_inelastic_inner_error_estimate: np.ndarray = attrs.field(
        init=False, repr=False
    )
    theory_inelastic_accuracy_status: np.ndarray = attrs.field(init=False, repr=False)
    theory_inelastic_inner_order_used: np.ndarray = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw" or self.polynomial_degree is not None:
            raise ValueError(
                "Scattering measurements require raw data without a polynomial degree."
            )
        if any(
            index >= self.num_open_channels
            for pair in self.inelastic_indices
            for index in pair
        ):
            raise ValueError("Inelastic indices are outside the channel space.")
        if any(
            not 0 <= index < self.num_open_channels
            for indices in self.correlation_indices
            for index in indices
        ):
            raise ValueError("Correlation indices are outside the channel space.")
        if (
            self.theory_epsilon_over_gamma_w[0] > self.epsilon_over_gamma_w[0]
            or self.theory_epsilon_over_gamma_w[-1] < self.epsilon_over_gamma_w[-1]
        ):
            raise ValueError(
                "The theory grid must cover the Monte Carlo separation range."
            )
        complex_statistics = {
            "mean_s",
            "theory_mean_s",
            "connected_correlation",
            "theory_correlation",
            "theory_inelastic_correlation",
            "inelastic_correlation",
            "anomalous_correlation",
        }
        layouts = (
            (
                (
                    "theory_inelastic_correlation",
                    "theory_cross_section_correlation",
                    "theory_inelastic_outer_error",
                ),
                self.theory_inelastic_shape,
            ),
            (
                (
                    "mean_s",
                    "transmission_coefficients",
                    "transmission_coefficients_plugin",
                    "theory_mean_s",
                    "theory_transmission_coefficients",
                ),
                (self.num_open_channels,),
            ),
            (("theory_transmission_diagnostics",), (len(DIAGNOSTIC_COLUMNS),)),
            (
                (
                    "connected_correlation",
                    "real_standard_error",
                    "imag_standard_error",
                ),
                self.component_shape,
            ),
            (
                (
                    "theory_correlation",
                    "theory_outer_error",
                ),
                self.theory_shape,
            ),
            (
                (
                    "inelastic_correlation",
                    "anomalous_correlation",
                    "cross_section_correlation",
                    "gaussian_cross_section",
                    "gaussian_cross_section_plugin",
                    "non_gaussian_residual",
                    "non_gaussian_residual_plugin",
                    "cross_section_standard_error",
                    "non_gaussian_standard_error",
                ),
                self.inelastic_shape,
            ),
        )
        for names, shape in layouts:
            for name in names:
                dtype = np.complex128 if name in complex_statistics else np.float64
                fill = (
                    0
                    if name in ("mean_s", "transmission_coefficients_plugin")
                    else np.nan
                )
                object.__setattr__(self, name, np.full(shape, fill, dtype))
        initialize_accuracy(self, "theory", self.theory_shape, work_shape=(2,))
        initialize_accuracy(self, "theory_inelastic", self.theory_inelastic_shape)
        object.__setattr__(
            self, "physical_separations", np.full(len(self.epsilon_over_gamma_w), np.nan)
        )
        object.__setattr__(
            self,
            "theory_physical_separations",
            np.full(len(self.theory_epsilon_over_gamma_w), np.nan),
        )
        self._validate_accumulators()

    @property
    def weisskopf_width(self) -> float:
        return self.mean_level_spacing * self.theory_weisskopf_estimate

    @property
    def first_indices(self) -> np.ndarray:
        return np.arange(len(self.epsilon_over_gamma_w) - 1, -1, -1)

    @property
    def second_indices(self) -> np.ndarray:
        return np.arange(
            len(self.epsilon_over_gamma_w) - 1, 2 * len(self.epsilon_over_gamma_w) - 1
        )

    @property
    def center_index(self) -> int:
        return len(self.epsilon_over_gamma_w) - 1

    @property
    def inelastic_shape(self) -> tuple[int, int]:
        return len(self.inelastic_indices), len(self.epsilon_over_gamma_w)

    @property
    def theory_inelastic_shape(self) -> tuple[int, int, int]:
        return 2, len(self.inelastic_indices), len(self.theory_epsilon_over_gamma_w)

    @property
    def component_shape(self) -> tuple[int, int]:
        return len(self.correlation_indices), len(self.epsilon_over_gamma_w)

    @property
    def theory_shape(self) -> tuple[int, int, int]:
        return 2, len(self.correlation_indices), len(self.theory_epsilon_over_gamma_w)

    def accumulate_scattering(
        self,
        matrices: MatrixFloatFunction,
        /,
        *,
        first_indices: IntegerArray,
        second_indices: IntegerArray,
        center_index: int,
        num_energies: int,
    ) -> None:
        validate_array(
            matrices,
            shape=(num_energies, self.num_open_channels, self.num_open_channels),
            dtype=np.complexfloating,
        )
        group = self.realizs % self.jackknife_blocks
        update_complex_variance(
            np.diagonal(matrices[center_index]),
            self.scattering_diagonal_mean,
            self.scattering_diagonal_norm_sum,
            self.realizs,
        )
        self.scattering_diagonal_sum[:] += np.diagonal(matrices[center_index, :, :])
        for component, (a, b, c, d) in enumerate(self.correlation_indices):
            first, second = matrices[first_indices, a, b], matrices[second_indices, c, d]
            features = correlation_features(first, second)
            update_realization_cross_products(
                features,
                self.realiz_feature_mean[component, :, :],
                self.realiz_cross_products[component, :, :],
                self.realizs,
            )
        for pair, (a, b) in enumerate(self.inelastic_indices):
            first = np.asarray(matrices[first_indices, a, b], dtype=np.complex128)
            second = np.asarray(matrices[second_indices, a, b], dtype=np.complex128)
            features = np.column_stack(
                (
                    first.real,
                    first.imag,
                    second.real,
                    second.imag,
                    np.abs(first) ** 2,
                    np.abs(second) ** 2,
                )
            )
            update_realization_cross_products(
                features,
                self.group_inelastic_mean[group, pair].reshape(features.shape),
                self.group_inelastic_products[group, pair].reshape(len(features), -1),
                int(self.group_counts[group]),
            )
        self.group_counts[group] += 1
        object.__setattr__(self, "realizs", self.realizs + 1)
        self._invalidate_statistics()

    @override
    def compute_statistics(self) -> None:
        if self.realizs:
            self.mean_s[:] = self.scattering_diagonal_mean
        self.transmission_coefficients[:], self.transmission_coefficients_plugin[:] = (
            transmission_estimates(
                self.mean_s, self.scattering_diagonal_norm_sum, self.realizs
            )
        )
        self.connected_correlation[:] = connected_covariance(
            self.realiz_cross_products, self.realizs
        )
        for component in range(len(self.correlation_indices)):
            self.real_standard_error[component], self.imag_standard_error[component] = (
                correlation_standard_errors(
                    self.realiz_feature_mean[component, :, :],
                    self.realiz_cross_products[component, :, :],
                    self.realizs,
                )
            )
        self._compute_fluctuations()
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        reset_accuracy(self)
        for name in self._statistics:
            if name in self._sampling_fields:
                continue
            cast(
                RealComponents | ComplexComponents | RealTensor | ComplexTensor,
                getattr(self, name),
            ).fill(0 if getattr(self, name).dtype.kind in "iub" else np.nan)
        self.mean_s.fill(0)
        self.transmission_coefficients_plugin.fill(0)
        object.__setattr__(self, "theory_inner_order", 0)
        object.__setattr__(self, "theory_messages", ())
        object.__setattr__(self, "theory_inelastic_messages", ())

        super().reset_statistics()

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(ScatteringCorrelationsData, contribution)
        if contribution.coupling_multiplier != self.coupling_multiplier:
            raise ValueError("Data contributions have different coupling multipliers.")
        if np.isfinite(self.theory_weisskopf_estimate):
            for name in self._sampling_fields:
                left, right = getattr(self, name), getattr(contribution, name)
                equal = (
                    np.array_equal(left, right, equal_nan=True)
                    if isinstance(left, np.ndarray)
                    else left == right
                )
                if not equal:
                    raise ValueError(
                        "Scattering contributions have different sampling references or physical probes."
                    )
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.absorption != self.absorption
            or contribution.statistics_method_identifier
            != self.statistics_method_identifier
            or contribution.inelastic_indices != self.inelastic_indices
            or contribution.jackknife_blocks != self.jackknife_blocks
            or contribution.num_open_channels != self.num_open_channels
            or contribution.correlation_indices != self.correlation_indices
            or contribution.center_energy != self.center_energy
            or contribution.mean_level_spacing != self.mean_level_spacing
            or not np.array_equal(
                contribution.epsilon_over_gamma_w, self.epsilon_over_gamma_w
            )
            or not np.array_equal(
                contribution.theory_epsilon_over_gamma_w, self.theory_epsilon_over_gamma_w
            )
        ):
            raise ValueError(
                "Scattering contribution has incompatible channels or energies."
            )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(ScatteringCorrelationsData, contribution)
        if not np.isfinite(self.theory_weisskopf_estimate):
            for name in self._sampling_fields:
                value = getattr(contribution, name)
                object.__setattr__(
                    self, name, value.copy() if isinstance(value, np.ndarray) else value
                )
        merge_complex_variance(
            self.scattering_diagonal_mean,
            self.scattering_diagonal_norm_sum,
            self.realizs,
            contribution.scattering_diagonal_mean,
            contribution.scattering_diagonal_norm_sum,
            contribution.realizs,
        )
        for component in range(len(self.correlation_indices)):
            merge_realization_cross_products(
                self.realiz_feature_mean[component, :, :],
                self.realiz_cross_products[component, :, :],
                self.realizs,
                contribution.realiz_feature_mean[component, :, :],
                contribution.realiz_cross_products[component, :, :],
                contribution.realizs,
            )
        for source in range(self.jackknife_blocks):
            target = (source + self.realizs) % self.jackknife_blocks
            merge_realization_cross_products(
                self.group_inelastic_mean[target].reshape(-1, 6),
                self.group_inelastic_products[target].reshape(-1, 21),
                int(self.group_counts[target]),
                contribution.group_inelastic_mean[source].reshape(-1, 6),
                contribution.group_inelastic_products[source].reshape(-1, 21),
                int(contribution.group_counts[source]),
            )
            self.group_counts[target] += contribution.group_counts[source]
        self.scattering_diagonal_sum[:] += contribution.scattering_diagonal_sum
        super().add_data_contribution(contribution)

    def group_summary(
        self, kind: str, exclude: int = -1
    ) -> tuple[RealArray, RealArray, int]:
        return pool_groups(
            getattr(self, f"group_{kind}_mean"),
            getattr(self, f"group_{kind}_products"),
            self.group_counts,
            exclude,
        )

    def _validate_accumulators(self) -> None:
        validate_array(
            self.group_counts, shape=(self.jackknife_blocks,), dtype=np.integer
        )
        if (
            np.any(self.group_counts < 0)
            or int(np.sum(self.group_counts)) != self.realizs
        ):
            raise ValueError("Realization group counts do not match the data count.")
        validate_array(
            self.group_inelastic_mean,
            shape=(self.jackknife_blocks, *self.inelastic_shape, 6),
            dtype=np.floating,
        )
        validate_array(
            self.group_inelastic_products,
            shape=(self.jackknife_blocks, *self.inelastic_shape, 21),
            dtype=np.floating,
        )
        if np.any(self.group_inelastic_products[..., (0, 6, 11, 15, 18, 20)] < 0):
            raise ValueError("Grouped centered variances must be nonnegative.")
        validate_array(
            self.scattering_diagonal_sum,
            shape=(self.num_open_channels,),
            dtype=np.complexfloating,
        )
        validate_array(
            self.scattering_diagonal_mean,
            shape=(self.num_open_channels,),
            dtype=np.complexfloating,
        )
        validate_array(
            self.scattering_diagonal_norm_sum,
            shape=(self.num_open_channels,),
            dtype=np.floating,
        )
        if np.any(self.scattering_diagonal_norm_sum < 0):
            raise ValueError("Scattering centered variances must be nonnegative.")
        validate_array(
            self.realiz_feature_mean, shape=(*self.component_shape, 6), dtype=np.floating
        )
        validate_array(
            self.realiz_cross_products,
            shape=(*self.component_shape, 21),
            dtype=np.floating,
        )
        if np.any(self.realiz_cross_products[:, :, (0, 6, 11, 15, 18, 20)] < 0):
            raise ValueError("Scattering centered variances must be nonnegative.")
        for messages, shape in (
            (self.theory_messages, self.theory_shape),
            (self.theory_inelastic_messages, self.theory_inelastic_shape),
        ):
            if messages and (
                len(messages) != shape[0]
                or any(len(rows) != shape[1] for rows in messages)
                or any(len(row) != shape[2] for rows in messages for row in rows)
            ):
                raise ValueError(
                    "Theory messages must follow their reference, component, and energy axes."
                )

    def _fluctuation_values(
        self, exclude: int = -1
    ) -> dict[str, RealArray | ComplexArray]:
        mean, products, count = self.group_summary("inelastic", exclude)
        return inelastic_statistics(mean, products, count)

    def _compute_fluctuations(self) -> None:
        values = self._fluctuation_values()
        for name, value in values.items():
            getattr(self, name)[:] = value
        groups = np.flatnonzero(self.group_counts)
        if len(groups) < 3:
            return
        replicates = [self._fluctuation_values(int(group)) for group in groups]
        error_names = {
            "cross_section_correlation": "cross_section_standard_error",
            "non_gaussian_residual": "non_gaussian_standard_error",
        }
        for name, error in error_names.items():
            getattr(self, error)[:] = jackknife_standard_error(
                cast(RealArray, values[name]),
                np.asarray(
                    [replicate[name] for replicate in replicates], dtype=np.float64
                ),
                self.group_counts[groups],
                self.realizs,
            )
