import operator
from collections.abc import Iterable
from typing import ClassVar, Protocol, cast, override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...validators import is_finite_number, validate_array
from ..base_data import Data
from ..scattering_diagnostics import initialize_accuracy, reset_accuracy
from ..statistics import (
    ENHANCEMENT_ESTIMATOR,
    jackknife_standard_error,
    jackknife_statistics,
    merge_complex_variance,
    merge_realization_cross_products,
    transmission_estimates,
    update_complex_variance,
    update_realization_cross_products,
)
from ..statistics import (
    to_jackknife_blocks as to_jackknife_blocks,
)
from ..transmission_coefficients.transmission_prediction import DIAGNOSTIC_COLUMNS
from .couplings import (
    ChannelPairs,
    theory_coupling_grid,
    to_channel_pairs,
    to_coupling_alphas,
    to_coupling_multipliers,
    to_inner_order,
)
from .elastic_enhancement_factor_theory import (
    RealArray,
    RealSeries,
    _enhancement_ratio,
    positive_tolerance,
    to_ericson_t,
)

type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]
type IntegerArray = np.ndarray[tuple[int, ...], np.dtype[np.integer]]


class _SimulationContext(Protocol):
    @property
    def compound(self) -> CompoundEnsemble: ...

    @property
    def coupling_multipliers(self) -> RealSeries: ...

    @property
    def coupling_alphas(self) -> RealSeries: ...

    @property
    def channel_pairs(self) -> ChannelPairs: ...

    @property
    def mean_level_spacing(self) -> float: ...

    @property
    def jackknife_blocks(self) -> int: ...

    @property
    def ericson_t(self) -> RealSeries | None: ...

    @property
    def theory_coupling_multipliers(self) -> RealSeries | None: ...

    @property
    def theory_inner_order(self) -> int: ...

    @property
    def theory_inner_mode(self) -> str: ...

    @property
    def theory_max_inner_order(self) -> int | None: ...

    @property
    def theory_on_nonconvergence(self) -> str: ...

    @property
    def theory_atol(self) -> float: ...

    @property
    def theory_rtol(self) -> float: ...


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ElasticEnhancementFactorData(Data):
    transmission_theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    _statistics: ClassVar[tuple[str, ...]] = (
        "theory_elastic_inner_error_estimate",
        "theory_elastic_accuracy_status",
        "theory_elastic_inner_order_used",
        "theory_inelastic_inner_error_estimate",
        "theory_inelastic_accuracy_status",
        "theory_inelastic_inner_order_used",
        "theory_inner_evaluations",
        "mean_s",
        "transmission_coefficients",
        "transmission_coefficients_plugin",
        "elastic_variance",
        "inelastic_variance",
        "enhancement_factor",
        "enhancement_factor_plugin",
        "enhancement_bias_estimate",
        "enhancement_standard_error",
        "total_transmission",
        "total_transmission_plugin",
        "total_transmission_standard_error",
        "ericson_enhancement",
        "ericson_absolute_error",
        "theory_mean_s",
        "theory_transmission_coefficients",
        "theory_transmission_diagnostics",
        "theory_total_transmission",
        "theory_elastic_variance",
        "theory_inelastic_variance",
        "theory_elastic_outer_error",
        "theory_inelastic_outer_error",
        "theory_enhancement",
    )

    num_open_channels: int = attrs.field(converter=int, validator=attrs.validators.ge(2))
    statistics_method_identifier: str = attrs.field(
        default=ENHANCEMENT_ESTIMATOR,
        validator=attrs.validators.in_((ENHANCEMENT_ESTIMATOR,)),
    )
    coupling_multipliers: RealSeries = attrs.field(converter=to_coupling_multipliers)
    coupling_alphas: RealSeries = attrs.field(converter=to_coupling_alphas)
    channel_pairs: ChannelPairs = attrs.field(
        default=((0, 1),), converter=to_channel_pairs
    )
    mean_level_spacing: float = attrs.field(
        default=1.0, converter=float, validator=(is_finite_number, attrs.validators.gt(0))
    )
    jackknife_blocks: int = attrs.field(default=16, converter=to_jackknife_blocks)
    ericson_t: RealSeries = attrs.field(converter=to_ericson_t, repr=False)
    theory_coupling_multipliers: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda instance: theory_coupling_grid(
                None,
                sampled=instance.coupling_multipliers,
                baseline_alpha=float(
                    instance.coupling_alphas[0]
                    - 2 * np.log10(instance.coupling_multipliers[0])
                ),
            ),
            takes_self=True,
        ),
        converter=to_coupling_multipliers,
    )
    theory_coupling_alphas: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda instance: (
                instance.coupling_alphas[0]
                + 2
                * np.log10(
                    instance.theory_coupling_multipliers
                    / instance.coupling_multipliers[0]
                )
            ),
            takes_self=True,
        ),
        converter=to_coupling_alphas,
    )
    theory_inner_order: int = attrs.field(
        default=64, converter=to_inner_order, validator=attrs.validators.ge(8)
    )
    ericson_dyson_indices: tuple[int, ...] = attrs.field(
        default=(1, 2),
        converter=lambda values: tuple(operator.index(value) for value in values),
    )
    theory_inner_mode: str = attrs.field(
        default="auto", validator=attrs.validators.in_(("auto", "fixed"))
    )
    theory_max_inner_order: int | None = attrs.field(default=None)
    theory_on_nonconvergence: str = attrs.field(
        default="warn", validator=attrs.validators.in_(("warn", "raise"))
    )
    theory_atol: float = attrs.field(default=1e-9, converter=positive_tolerance)
    theory_rtol: float = attrs.field(default=1e-8, converter=positive_tolerance)

    group_counts: IntegerArray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros(instance.jackknife_blocks, np.int64),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    group_diagonal_mean: ComplexArray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros(
                (
                    instance.jackknife_blocks,
                    instance.num_multipliers,
                    instance.num_open_channels,
                ),
                complex,
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    group_diagonal_norm_sum: RealArray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros(
                (
                    instance.jackknife_blocks,
                    instance.num_multipliers,
                    instance.num_open_channels,
                )
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    group_amplitude_mean: RealArray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros(
                (
                    instance.jackknife_blocks,
                    instance.num_multipliers,
                    len(instance.channel_pairs),
                    6,
                )
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    group_amplitude_products: RealArray = attrs.field(
        default=attrs.Factory(
            lambda instance: np.zeros(
                (
                    instance.jackknife_blocks,
                    instance.num_multipliers,
                    len(instance.channel_pairs),
                    21,
                )
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    theory_mean_s: ComplexArray = attrs.field(init=False, repr=False)
    theory_transmission_coefficients: RealArray = attrs.field(init=False, repr=False)
    theory_transmission_diagnostics: RealArray = attrs.field(init=False, repr=False)
    theory_total_transmission: RealSeries = attrs.field(init=False, repr=False)
    theory_elastic_variance: RealArray = attrs.field(init=False, repr=False)
    theory_inelastic_variance: RealArray = attrs.field(init=False, repr=False)
    theory_elastic_outer_error: RealArray = attrs.field(init=False, repr=False)
    theory_inelastic_outer_error: RealArray = attrs.field(init=False, repr=False)
    theory_enhancement: RealArray = attrs.field(init=False, repr=False)
    theory_model_identifier: str = attrs.field(default="pending", init=False)
    theory_backend: str = attrs.field(default="pending", init=False)
    theory_elastic_messages: tuple[tuple[tuple[tuple[str, ...], ...], ...], ...] = (
        attrs.field(
            default=(),
            converter=lambda rows: tuple(
                tuple(
                    tuple(tuple(str(x) for x in pair) for pair in row) for row in theory
                )
                for theory in rows
            ),
            repr=False,
        )
    )
    theory_inelastic_messages: tuple[tuple[tuple[str, ...], ...], ...] = attrs.field(
        default=(),
        converter=lambda rows: tuple(
            tuple(tuple(str(x) for x in row) for row in theory) for theory in rows
        ),
        repr=False,
    )
    mean_s: ComplexArray = attrs.field(init=False, repr=False)
    transmission_coefficients: RealArray = attrs.field(init=False, repr=False)
    transmission_coefficients_plugin: RealArray = attrs.field(init=False, repr=False)
    elastic_variance: RealArray = attrs.field(init=False, repr=False)
    inelastic_variance: RealArray = attrs.field(init=False, repr=False)
    enhancement_factor: RealArray = attrs.field(init=False, repr=False)
    enhancement_factor_plugin: RealArray = attrs.field(init=False, repr=False)
    enhancement_bias_estimate: RealArray = attrs.field(init=False, repr=False)
    enhancement_standard_error: RealArray = attrs.field(init=False, repr=False)
    total_transmission: RealSeries = attrs.field(init=False, repr=False)
    total_transmission_plugin: RealSeries = attrs.field(init=False, repr=False)
    total_transmission_standard_error: RealSeries = attrs.field(init=False, repr=False)
    ericson_enhancement: RealArray = attrs.field(init=False, repr=False)
    ericson_absolute_error: RealArray = attrs.field(init=False, repr=False)
    ericson_messages: tuple[tuple[str, ...], ...] = attrs.field(
        default=attrs.Factory(
            lambda instance: tuple(
                tuple("" for _ in instance.ericson_t)
                for _ in instance.ericson_dyson_indices
            ),
            takes_self=True,
        ),
        converter=lambda rows: tuple(tuple(str(item) for item in row) for row in rows),
        repr=False,
    )

    theory_elastic_inner_error_estimate: np.ndarray = attrs.field(init=False, repr=False)
    theory_elastic_accuracy_status: np.ndarray = attrs.field(init=False, repr=False)
    theory_elastic_inner_order_used: np.ndarray = attrs.field(init=False, repr=False)
    theory_inelastic_inner_error_estimate: np.ndarray = attrs.field(
        init=False, repr=False
    )
    theory_inelastic_accuracy_status: np.ndarray = attrs.field(init=False, repr=False)
    theory_inelastic_inner_order_used: np.ndarray = attrs.field(init=False, repr=False)
    theory_inner_evaluations: np.ndarray = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw" or self.polynomial_degree is not None:
            raise ValueError(
                "Scattering measurements require raw data without a polynomial degree."
            )
        if any(i >= self.num_open_channels for pair in self.channel_pairs for i in pair):
            raise ValueError("Channel pair contains a channel outside the compound.")
        validate_array(
            self.coupling_alphas, shape=(self.num_multipliers,), dtype=np.floating
        )
        if self.ericson_dyson_indices not in ((1, 2), (4,)):
            raise ValueError(
                "References must be GOE/GUE together or provisional GSE only."
            )
        if len(self.ericson_messages) != len(self.ericson_dyson_indices) or any(
            len(row) != len(self.ericson_t) for row in self.ericson_messages
        ):
            raise ValueError(
                "Theory messages must follow the reference and transmission axes."
            )
        k = len(self.theory_coupling_multipliers)
        validate_array(self.theory_coupling_alphas, shape=(k,), dtype=np.floating)
        if np.any(np.diff(self.theory_coupling_multipliers) <= 0):
            raise ValueError("Theory coupling multipliers must be increasing.")
        if self.theory_coupling_multipliers[0] > np.min(
            self.coupling_multipliers
        ) or self.theory_coupling_multipliers[-1] < np.max(self.coupling_multipliers):
            raise ValueError("Theory coupling multipliers must cover the sampled range.")
        for messages in (self.theory_elastic_messages, self.theory_inelastic_messages):
            if messages and (
                len(messages) != 2
                or any(len(rows) != k for rows in messages)
                or any(
                    len(row) != len(self.channel_pairs)
                    for rows in messages
                    for row in rows
                )
            ):
                raise ValueError(
                    "Correlation messages must follow theory, strength, and pair axes."
                )
        if any(
            len(pair) != 2
            for theory in self.theory_elastic_messages
            for row in theory
            for pair in row
        ):
            raise ValueError("Elastic correlation messages must include both aa and bb.")
        for name in self._statistics:
            shape = (self.num_multipliers, len(self.channel_pairs))
            dtype = np.float64
            if name == "mean_s":
                shape, dtype = (
                    (self.num_multipliers, self.num_open_channels),
                    np.complex128,
                )
            elif name in (
                "transmission_coefficients",
                "transmission_coefficients_plugin",
            ):
                shape = (self.num_multipliers, self.num_open_channels)
            elif name == "elastic_variance":
                shape = (self.num_multipliers, len(self.channel_pairs), 2)
            elif name.startswith("total_transmission"):
                shape = (self.num_multipliers,)
            elif name.startswith("ericson_"):
                shape = (len(self.ericson_dyson_indices), len(self.ericson_t))
            elif name == "theory_mean_s":
                shape, dtype = (k, self.num_open_channels), np.complex128
            elif name == "theory_transmission_coefficients":
                shape = (k, self.num_open_channels)
            elif name == "theory_transmission_diagnostics":
                shape = (k, len(DIAGNOSTIC_COLUMNS))
            elif name == "theory_total_transmission":
                shape = (k,)
            elif name in ("theory_elastic_variance", "theory_elastic_outer_error"):
                shape = (2, k, len(self.channel_pairs), 2)
            elif name.startswith("theory_"):
                shape = (2, k, len(self.channel_pairs))
            object.__setattr__(self, name, np.full(shape, np.nan, dtype=dtype))
        initialize_accuracy(self, "theory_elastic", (2, k, len(self.channel_pairs), 2))
        initialize_accuracy(self, "theory_inelastic", (2, k, len(self.channel_pairs)))
        object.__setattr__(
            self, "theory_inner_evaluations", np.zeros((2, k), dtype=np.int64)
        )
        object.__setattr__(self, "file_name", "elastic_enhancement_factor")
        self._validate_accumulators()

    @classmethod
    def create(cls, *, simulation: _SimulationContext) -> ElasticEnhancementFactorData:
        return cls(
            num_open_channels=simulation.compound.num_open_channels,
            coupling_multipliers=simulation.coupling_multipliers,
            coupling_alphas=simulation.coupling_alphas,
            channel_pairs=simulation.channel_pairs,
            mean_level_spacing=simulation.mean_level_spacing,
            jackknife_blocks=simulation.jackknife_blocks,
            ericson_t=cast(RealSeries, simulation.ericson_t),
            theory_coupling_multipliers=cast(
                RealSeries, simulation.theory_coupling_multipliers
            ),
            theory_inner_order=simulation.theory_inner_order,
            theory_inner_mode=simulation.theory_inner_mode,
            theory_max_inner_order=simulation.theory_max_inner_order,
            theory_on_nonconvergence=simulation.theory_on_nonconvergence,
            ericson_dyson_indices=(4,)
            if simulation.compound.ensemble.dyson_index == 4
            else (1, 2),
            theory_atol=simulation.theory_atol,
            theory_rtol=simulation.theory_rtol,
        )

    @property
    def num_multipliers(self) -> int:
        return len(self.coupling_multipliers)

    def accumulate_realization(self, matrices: Iterable[ComplexArray]) -> None:
        diagonal = np.empty((self.num_multipliers, self.num_open_channels), complex)
        features = np.empty((self.num_multipliers, len(self.channel_pairs), 6))
        for index, matrix in zip(range(self.num_multipliers), matrices, strict=True):
            validate_array(
                matrix,
                shape=(self.num_open_channels, self.num_open_channels),
                dtype=np.complexfloating,
            )
            diagonal[index] = np.diagonal(matrix)
            elastic_a = np.array(
                [matrix[a, a] for a, _ in self.channel_pairs], dtype=np.complex128
            )
            elastic_b = np.array(
                [matrix[b, b] for _, b in self.channel_pairs], dtype=np.complex128
            )
            inelastic = np.array(
                [matrix[a, b] for a, b in self.channel_pairs], dtype=np.complex128
            )
            features[index] = np.column_stack(
                (
                    elastic_a.real,
                    elastic_a.imag,
                    elastic_b.real,
                    elastic_b.imag,
                    inelastic.real,
                    inelastic.imag,
                )
            )
        group = self.realizs % self.jackknife_blocks
        count = int(self.group_counts[group])
        update_complex_variance(
            diagonal,
            self.group_diagonal_mean[group],
            self.group_diagonal_norm_sum[group],
            count,
        )
        update_realization_cross_products(
            features.reshape(-1, 6),
            self.group_amplitude_mean[group].reshape(-1, 6),
            self.group_amplitude_products[group].reshape(-1, 21),
            count,
        )
        self.group_counts[group] += 1
        object.__setattr__(self, "realizs", self.realizs + 1)
        self._invalidate_statistics()

    @override
    def compute_statistics(self) -> None:
        diagonal, products, count, norm_sum = self._summary()
        transmissions, elastic, inelastic, ratio = self._values(
            diagonal, products, count, norm_sum
        )
        self.mean_s[:] = diagonal if count else np.nan
        self.transmission_coefficients[:] = transmissions
        self.transmission_coefficients_plugin[:] = (
            transmission_estimates(diagonal, norm_sum, count)[1] if count else np.nan
        )
        self.elastic_variance[:] = elastic
        self.inelastic_variance[:] = inelastic
        self.enhancement_factor_plugin[:] = ratio
        self.total_transmission[:] = np.sum(transmissions, axis=-1)
        self.total_transmission_plugin[:] = np.sum(
            self.transmission_coefficients_plugin, axis=-1
        )
        groups = np.flatnonzero(self.group_counts)
        enhancement_replicates, transmission_replicates = [], []
        for group in groups:
            values = self._values(*self._summary(int(group)))
            enhancement_replicates.append(values[3])
            transmission_replicates.append(np.sum(values[0], axis=-1))
        sizes = self.group_counts[groups]
        (
            self.enhancement_factor[:],
            self.enhancement_bias_estimate[:],
            self.enhancement_standard_error[:],
        ) = jackknife_statistics(
            ratio, np.array(enhancement_replicates), sizes, self.realizs
        )
        self.total_transmission_standard_error[:] = jackknife_standard_error(
            self.total_transmission,
            np.array(transmission_replicates),
            sizes,
            self.realizs,
        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        reset_accuracy(self)
        for name in self._statistics:
            cast(RealArray | ComplexArray, getattr(self, name)).fill(
                0 if getattr(self, name).dtype.kind in "iu" else np.nan
            )
        object.__setattr__(self, "transmission_theory_computed", False)
        object.__setattr__(self, "theory_model_identifier", "pending")
        object.__setattr__(self, "theory_backend", "pending")
        object.__setattr__(self, "theory_elastic_messages", ())
        object.__setattr__(self, "theory_inelastic_messages", ())
        object.__setattr__(
            self,
            "ericson_messages",
            tuple(tuple("" for _ in self.ericson_t) for _ in self.ericson_dyson_indices),
        )
        super().reset_statistics()

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        other = cast(ElasticEnhancementFactorData, contribution)
        for name in (
            "num_open_channels",
            "statistics_method_identifier",
            "channel_pairs",
            "mean_level_spacing",
            "jackknife_blocks",
            "ericson_dyson_indices",
            "theory_atol",
            "theory_rtol",
            "theory_inner_order",
            "theory_inner_mode",
            "theory_max_inner_order",
            "theory_on_nonconvergence",
        ):
            if getattr(self, name) != getattr(other, name):
                raise ValueError(f"Incompatible enhancement data: {name}.")
        for name in (
            "coupling_multipliers",
            "coupling_alphas",
            "ericson_t",
            "theory_coupling_multipliers",
            "theory_coupling_alphas",
        ):
            if not np.array_equal(getattr(self, name), getattr(other, name)):
                raise ValueError(f"Enhancement coordinate arrays must match: {name}.")
        other._validate_accumulators()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        other = cast(ElasticEnhancementFactorData, contribution)
        for source, size in enumerate(other.group_counts):
            if not size:
                continue
            target = (source + self.realizs) % self.jackknife_blocks
            count, size = int(self.group_counts[target]), int(size)
            merge_realization_cross_products(
                self.group_amplitude_mean[target].reshape(-1, 6),
                self.group_amplitude_products[target].reshape(-1, 21),
                count,
                other.group_amplitude_mean[source].reshape(-1, 6),
                other.group_amplitude_products[source].reshape(-1, 21),
                size,
            )
            merge_complex_variance(
                self.group_diagonal_mean[target],
                self.group_diagonal_norm_sum[target],
                count,
                other.group_diagonal_mean[source],
                other.group_diagonal_norm_sum[source],
                size,
            )
            self.group_counts[target] += size
        super().add_data_contribution(other)

    def _validate_accumulators(self) -> None:
        validate_array(
            self.group_counts, shape=(self.jackknife_blocks,), dtype=np.integer
        )
        if (
            np.any(self.group_counts < 0)
            or int(np.sum(self.group_counts)) != self.realizs
        ):
            raise ValueError("Realization group counts do not match the data count.")
        for name, shape, dtype in (
            (
                "group_diagonal_mean",
                (self.jackknife_blocks, self.num_multipliers, self.num_open_channels),
                np.complexfloating,
            ),
            (
                "group_amplitude_mean",
                (self.jackknife_blocks, self.num_multipliers, len(self.channel_pairs), 6),
                np.floating,
            ),
            (
                "group_diagonal_norm_sum",
                (self.jackknife_blocks, self.num_multipliers, self.num_open_channels),
                np.floating,
            ),
            (
                "group_amplitude_products",
                (
                    self.jackknife_blocks,
                    self.num_multipliers,
                    len(self.channel_pairs),
                    21,
                ),
                np.floating,
            ),
        ):
            validate_array(getattr(self, name), shape=shape, dtype=dtype)
        if np.any(self.group_amplitude_products[..., [0, 6, 11, 15, 18, 20]] < 0):
            raise ValueError("Grouped centered variances must be nonnegative.")
        if np.any(self.group_diagonal_norm_sum < 0):
            raise ValueError("Grouped centered variances must be nonnegative.")

    def _summary(
        self, exclude: int = -1
    ) -> tuple[ComplexArray, RealArray, int, RealArray]:
        diagonal = np.zeros((self.num_multipliers, self.num_open_channels), complex)
        norm_sum = np.zeros(diagonal.shape)
        means = np.zeros((self.num_multipliers, len(self.channel_pairs), 6))
        products = np.zeros((self.num_multipliers, len(self.channel_pairs), 21))
        count = 0
        for group, size in enumerate(self.group_counts):
            if group == exclude or not size:
                continue
            size = int(size)
            merge_complex_variance(
                diagonal,
                norm_sum,
                count,
                self.group_diagonal_mean[group],
                self.group_diagonal_norm_sum[group],
                size,
            )
            merge_realization_cross_products(
                means.reshape(-1, 6),
                products.reshape(-1, 21),
                count,
                self.group_amplitude_mean[group].reshape(-1, 6),
                self.group_amplitude_products[group].reshape(-1, 21),
                size,
            )
            count += size
        return diagonal, products, count, norm_sum

    @staticmethod
    def _values(
        diagonal: ComplexArray, products: RealArray, count: int, norm_sum: RealArray
    ) -> tuple[RealArray, RealArray, RealArray, RealArray]:
        transmissions = transmission_estimates(diagonal, norm_sum, count)[0]
        elastic, inelastic = (
            np.full((*products.shape[:-1], 2), np.nan),
            np.full(products.shape[:-1], np.nan),
        )
        if count >= 2:
            elastic[:] = (products[..., [0, 11]] + products[..., [6, 15]]) / (count - 1)
            inelastic[:] = (products[..., 18] + products[..., 20]) / (count - 1)
        return transmissions, elastic, inelastic, _enhancement_ratio(elastic, inelastic)
