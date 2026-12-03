from collections.abc import Callable, Iterator, Sequence
from typing import ClassVar, Literal, cast, override

import attrs
import numpy as np
from numpy.typing import DTypeLike
from scipy.special import jn_zeros

from ....ensembles import ManyBodyEnsemble
from ....grids import Support, array_of_floats, is_support, to_support_pair
from ....validators import is_finite_number, validate_array
from ...base_data import Data
from ...form_factors.form_factors_data import NUM_TIMES, TIME_CHUNK_SIZE
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from ..density_functions import (
    depolarizing_populations,
    loss_values,
    regular_loss_standard_errors,
    state_observables,
)

type RealSeries = np.ndarray[tuple[int], np.dtype[np.floating]]
type RealFeatures = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type ComplexSeries = np.ndarray[tuple[int], np.dtype[np.complexfloating]]
type ComplexFeatures = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
type CoherenceIndices = tuple[tuple[int, int], ...]


EVOLUTION_WORKSPACE_BYTES: int = 16 * 1024**2


def to_evolution_dtype(value: DTypeLike) -> np.dtype[np.complexfloating]:
    dtype = np.dtype(value)
    if dtype not in (np.dtype("complex64"), np.dtype("complex128")):
        raise ValueError("`evolution_dtype` must be complex64 or complex128.")
    return cast(np.dtype[np.complexfloating], dtype)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CDOFormFactor:
    role: Literal["ensemble", "GOE", "GUE", "GSE"]
    label: str
    dyson_index: int
    form_factor: RealSeries = attrs.field(repr=False)
    standard_error: RealSeries = attrs.field(repr=False)
    survival_covariance: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros_like(self.form_factor), takes_self=True
        ),
        repr=False,
    )


def to_basis_index(value: object) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError("Basis indices must be integers.")
    return int(value)


def to_coherence_indices(value: object) -> CoherenceIndices:
    if not isinstance(value, Sequence | np.ndarray) or isinstance(value, str | bytes):
        raise TypeError("`coherence_indices` must be a sequence of index pairs.")
    pairs: list[tuple[int, int]] = []
    for pair in value:
        if (
            not isinstance(pair, Sequence | np.ndarray)
            or isinstance(pair, str | bytes)
            or (isinstance(pair, np.ndarray) and pair.ndim != 1)
            or len(pair) != 2
        ):
            raise ValueError("Each coherence must specify exactly two basis indices.")
        first, second = (to_basis_index(index) for index in pair)
        if first == second:
            raise ValueError("Coherence indices must be off-diagonal.")
        pairs.append((first, second))
    return tuple(pairs)


class EvolutionWorkspace:
    def __init__(
        self,
        dimension: int,
        dtype: np.dtype[np.floating | np.complexfloating],
        chunk_size: int,
    ) -> None:
        self.dimension, self.dtype = dimension, dtype
        complex_vectors = np.issubdtype(dtype, np.complexfloating)

        phase_dtype = np.dtype(np.complex128 if complex_vectors else np.float64)
        row_bytes = phase_dtype.itemsize + (2 if complex_vectors else 3) * dtype.itemsize
        bytes_per_time = dimension * (row_bytes + 8 + 1) + 256
        self.chunk_size = min(
            chunk_size,
            EVOLUTION_WORKSPACE_BYTES // bytes_per_time,
        )
        if self.chunk_size < 1:
            raise ValueError("One evolution time point exceeds the workspace budget.")
        shape = (dimension, self.chunk_size)
        self.phases = np.empty(shape, dtype=phase_dtype)
        self.weighted = np.empty(shape, dtype=dtype)
        self.amplitudes = np.empty(shape, dtype=dtype)
        self.imaginary = None if complex_vectors else np.empty(shape, dtype=dtype)
        self.populations = np.empty(shape, dtype=np.float64)
        self.coherence = np.empty(self.chunk_size, dtype=np.complex128)
        self.survival_scratch = np.empty(self.chunk_size, dtype=np.float64)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CDOEstimateData(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "survival_probability_standard_error",
        "purity",
        "von_neumann_entropy",
        "mean_state_trace_distance",
        "divergence_standard_errors",
        "quadratic_excess_mask",
    )

    dimension: int = attrs.field(
        converter=int,
        validator=attrs.validators.gt(1),
    )
    initial_state_index: int = attrs.field(
        default=0,
        converter=to_basis_index,
    )
    coherence_indices: CoherenceIndices = attrs.field(
        default=(),
        converter=to_coherence_indices,
    )
    degeneracy: int = attrs.field(
        default=1, converter=int, validator=attrs.validators.gt(0)
    )
    logD_time_support: Support = attrs.field(
        default=LOG_D_UNFOLDED_TIME_SUPPORT,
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
    populations: RealFeatures = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((self.dimension, self.num_times)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    coherences: ComplexFeatures = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(
                (len(self.coherence_indices), self.num_times), dtype=np.complex128
            ),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    survival_cross_products: RealSeries = attrs.field(
        default=attrs.Factory(lambda self: np.zeros(self.num_times), takes_self=True),
        converter=np.copy,
        repr=False,
    )
    survival_probability_standard_error: RealSeries = attrs.field(
        init=False,
        repr=False,
    )
    reference_directory: str = attrs.field(
        default="",
        converter=str,
    )
    reference_labels: tuple[str, ...] = attrs.field(
        default=(),
        converter=tuple,
    )
    reference_dyson_indices: tuple[int, ...] = attrs.field(
        default=(),
        converter=tuple,
    )
    reference_bound: bool = False
    form_factors: RealFeatures = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((self.num_times, 4)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    form_factor_standard_errors: RealFeatures = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((self.num_times, 4)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    population_cross_products: RealSeries = attrs.field(
        default=attrs.Factory(lambda self: np.zeros(self.num_times), takes_self=True),
        converter=np.copy,
        repr=False,
    )
    purity: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.full(self.num_times, np.nan), takes_self=True
        ),
        init=False,
        repr=False,
    )
    von_neumann_entropy: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.full(self.num_times, np.nan), takes_self=True
        ),
        init=False,
        repr=False,
    )
    mean_state_trace_distance: RealSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.full(self.num_times, np.nan), takes_self=True
        ),
        init=False,
        repr=False,
    )
    divergence_standard_errors: np.ndarray = attrs.field(
        default=attrs.Factory(
            lambda self: np.full((3, 2, 3, self.num_times), np.nan), takes_self=True
        ),
        init=False,
        repr=False,
    )
    quadratic_excess_mask: np.ndarray = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((3, self.num_times), dtype=bool), takes_self=True
        ),
        init=False,
        repr=False,
    )
    batch_degrees_of_freedom: int = attrs.field(
        default=0,
        validator=(attrs.validators.instance_of(int), attrs.validators.ge(0)),
        repr=False,
    )
    batch_variance_constants: np.ndarray = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((2, 2, 2, 3, self.num_times)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    times: RealSeries = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if not 0 <= self.initial_state_index < self.dimension:
            raise ValueError("`initial_state_index` is outside the Hilbert space.")
        if any(
            not 0 <= index < self.dimension
            for pair in self.coherence_indices
            for index in pair
        ):
            raise ValueError("Coherence indices are outside the Hilbert space.")
        if (self.unfolding == "variate") != (self.polynomial_degree is not None):
            raise ValueError("Only variate unfolding requires a polynomial degree.")
        times = self.scale * array_of_floats(
            support=self.logD_time_support,
            num_pts=self.num_times,
            log_base=self.dimension,
        )
        times.flags.writeable = False
        object.__setattr__(self, "times", times)
        for values in (self.form_factors, self.form_factor_standard_errors):
            values.flags.writeable = False
        object.__setattr__(
            self, "survival_probability_standard_error", np.full(self.num_times, np.nan)
        )
        self._validate_accumulators()

    @classmethod
    def create_raw(
        cls,
        *,
        ensemble: ManyBodyEnsemble,
        initial_state_index: int = 0,
        coherence_indices: CoherenceIndices = (),
    ) -> CDOEstimateData:
        return cls(
            file_name="cdo_estimate",
            dimension=ensemble.dimension,
            degeneracy=ensemble.eigval_degeneracy,
            initial_state_index=initial_state_index,
            coherence_indices=coherence_indices,
            logD_time_support=LOG_D_TIME_SUPPORT,
            scale=float(jn_zeros(1, 1)[0]) / ensemble.spectral_radius,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        ensemble: ManyBodyEnsemble,
        unfolding: str,
        polynomial_degree: int | None = None,
        initial_state_index: int = 0,
        coherence_indices: CoherenceIndices = (),
    ) -> CDOEstimateData:
        suffix = f"_degree_{polynomial_degree}" if polynomial_degree is not None else ""
        return cls(
            file_name=f"cdo_estimate_{unfolding}_unfolded{suffix}",
            dimension=ensemble.dimension,
            degeneracy=ensemble.eigval_degeneracy,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
            initial_state_index=initial_state_index,
            coherence_indices=coherence_indices,
        )

    @property
    def survival_probability(self) -> RealSeries:
        return self.populations[self.initial_state_index]

    @property
    def prepared_form_factors(self) -> tuple[CDOFormFactor, ...]:
        if not self.reference_bound:
            raise RuntimeError("CDO spectral references have not been prepared.")
        return tuple(
            CDOFormFactor(
                role=role,
                label=self.reference_labels[index],
                dyson_index=int(self.reference_dyson_indices[index]),
                form_factor=self.form_factors[:, index],
                standard_error=self.form_factor_standard_errors[:, index],
            )
            for index, role in enumerate(("ensemble", "GOE", "GUE", "GSE"))
        )

    @override
    def compute_statistics(self) -> None:
        self.survival_probability_standard_error.fill(np.nan)
        if self.realizs >= 2:
            self.survival_probability_standard_error[:] = np.sqrt(
                self.survival_cross_products / (self.realizs * (self.realizs - 1))
            )
        self.divergence_standard_errors.fill(np.nan)
        self.quadratic_excess_mask.fill(False)
        for start in range(0, self.num_times, self.time_chunk_size):
            block = slice(start, min(start + self.time_chunk_size, self.num_times))
            populations = self.populations[:, block]
            self.purity[block], self.von_neumann_entropy[block] = state_observables(
                populations
            )
            if not self.reference_bound:
                continue
            self.mean_state_trace_distance[block] = 0.5 * np.sum(
                np.abs(
                    populations
                    - depolarizing_populations(
                        self.dimension,
                        self.initial_state_index,
                        self.reference_dyson_indices[0],
                        self.form_factors[block, 0],
                    )
                ),
                axis=0,
            )
            baseline = np.stack((1 - self.purity[block], self.von_neumann_entropy[block]))
            threshold = (
                np.log(max(self.realizs, 3))
                * self.population_cross_products[block]
                / (self.realizs * (self.realizs - 1))
                if self.realizs >= 2
                else np.full(populations.shape[1], np.nan)
            )
            for column in range(1, 4):
                estimated_populations = depolarizing_populations(
                    self.dimension,
                    self.initial_state_index,
                    self.reference_dyson_indices[column],
                    self.form_factors[block, column],
                )
                absolute, excess = loss_values(populations, estimated_populations)
                regular_errors = regular_loss_standard_errors(
                    self.dimension,
                    self.reference_dyson_indices[column],
                    self.form_factors[block, column],
                    self.survival_probability_standard_error[block],
                )
                regular_errors[~np.isfinite(absolute)] = np.nan
                self.divergence_standard_errors[0, :, column - 1, block] = regular_errors
                near = (
                    np.sum((populations - estimated_populations) ** 2, axis=0)
                    <= threshold
                )
                self.quadratic_excess_mask[column - 1, block] = near
                if self.batch_degrees_of_freedom:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = np.where(baseline != 0, absolute / baseline, np.nan)
                    for mode, values in ((1, excess), (2, ratio)):
                        variance = (
                            np.where(
                                near,
                                self.batch_variance_constants[
                                    1, mode - 1, :, column - 1, block
                                ]
                                / self.realizs**2,
                                self.batch_variance_constants[
                                    0, mode - 1, :, column - 1, block
                                ]
                                / self.realizs,
                            )
                            / self.batch_degrees_of_freedom
                        )
                        errors = np.sqrt(np.maximum(variance, 0))
                        errors[~np.isfinite(values)] = np.nan
                        self.divergence_standard_errors[mode, :, column - 1, block] = (
                            errors
                        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.survival_probability_standard_error.fill(np.nan)
        self.divergence_standard_errors.fill(np.nan)
        self.quadratic_excess_mask.fill(False)
        super().reset_statistics()

    def bind_form_factors(self, curves: tuple[CDOFormFactor, ...], /) -> None:
        if self.reference_bound or self.realizs:
            raise RuntimeError("CDO spectral references are already frozen.")
        if len(curves) != 4 or tuple(curve.role for curve in curves) != (
            "ensemble",
            "GOE",
            "GUE",
            "GSE",
        ):
            raise ValueError(
                "CDO references must contain the input, GOE, GUE, and GSE curves."
            )
        labels = tuple(curve.label for curve in curves)
        indices = tuple(curve.dyson_index for curve in curves)
        if (
            indices[0] not in (0, 1, 2, 4)
            or indices[1:] != (1, 2, 4)
            or (self.reference_labels and self.reference_labels != labels)
            or (self.reference_dyson_indices and self.reference_dyson_indices != indices)
        ):
            raise ValueError("CDO spectral-reference metadata does not match.")
        for curve in curves:
            validate_array(
                curve.form_factor,
                shape=(self.num_times,),
                dtype=np.floating,
                allow_nan=curve.dyson_index == 4,
            )
            validate_array(
                curve.standard_error,
                shape=(self.num_times,),
                dtype=np.floating,
                allow_nan=True,
            )
            if np.any(curve.standard_error < 0):
                raise ValueError("Spectral standard errors must be nonnegative.")
        object.__setattr__(self, "reference_labels", labels)
        object.__setattr__(self, "reference_dyson_indices", indices)
        for name, values in (
            ("form_factors", np.column_stack([curve.form_factor for curve in curves])),
            (
                "form_factor_standard_errors",
                np.column_stack([curve.standard_error for curve in curves]),
            ),
        ):
            values.flags.writeable = False
            object.__setattr__(self, name, values)
        object.__setattr__(self, "reference_bound", True)

    def accumulate_eigensystem(
        self,
        levels: RealSeries,
        vectors: np.ndarray[tuple[int, int], np.dtype[np.floating | np.complexfloating]],
        /,
        *,
        workspace: EvolutionWorkspace | None = None,
        population_observer: Callable[[int, slice, RealFeatures], None] | None = None,
    ) -> None:
        if not self.reference_bound:
            raise RuntimeError("CDO spectral references must be frozen before sampling.")
        if workspace is None:
            workspace = EvolutionWorkspace(
                self.dimension, vectors.dtype, min(self.time_chunk_size, self.num_times)
            )
        sample_weight = self.realizs / (self.realizs + 1)
        for block, populations, real, imag in self.evolution_blocks(
            levels, vectors, workspace=workspace
        ):
            count = real.shape[1]
            coherence = workspace.coherence[:count]
            scratch = workspace.survival_scratch[:count]
            if population_observer is not None:
                population_observer(self.realizs, block, populations)

            np.subtract(
                populations[self.initial_state_index],
                self.survival_probability[block],
                out=scratch,
            )
            np.square(scratch, out=scratch)
            scratch *= sample_weight
            self.survival_cross_products[block] += scratch
            np.subtract(populations, self.populations[:, block], out=populations)
            self.population_cross_products[block] += sample_weight * np.einsum(
                "ij,ij->j", populations, populations
            )
            populations /= self.realizs + 1
            self.populations[:, block] += populations
            for row, (first, second) in enumerate(self.coherence_indices):
                work = populations[0]
                np.multiply(
                    real[first], real[second], out=coherence.real, dtype=np.float64
                )
                np.multiply(imag[first], imag[second], out=work, dtype=np.float64)
                np.add(coherence.real, work, out=coherence.real)
                np.multiply(
                    imag[first], real[second], out=coherence.imag, dtype=np.float64
                )
                np.multiply(real[first], imag[second], out=work, dtype=np.float64)
                np.subtract(coherence.imag, work, out=coherence.imag)
                coherence -= self.coherences[row, block]
                coherence /= self.realizs + 1
                self.coherences[row, block] += coherence

        object.__setattr__(self, "realizs", self.realizs + 1)
        self._invalidate_statistics()

    def evolution_blocks(
        self, levels: RealSeries, vectors: np.ndarray, /, *, workspace: EvolutionWorkspace
    ) -> Iterator[tuple[slice, RealFeatures, RealFeatures, RealFeatures]]:
        validate_array(levels, shape=(self.dimension,), dtype=np.floating)
        if vectors.shape != (self.dimension, self.dimension) or vectors.dtype not in (
            np.dtype("float32"),
            np.dtype("float64"),
            np.dtype("complex64"),
            np.dtype("complex128"),
        ):
            raise ValueError(
                "Eigenvectors must be a native-precision real or complex D-by-D array."
            )
        initial_row = vectors[self.initial_state_index]
        norm = float(np.linalg.norm(initial_row))
        if not np.isfinite(norm) or not np.isclose(norm, 1, rtol=1e-6):
            raise ValueError("Eigensystem must preserve the initial state's unit norm.")

        if workspace is None:
            workspace = EvolutionWorkspace(
                self.dimension, vectors.dtype, min(self.time_chunk_size, self.num_times)
            )
        if workspace.dimension != self.dimension or workspace.dtype != vectors.dtype:
            raise ValueError("Evolution workspace must match the eigensystem.")
        complex_vectors = np.iscomplexobj(vectors)
        chunk_size = min(workspace.chunk_size, self.time_chunk_size, self.num_times)

        for start in range(0, self.num_times, chunk_size):
            stop = min(start + chunk_size, self.num_times)
            count = stop - start
            phase, phase_weights, amplitude = (
                workspace.phases[:, :count],
                workspace.weighted[:, :count],
                workspace.amplitudes[:, :count],
            )
            times = self.times[start:stop] / self.degeneracy
            np.multiply(levels[:, None], times[None, :], out=phase)
            if complex_vectors:
                phase *= -1j
                np.exp(phase, out=phase)
                phase_weights[:] = initial_row[:, None]
                np.conjugate(phase_weights, out=phase_weights)
                np.multiply(phase_weights, phase, out=phase_weights)
                np.matmul(vectors, phase_weights, out=amplitude)
                real, imag = amplitude.real, amplitude.imag
            else:
                np.cos(phase, out=phase_weights)
                phase_weights *= initial_row[:, None]
                np.matmul(vectors, phase_weights, out=amplitude)
                np.sin(phase, out=phase_weights)
                phase_weights *= initial_row[:, None]
                np.negative(phase_weights, out=phase_weights)
                assert workspace.imaginary is not None
                imag = workspace.imaginary[:, :count]
                np.matmul(vectors, phase_weights, out=imag)
                real = amplitude
            for column, time in enumerate(times):
                if time == 0:
                    real[:, column] = 0
                    imag[:, column] = 0
                    real[self.initial_state_index, column] = 1
            populations = workspace.populations[:, :count]
            block = slice(start, start + real.shape[1])
            np.hypot(real, imag, out=populations, dtype=np.float64)
            np.square(populations, out=populations)
            if not np.all(np.isfinite(populations)) or not np.allclose(
                populations.sum(axis=0), 1, rtol=1e-5
            ):
                raise ValueError(
                    "Eigensystem must preserve the evolving state's unit norm."
                )
            yield (
                block,
                cast(RealFeatures, populations),
                cast(RealFeatures, real),
                cast(RealFeatures, imag),
            )

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(CDOEstimateData, contribution)
        contribution._validate_accumulators()
        if (
            self.dimension != contribution.dimension
            or self.degeneracy != contribution.degeneracy
            or self.initial_state_index != contribution.initial_state_index
            or self.coherence_indices != contribution.coherence_indices
            or self.scale != contribution.scale
            or self.logD_time_support != contribution.logD_time_support
            or not np.array_equal(self.times, contribution.times)
            or self.reference_directory != contribution.reference_directory
            or (
                self.reference_labels
                and self.reference_labels != contribution.reference_labels
            )
            or (
                self.reference_dyson_indices
                and self.reference_dyson_indices != contribution.reference_dyson_indices
            )
            or (
                self.reference_bound
                and (
                    not contribution.reference_bound
                    or self.reference_labels != contribution.reference_labels
                    or self.reference_dyson_indices
                    != contribution.reference_dyson_indices
                    or not np.array_equal(
                        self.form_factors,
                        contribution.form_factors,
                        equal_nan=True,
                    )
                    or not np.array_equal(
                        self.form_factor_standard_errors,
                        contribution.form_factor_standard_errors,
                        equal_nan=True,
                    )
                )
            )
        ):
            raise ValueError(
                "CDO contribution has incompatible indices, times, or frozen references."
            )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(CDOEstimateData, contribution)
        if not self.reference_bound and contribution.reference_bound:
            self.bind_form_factors(contribution.prepared_form_factors)
        object.__setattr__(
            self,
            "batch_degrees_of_freedom",
            self.batch_degrees_of_freedom + contribution.batch_degrees_of_freedom,
        )
        self.batch_variance_constants[:] += contribution.batch_variance_constants
        if contribution.realizs:
            total = self.realizs + contribution.realizs
            delta = contribution.survival_probability - self.survival_probability
            self.survival_cross_products[:] += (
                contribution.survival_cross_products
                + delta** 2 * (self.realizs * contribution.realizs / total)
            )
            self.population_cross_products[:] += contribution.population_cross_products
            weight = contribution.realizs / total
            chunk_size = min(self.time_chunk_size, max(1, 2**20 // self.dimension))
            for own, incoming in (
                (self.populations, contribution.populations),
                (self.coherences, contribution.coherences),
            ):
                for start in range(0, self.num_times, chunk_size):
                    block = slice(start, start + chunk_size)
                    difference = incoming[:, block] - own[:, block]
                    if own is self.populations:
                        self.population_cross_products[block] += (
                            self.realizs * contribution.realizs / total
                        ) * np.einsum("ij,ij->j", difference, difference)
                    own[:, block] += weight * difference
        super().add_data_contribution(contribution)

    def _validate_accumulators(self) -> None:
        if (
            self.populations.shape != (self.dimension, self.num_times)
            or self.populations.dtype != np.float64
        ):
            raise ValueError("Populations must be a float64 array of shape (D, T).")
        if (
            self.coherences.shape != (len(self.coherence_indices), self.num_times)
            or self.coherences.dtype != np.complex128
        ):
            raise ValueError("Coherences must be a complex128 array of shape (M, T).")
        validate_array(
            self.survival_cross_products, shape=(self.num_times,), dtype=np.floating
        )
        validate_array(
            self.population_cross_products, shape=(self.num_times,), dtype=np.floating
        )
        validate_array(
            self.batch_variance_constants,
            shape=(2, 2, 2, 3, self.num_times),
            dtype=np.floating,
            allow_nan=True,
        )
        if np.any(self.batch_variance_constants < 0):
            raise ValueError("Batch variance constants must be nonnegative.")
        if np.any(self.population_cross_products < 0):
            raise ValueError(
                "Population centered squared fluctuations must be nonnegative."
            )
        if np.any(self.survival_cross_products < 0):
            raise ValueError("Survival centered variances must be nonnegative.")

        chunk_size = min(self.time_chunk_size, max(1, 2**20 // self.dimension))
        for start in range(0, self.num_times, chunk_size):
            populations = self.populations[:, start : start + chunk_size]
            validate_array(populations, shape=populations.shape, dtype=np.floating)
            if np.any(populations < 0) or np.any(populations > 1 + 1e-6):
                raise ValueError("Populations must lie between zero and one.")
            if self.realizs and not np.allclose(populations.sum(axis=0), 1, rtol=1e-5):
                raise ValueError("Populations must sum to one at each time.")
        for values, (first, second) in zip(
            self.coherences, self.coherence_indices, strict=True
        ):
            validate_array(values, shape=(self.num_times,), dtype=np.complexfloating)
            if np.any(
                abs(values) ** 2
                > self.populations[first] * self.populations[second] + 1e-12
            ):
                raise ValueError("Coherences exceed the populations' positivity bound.")
        for values in (self.form_factors, self.form_factor_standard_errors):
            validate_array(
                values, shape=(self.num_times, 4), dtype=np.floating, allow_nan=True
            )
        if np.any(self.form_factor_standard_errors < 0):
            raise ValueError("Spectral standard errors must be nonnegative.")
        if self.reference_bound:
            if (
                len(self.reference_labels) != 4
                or len(self.reference_dyson_indices) != 4
                or tuple(self.reference_dyson_indices[1:]) != (1, 2, 4)
                or self.reference_dyson_indices[0] not in (0, 1, 2, 4)
            ):
                raise ValueError("Invalid frozen spectral-reference metadata.")
            for index, beta in enumerate(self.reference_dyson_indices):
                if beta != 4 and not np.all(np.isfinite(self.form_factors[:, index])):
                    raise ValueError("Only beta=4 spectral references may contain gaps.")
