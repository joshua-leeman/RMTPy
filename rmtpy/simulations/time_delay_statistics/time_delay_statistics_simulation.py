import operator
from collections.abc import Iterable, Iterator
from functools import cached_property
from pathlib import Path
from time import perf_counter
from typing import SupportsIndex, cast, override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...compounds._scattering import ScatteringWorkspace
from ...grids import is_support, to_support_pair
from ...polynomials import FloatFunction
from ..base_simulation import DEFAULT_OUTPUT_ROOT
from ..coupling_sweep import (
    DEFAULT_COUPLING_MULTIPLIERS,
    CouplingSweepSimulation,
)
from ..enums import ExecutionState
from ..time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from ..transmission_coefficients.transmission_coefficients_theory import (
    predict_transmission,
)
from ..unfolding import TruncatedPolynomialCDFFactory, truncated_polynomial_degree_range
from .spectral_form_factors_overlay import SpectralFormFactorsOverlay
from .time_delay_histogram import (
    TimeDelayHistogram,
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from .time_delay_statistics_buffers import (
    TimeDelayStatisticsBuffers,
    TimeDelayStatisticsContext,
)

ENERGIES_METADATA: dict[str, str] = {"latex_name": "E"}


def load_time_delay_statistics_simulation(
    *,
    directory: str | Path,
) -> TimeDelayStatisticsSimulation:
    return TimeDelayStatisticsSimulation.load(directory)


def plot_time_delay_statistics_simulation(
    *,
    directory: str | Path,
    spectral_statistics_directory: str | Path | None = None,
    show_uncertainty: bool = True,
) -> None:
    simulation = load_time_delay_statistics_simulation(directory=directory)
    simulation.plot(
        directory,
        spectral_statistics_directory=spectral_statistics_directory,
        show_uncertainty=show_uncertainty,
    )


def run_time_delay_statistics_simulation(
    *,
    compound: CompoundEnsemble,
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    realizs: int,
    indices: tuple[int, ...] | None = None,
    coupling_multipliers: object = DEFAULT_COUPLING_MULTIPLIERS,
    raw_log_delay_range: tuple[float, float] = LOG_D_TIME_SUPPORT,
    unfolded_log_delay_range: tuple[float, float] = LOG_D_UNFOLDED_TIME_SUPPORT,
    delay_num_bins: int = 100,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    spectral_statistics_directory: str | Path | None = None,
    show_uncertainty: bool = True,
) -> TimeDelayStatisticsSimulation:
    simulation = TimeDelayStatisticsSimulation(
        compound=compound,
        energies=energies,
        realizs=realizs,
        indices=indices,
        coupling_multipliers=coupling_multipliers,
        raw_log_delay_range=raw_log_delay_range,
        unfolded_log_delay_range=unfolded_log_delay_range,
        delay_num_bins=delay_num_bins,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(
            destination_directory,
            spectral_statistics_directory=spectral_statistics_directory,
            show_uncertainty=show_uncertainty,
        )

    return simulation


def to_delay_energies(
    energies: float | Iterable[float],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    energies_array = np.array(energies, dtype=np.float64, copy=True, order="C")
    if energies_array.ndim == 0:
        energies_array = energies_array.reshape(1)
    if energies_array.ndim != 1:
        raise ValueError("`energies` must be a one-dimensional array-like.")
    if energies_array.size < 1:
        raise ValueError("`energies` must contain at least one value.")
    if not np.all(np.isfinite(energies_array)):
        raise ValueError("`energies` must contain finite values.")

    energies_array[energies_array == 0.0] = 0.0
    if np.unique(energies_array).size != energies_array.size:
        raise ValueError("`energies` must contain unique values.")

    energies_array.flags.writeable = False

    return energies_array


def _positive_integer(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Delay bin count must be an integer.")
    result = operator.index(cast(SupportsIndex, value))
    if result <= 0:
        raise ValueError("Delay bin count must be positive.")
    return result


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayStatisticsResult:
    coupling_multiplier: float
    raw_buffers: TimeDelayStatisticsBuffers
    wgt_unfolded_buffers: TimeDelayStatisticsBuffers
    var_unfolded_buffers: tuple[TimeDelayStatisticsBuffers, ...]
    raw_collision_buffers: TimeDelayStatisticsBuffers
    wgt_unfolded_collision_buffers: TimeDelayStatisticsBuffers

    @property
    def buffers(self) -> tuple[TimeDelayStatisticsBuffers, ...]:
        return (
            self.raw_buffers,
            self.wgt_unfolded_buffers,
            *self.var_unfolded_buffers,
            self.raw_collision_buffers,
            self.wgt_unfolded_collision_buffers,
        )

    def __iter__(self) -> Iterator[TimeDelayHistogram]:
        for buffers in self.buffers:
            yield from buffers


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayStatisticsSimulation(CouplingSweepSimulation[TimeDelayStatisticsResult]):
    raw_log_delay_range: tuple[float, float] = attrs.field(
        default=LOG_D_TIME_SUPPORT,
        converter=to_support_pair,
        validator=is_support,
    )
    unfolded_log_delay_range: tuple[float, float] = attrs.field(
        default=LOG_D_UNFOLDED_TIME_SUPPORT,
        converter=to_support_pair,
        validator=is_support,
    )
    delay_num_bins: int = attrs.field(default=100, converter=_positive_integer)

    energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        converter=to_delay_energies,
        metadata=ENERGIES_METADATA,
    )

    @override
    def __attrs_post_init__(self) -> None:
        context = cast(TimeDelayStatisticsContext, cast(object, self))
        results = []
        for multiplier in self.coupling_multipliers:
            raw = TimeDelayStatisticsBuffers.create_raw(simulation=context)
            weight = TimeDelayStatisticsBuffers.create_unfolded(
                simulation=context, unfolding="weight"
            )
            variate = tuple(
                TimeDelayStatisticsBuffers.create_unfolded(
                    simulation=context,
                    unfolding="variate",
                    polynomial_degree=degree,
                )
                for degree in truncated_polynomial_degree_range(
                    max_degree=self.compound.ensemble.max_spectral_polynomial_degree,
                )
            )
            collision_raw = TimeDelayStatisticsBuffers.create_raw(
                simulation=context, quantity="collision"
            )
            collision_weight = TimeDelayStatisticsBuffers.create_unfolded(
                simulation=context, unfolding="weight", quantity="collision"
            )
            for buffers in (raw, weight, *variate, collision_raw, collision_weight):
                for data in buffers:
                    object.__setattr__(data, "coupling_multiplier", multiplier)
            results.append(
                TimeDelayStatisticsResult(
                    coupling_multiplier=multiplier,
                    raw_buffers=raw,
                    wgt_unfolded_buffers=weight,
                    var_unfolded_buffers=variate,
                    raw_collision_buffers=collision_raw,
                    wgt_unfolded_collision_buffers=collision_weight,
                )
            )
        object.__setattr__(self, "_results", tuple(results))
        super().__attrs_post_init__()

    @cached_property
    def _cdf_factory(self) -> TruncatedPolynomialCDFFactory:
        return TruncatedPolynomialCDFFactory(
            density=self.compound.ensemble.spectral_density,
            degrees=tuple(
                truncated_polynomial_degree_range(
                    max_degree=self.compound.ensemble.max_spectral_polynomial_degree,
                ),
            ),
        )

    @cached_property
    def _transmission_backends(self) -> dict[float, str]:
        return dict.fromkeys(self.coupling_multipliers, "pending")

    @cached_property
    def _transmission_coefficients(
        self,
    ) -> dict[float, np.ndarray]:
        start = perf_counter()

        indices = np.argsort(self.energies)
        references: dict[float, np.ndarray] = {}
        for multiplier in self.coupling_multipliers:
            transmissions = np.full(
                (len(self.energies), self.compound.num_open_channels), np.nan
            )
            if not np.any(self.compound.couplings):
                transmissions[:] = 0.0
            if indices.size and np.any(self.compound.couplings):
                prediction = predict_transmission(
                    energies=self.energies[indices],
                    compound=self.effective_compound(multiplier),
                    reference_model="ensemble",
                )
                self._transmission_backends[multiplier] = getattr(
                    prediction, "backend", "pending"
                )
                values = prediction.transmission_coefficients.T
                if values.shape != (indices.size, self.compound.num_open_channels):
                    raise ValueError(
                        "Transmission theory must return all channel transmissions."
                    )
                valid = np.all(
                    np.isfinite(values) & (values >= -1e-8) & (values <= 1 + 1e-8), axis=1
                )
                transmissions[indices[valid]] = np.clip(values[valid], 0.0, 1.0)
            transmissions.flags.writeable = False
            references[multiplier] = transmissions
        self.manifest.execution["weisskopf_theory_seconds"] = perf_counter() - start
        return references

    @cached_property
    def _heisenberg_times(self) -> np.ndarray:
        ensemble = self.compound.ensemble
        times = (
            2
            * np.pi
            * ensemble.dimension
            * ensemble.spectral_density.weight_pdf(self.energies)
        )
        times = np.where(np.isfinite(times) & (times > 0), times, np.nan)
        times.flags.writeable = False
        return times

    @cached_property
    def _weisskopf_times(self) -> dict[float, np.ndarray]:
        references = {}
        for multiplier, transmissions in self._transmission_coefficients.items():
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                times = self._heisenberg_times / np.sum(transmissions, axis=1)
            times = np.where(np.isfinite(times) & (times > 0), times, np.nan)
            times.flags.writeable = False
            references[multiplier] = times
        return references

    @cached_property
    def _uniform_couplings(self) -> bool:
        couplings = self.compound.couplings
        return bool(np.all(couplings == couplings[0]))

    @override
    def __iter__(self) -> Iterator[TimeDelayHistogram]:
        for result in self._results:
            yield from result

    @override
    def plot(
        self,
        directory: str | Path,
        /,
        *,
        spectral_statistics_directory: str | Path | None = None,
        show_uncertainty: bool = True,
    ) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")

        directory = Path(directory)
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")

        spectral_form_factors = None

        if spectral_statistics_directory is not None:
            spectral_form_factors = SpectralFormFactorsOverlay.from_directory(
                directory=spectral_statistics_directory,
                ensemble=self.compound.ensemble,
            )
            for data in self:
                if not isinstance(data, TimeDelayHistogram):
                    raise TypeError(f"Data `{type(data).__name__}` has no plot class.")
                _ = spectral_form_factors.validate(data)

        for data in self:
            unfolded = data.unfolding != "raw"
            if isinstance(data, TimeDelayHistogram):
                if unfolded:
                    plot_cls = UnfoldedTimeDelayHistogramPlot
                else:
                    plot_cls = TimeDelayHistogramPlot

                plot = plot_cls(
                    data=data,
                    context=self.manifest,
                    spectral_form_factors=spectral_form_factors,
                    show_uncertainty=show_uncertainty,
                )
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")
            plot.plot(directory / data.to_path.parent)

    def _prepare_references(self) -> None:
        for result in self._results:
            transmissions = self._transmission_coefficients[result.coupling_multiplier]
            for buffers in result.buffers:
                for data in buffers:
                    if data.transmission_coefficients.size:
                        continue
                    index = data.energy_index
                    heisenberg_time = float(self._heisenberg_times[index])
                    data.prepare_reference(
                        transmissions=transmissions[index],
                        heisenberg_time=heisenberg_time
                        if np.isfinite(heisenberg_time)
                        else None,
                        backend=self._transmission_backends[result.coupling_multiplier],
                    )

    @override
    def _execute(self) -> None:
        self._prepare_references()
        start = perf_counter()
        ensemble = self.compound.ensemble
        density = ensemble.spectral_density
        factory = self._cdf_factory
        workspace = ScatteringWorkspace(
            (
                len(self.energies),
                self.compound.num_open_channels,
                self.compound.num_open_channels,
            ),
            ensemble.complex_dtype,
            delay=True,
        )
        for (
            reaction,
            reaction_2,
            eigenvalues,
        ) in self.compound.reaction_matrix_pair_stream(
            energies=self.energies,
            indices=self.indices,
            observe=self._observe_draw,
        ):
            coefficients = density.compute_variate_coeffs(eigenvalues)
            cdfs = factory.build_interpolators_from_coeffs(coefficients)
            for result in self._results:
                self._accumulate_reaction_pair(
                    workspace, reaction, reaction_2, result, cdfs=cdfs
                )
        self.manifest.execution["monte_carlo_seconds"] = perf_counter() - start
        self._finalize()

    def _accumulate_time_delays(
        self,
        delays: np.ndarray,
        result: TimeDelayStatisticsResult,
        *,
        cdfs: tuple[FloatFunction, ...],
        eigenvectors: np.ndarray | None = None,
    ) -> None:
        ensemble = self.compound.ensemble
        if delays.shape != (len(self.energies), self.compound.num_open_channels):
            raise ValueError("Time delays must match the energy and open-channel counts.")
        weisskopf_times = self._weisskopf_times[result.coupling_multiplier]
        proper_references = self._heisenberg_times / self.compound.num_open_channels
        transmissions = self._transmission_coefficients[result.coupling_multiplier]
        if self._uniform_couplings:
            denominators = np.mean(transmissions, axis=1)[:, None]
        else:
            if eigenvectors is None or eigenvectors.shape != (
                len(self.energies),
                self.compound.num_open_channels,
                self.compound.num_open_channels,
            ):
                raise ValueError(
                    "Unequal couplings require the channel-space delay eigenvectors."
                )
            denominators = np.einsum(
                "eab,ea->eb", np.abs(eigenvectors) ** 2, transmissions
            )
        collision_times = np.full_like(delays, np.nan, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            np.divide(
                delays,
                denominators,
                out=collision_times,
                where=np.isfinite(denominators) & (denominators > 0),
            )
        result.raw_buffers.accumulate_raw_time_delays(
            delays,
            weisskopf_times=weisskopf_times,
            proper_reference_times=proper_references,
        )
        result.wgt_unfolded_buffers.accumulate_unfolded_time_delays(
            delays,
            energies=self.energies,
            cdf=ensemble.spectral_density.weight_cdf,
            dimension=ensemble.dimension,
            weisskopf_times=weisskopf_times,
            proper_reference_times=proper_references,
        )
        for cdf, buffers in zip(cdfs, result.var_unfolded_buffers, strict=True):
            buffers.accumulate_unfolded_time_delays(
                delays,
                energies=self.energies,
                cdf=cdf,
                dimension=ensemble.dimension,
                weisskopf_times=weisskopf_times,
                proper_reference_times=proper_references,
            )
        result.raw_collision_buffers.accumulate_raw_time_delays(
            collision_times,
            weisskopf_times=weisskopf_times,
        )
        result.wgt_unfolded_collision_buffers.accumulate_unfolded_time_delays(
            collision_times,
            energies=self.energies,
            cdf=ensemble.spectral_density.weight_cdf,
            dimension=ensemble.dimension,
            weisskopf_times=weisskopf_times,
        )

    def _accumulate_reaction_pair(
        self,
        workspace: ScatteringWorkspace,
        reaction: np.ndarray,
        reaction_2: np.ndarray,
        result: TimeDelayStatisticsResult,
        *,
        cdfs: tuple[FloatFunction, ...],
    ) -> None:
        scale = result.coupling_multiplier**2
        if self._uniform_couplings:
            delays = workspace.delays(reaction, reaction_2, scale)
            eigenvectors = None
        else:
            delays, eigenvectors = np.linalg.eigh(
                workspace.wigner_smith(reaction, reaction_2, scale)
            )
        if not np.isfinite(delays).all() or np.any(np.diff(delays, axis=-1) < 0):
            raise np.linalg.LinAlgError("Invalid delay spectrum")
        if eigenvectors is not None and not np.isfinite(eigenvectors).all():
            raise np.linalg.LinAlgError("Invalid delay eigenvectors")
        self._accumulate_time_delays(delays, result, cdfs=cdfs, eigenvectors=eigenvectors)
