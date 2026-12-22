from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import replace
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Literal, cast, override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...compounds._scattering import ReactionMatrixWorkspace, ScatteringWorkspace
from ...scattering import ChannelIndices
from ...validators import is_finite_number
from ..base_data import Data
from ..base_plot import Plot
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..correlation_statistics import to_correlation_indices, validate_correlation_compound
from ..coupling_sweep import (
    DEFAULT_COUPLING_MULTIPLIERS,
    CouplingSweepSimulation,
)
from ..enums import ExecutionState
from ..measurement_grids import NUM_ENERGY_POINTS
from ..raw_transmission_theory import NUM_RAW_THEORY_POINTS
from ..scattering_diagnostics import (
    accuracy_options,
    copy_accuracy,
    validate_accuracy_options,
)
from ..theory_lifecycle import finalize_theory, reuse_theory_allowed
from .resonance_reference import ResonanceReference, TransmissionReferenceRun
from .transmission_coefficients import (
    TransmissionCoefficientsData,
    TransmissionCoefficientsPlot,
)
from .transmission_coefficients_theory import (
    predict_transmission,
)
from .transmission_prediction import TransmissionPrediction
from .weisskopf_estimate import WeisskopfEstimateData, WeisskopfEstimatePlot
from .zero_separation_correlations import (
    ZeroSeparationCorrelationsData,
    ZeroSeparationCorrelationsPlot,
)

NUM_THEORY_POINTS: int = NUM_RAW_THEORY_POINTS


def load_transmission_coefficients_simulation(
    *,
    directory: str | Path,
) -> TransmissionCoefficientsSimulation:
    return TransmissionCoefficientsSimulation.load(directory)


def plot_transmission_coefficients_simulation(
    *,
    directory: str | Path,
    show_uncertainty: bool = True,
    overwrite: bool = False,
) -> None:
    simulation = load_transmission_coefficients_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty, overwrite=overwrite)


def run_transmission_coefficients_simulation(
    *,
    compound: CompoundEnsemble,
    channel_indices: int | Iterable[int],
    correlation_indices: Iterable[ChannelIndices],
    realizs: int,
    indices: tuple[int, ...] | None = None,
    coupling_multipliers: object = DEFAULT_COUPLING_MULTIPLIERS,
    compute_theory: bool = True,
    theory_inner_order: int = 64,
    theory_inner_mode: str = "auto",
    theory_max_inner_order: int | None = None,
    theory_on_nonconvergence: str = "warn",
    theory_atol: float = 1e-7,
    theory_rtol: float = 1e-6,
    resonance_statistics_manifest: str | Path | None = None,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    show_uncertainty: bool = True,
) -> TransmissionCoefficientsSimulation:
    simulation = TransmissionCoefficientsSimulation(
        compute_theory=compute_theory,
        resonance_statistics_manifest=resonance_statistics_manifest,
        compound=compound,
        channel_indices=channel_indices,
        correlation_indices=correlation_indices,
        theory_inner_order=theory_inner_order,
        theory_inner_mode=theory_inner_mode,
        theory_max_inner_order=theory_max_inner_order,
        theory_on_nonconvergence=theory_on_nonconvergence,
        theory_atol=theory_atol,
        theory_rtol=theory_rtol,
        realizs=realizs,
        indices=indices,
        coupling_multipliers=coupling_multipliers,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(destination_directory, show_uncertainty=show_uncertainty)
        simulation._after_persist(
            destination_directory, replot=True, show_uncertainty=show_uncertainty
        )

    return simulation


def to_channel_selection(channel_indices: object) -> tuple[int, ...]:
    if isinstance(channel_indices, np.ndarray) and channel_indices.ndim == 0:
        index_values = (channel_indices.item(),)
    elif np.isscalar(channel_indices):
        index_values = (channel_indices,)
    else:
        try:
            index_values = tuple(cast(Iterable[int], channel_indices))
        except TypeError as exc:
            raise TypeError(
                "`channel_indices` must be an integer or one-dimensional iterable "
                + "of integers.",
            ) from exc
    normalized_indices: list[int] = []
    for channel_index in index_values:
        if isinstance(channel_index, (bool, np.bool_)) or not isinstance(
            channel_index,
            Integral,
        ):
            raise TypeError("`channel_indices` must contain integer channel indices.")
        normalized_indices.append(int(channel_index))

    return tuple(normalized_indices)


def _validate_channel_indices(
    simulation: TransmissionCoefficientsSimulation,
    _: object,
    channel_indices: tuple[int, ...],
) -> None:
    if not channel_indices:
        raise ValueError("`channel_indices` must contain at least one channel index.")
    if len(set(channel_indices)) != len(channel_indices):
        raise ValueError("`channel_indices` must contain unique channel indices.")

    for channel_index in channel_indices:
        if not 0 <= channel_index < simulation.compound.num_open_channels:
            raise ValueError(
                "Channel index must be in "
                + f"[0, {simulation.compound.num_open_channels}), got {channel_index}.",
            )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsResult:
    coupling_multiplier: float
    transmission_data: tuple[TransmissionCoefficientsData, ...]
    weisskopf_data: WeisskopfEstimateData
    correlation_data: ZeroSeparationCorrelationsData

    def __iter__(
        self,
    ) -> Iterator[
        TransmissionCoefficientsData
        | WeisskopfEstimateData
        | ZeroSeparationCorrelationsData
    ]:
        yield from self.transmission_data
        yield self.weisskopf_data
        yield self.correlation_data


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsSimulation(
    CouplingSweepSimulation[TransmissionCoefficientsResult]
):
    compound: CompoundEnsemble = attrs.field(
        converter=CompoundEnsemble.create,
        validator=validate_correlation_compound,
    )
    compute_theory: bool = attrs.field(
        default=True,
        validator=attrs.validators.instance_of(bool),
    )
    resonance_statistics_manifest: Path | None = attrs.field(
        default=None,
        converter=lambda value: None if value is None else Path(value).absolute(),
    )
    resonance_reference: ResonanceReference | None = attrs.field(
        default=None,
        init=False,
        repr=False,
    )
    channel_indices: tuple[int, ...] = attrs.field(
        converter=to_channel_selection,
        validator=_validate_channel_indices,
    )
    correlation_indices: tuple[ChannelIndices, ...] = attrs.field(
        converter=to_correlation_indices
    )
    theory_inner_order: int = attrs.field(
        default=64,
        validator=(attrs.validators.instance_of(int), attrs.validators.ge(8)),
    )
    theory_inner_mode: str = attrs.field(
        default="auto", validator=attrs.validators.in_(("auto", "fixed"))
    )
    theory_max_inner_order: int | None = attrs.field(default=None)
    theory_on_nonconvergence: str = attrs.field(
        default="warn", validator=attrs.validators.in_(("warn", "raise"))
    )
    theory_atol: float = attrs.field(
        default=1e-7,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0)),
    )
    theory_rtol: float = attrs.field(
        default=1e-6,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0)),
    )

    energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )

    theory_energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        validate_accuracy_options(self)
        ensemble = self.compound.ensemble
        energy_range = ensemble.spectral_density.plot_range
        energies = np.linspace(
            *energy_range,
            NUM_ENERGY_POINTS,
            dtype=np.float64,
        )
        energies.flags.writeable = False
        object.__setattr__(self, "energies", energies)

        theory_energies = np.linspace(*energy_range, NUM_THEORY_POINTS, dtype=np.float64)
        theory_energies.flags.writeable = False
        object.__setattr__(self, "theory_energies", theory_energies)

        results = []
        for multiplier in self.coupling_multipliers:
            channels = tuple(
                TransmissionCoefficientsData.create(
                    energies=self.energies,
                    theory_energies=self.theory_energies,
                    channel_index=index,
                )
                for index in self.channel_indices
            )
            weisskopf = WeisskopfEstimateData.create(
                energies=self.energies,
                theory_energies=self.theory_energies,
                num_open_channels=self.compound.num_open_channels,
            )
            correlation = ZeroSeparationCorrelationsData(
                file_name="zero_separation_correlations",
                energies=self.energies,
                theory_energies=self.theory_energies,
                num_open_channels=self.compound.num_open_channels,
                correlation_indices=self.correlation_indices,
            )
            for data in (*channels, weisskopf, correlation):
                object.__setattr__(data, "coupling_multiplier", multiplier)
            results.append(
                TransmissionCoefficientsResult(
                    coupling_multiplier=multiplier,
                    transmission_data=channels,
                    weisskopf_data=weisskopf,
                    correlation_data=correlation,
                )
            )
        object.__setattr__(self, "_results", tuple(results))
        super().__attrs_post_init__()

    @property
    def _reference_run(self) -> TransmissionReferenceRun:
        return cast(TransmissionReferenceRun, cast(object, self))

    @override
    def __iter__(self) -> Iterator[Data]:
        for result in self._results:
            yield from result

    @override
    def plot(
        self,
        directory: str | Path,
        /,
        *,
        show_uncertainty: bool = True,
        overwrite: bool = False,
    ) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")

        directory = Path(directory)
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")

        for data in self:
            if isinstance(data, ZeroSeparationCorrelationsData):
                for component, indices in enumerate(data.correlation_indices):
                    destination = (
                        directory
                        / data.to_path.parent
                        / ("indices_" + "_".join(str(index) for index in indices))
                    )
                    for part in ("real", "imag"):
                        ZeroSeparationCorrelationsPlot(
                            data=data,
                            context=self.manifest,
                            component_index=component,
                            part=cast(Literal["real", "imag"], part),
                            show_uncertainty=show_uncertainty,
                            overwrite=overwrite,
                        ).plot(destination)
                continue
            plot_cls: type[object]
            if isinstance(data, TransmissionCoefficientsData):
                plot_cls = TransmissionCoefficientsPlot
            elif isinstance(data, WeisskopfEstimateData):
                plot_cls = WeisskopfEstimatePlot
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")

            plot_factory = cast(Callable[..., Plot], plot_cls)
            plot = plot_factory(
                data=data,
                context=self.manifest,
                show_uncertainty=show_uncertainty,
                overwrite=overwrite,
            )
            plot.plot(directory / data.to_path.parent)

        if self.resonance_reference is not None:
            from .resonance_weisskopf_plot import ResonanceWeisskopfPlot

            reference = self.resonance_reference
            ResonanceWeisskopfPlot(
                data=reference.histogram,
                context=reference.manifest,
                raw_theory=reference.theory,
                weisskopf_data=self.results[reference.coupling_multiplier].weisskopf_data,
                show_uncertainty=show_uncertainty,
                overwrite=overwrite,
            ).plot(directory / reference.directory(self._reference_run))

    @override
    def _save_auxiliary(self, directory: Path) -> tuple[Path, ...]:
        reference = self.resonance_reference
        if self.resonance_statistics_manifest is not None and reference is None:
            raise ValueError("Transmission result is missing its resonance reference.")
        return () if reference is None else reference.save(directory, self._reference_run)

    @override
    def _load_auxiliary(self, directory: Path) -> None:
        if self.resonance_statistics_manifest is not None:
            object.__setattr__(
                self,
                "resonance_reference",
                ResonanceReference.load(directory, self._reference_run),
            )

    @override
    def _merge_auxiliary(self, source: Simulation) -> None:
        source = cast(TransmissionCoefficientsSimulation, source)
        reference = source.resonance_reference
        if reference is not None:
            if self.resonance_reference is None:
                object.__setattr__(self, "resonance_reference", deepcopy(reference))
            else:
                self.resonance_reference.merge(reference)

    @override
    def _after_persist(
        self,
        directory: Path,
        *,
        replot: bool = False,
        show_uncertainty: bool = True,
    ) -> None:
        if self.resonance_reference is not None:
            self.resonance_reference.backfill(
                directory, replot=replot, show_uncertainty=show_uncertainty
            )

    @override
    def _execute(self) -> None:
        if self.resonance_statistics_manifest is not None:
            object.__setattr__(
                self,
                "resonance_reference",
                ResonanceReference.from_manifest(
                    self.resonance_statistics_manifest, self._reference_run
                ),
            )
        start = perf_counter()
        ensemble = self.compound.ensemble
        shape = (
            len(self.energies),
            self.compound.num_open_channels,
            self.compound.num_open_channels,
        )
        reaction_workspace = ReactionMatrixWorkspace(
            shape, ensemble.dimension, ensemble.complex_dtype, complex_energies=False
        )
        workspace = ScatteringWorkspace(shape, ensemble.complex_dtype)
        accumulation_seconds = 0.0
        for eigenvalues, eigenvectors in ensemble.eigsys_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            coupling, conjugated = self.compound._rotate_coupling_matrix_by_eigvecs(
                eigenvectors
            )
            reaction = reaction_workspace.evaluate(
                self.energies, eigenvalues, coupling, conjugated
            )
            for result in self._results:
                matrices = workspace.scattering(reaction, result.coupling_multiplier**2)
                accumulate_start = perf_counter()
                self._accumulate_scattering(matrices, result)
                accumulation_seconds += perf_counter() - accumulate_start
        self.manifest.execution["monte_carlo_seconds"] = (
            perf_counter() - start - accumulation_seconds
        )
        self.manifest.execution["accumulation_seconds"] = accumulation_seconds
        self._finalize()

    def _accumulate_scattering(
        self, matrices: np.ndarray, result: TransmissionCoefficientsResult
    ) -> None:
        diagonal = np.diagonal(matrices, axis1=1, axis2=2)
        for data, channel in zip(
            result.transmission_data, self.channel_indices, strict=True
        ):
            data.add_scattering_diagonal(diagonal[:, channel])
        result.weisskopf_data.add_scattering_diagonal(diagonal)
        result.correlation_data.accumulate_scattering(matrices)

    @override
    def _finalize(self) -> None:
        start = perf_counter()
        super()._finalize()
        self.manifest.execution["statistics_seconds"] = perf_counter() - start
        finalize_theory(self)

    @override
    def _theory_data(self) -> tuple[Data, ...]:
        return tuple(result.correlation_data for result in self._results)

    @override
    def _transmission_theory_data(self) -> tuple[Data, ...]:
        return tuple(self)

    def _compute_transmission_theory(self) -> None:
        reuse_reference = reuse_theory_allowed()
        timings = {}
        reference = self.resonance_reference
        if reference is not None and reuse_reference:
            reference.refresh_theory(self._reference_run)
        for result in self._results:
            start = perf_counter()
            matched = (
                reference is not None
                and result.coupling_multiplier == reference.coupling_multiplier
            )
            if (
                matched
                and reference is not None
                and reuse_reference
                and reference.theory.theory_computed
                and np.all(
                    np.isin(
                        result.weisskopf_data.theory_energies,
                        reference.theory.theory_energies,
                    )
                )
            ):
                theory = reference.theory.prediction(
                    energies=result.weisskopf_data.theory_energies
                )
            else:
                theory = predict_transmission(
                    energies=result.weisskopf_data.theory_energies,
                    compound=self.effective_compound(result.coupling_multiplier),
                )

            for data in result.transmission_data:
                data.theory_transmission_coefficients[:] = (
                    theory.transmission_coefficients[data.channel_index]
                )
                data.theory_mean_scattering_amplitude[:] = (
                    theory.mean_scattering_amplitudes[data.channel_index]
                )
            result.weisskopf_data.theory_weisskopf_estimate[:] = np.sum(
                theory.transmission_coefficients, axis=0
            ) / (2 * np.pi)
            result.correlation_data.theory_mean_s[:] = theory.mean_scattering_amplitudes
            result.correlation_data.theory_transmission_coefficients[:] = (
                theory.transmission_coefficients
            )
            for data in result:
                data.theory_diagnostics[:] = theory.diagnostics
                object.__setattr__(data, "theory_backend", theory.backend)
            timings[str(result.coupling_multiplier)] = perf_counter() - start
        self.manifest.execution["transmission_theory_seconds_by_multiplier"] = timings

    def _compute_theory(self) -> None:
        timings = {}
        for result in self._results:
            start = perf_counter()
            data = result.correlation_data
            theory = TransmissionPrediction(
                mean_scattering_amplitudes=data.theory_mean_s,
                transmission_coefficients=data.theory_transmission_coefficients,
                diagnostics=data.theory_diagnostics,
                backend=data.theory_backend,
                model_identifier=data.theory_model_identifier,
            )
            self._compute_correlation_theory(data, theory)
            timings[str(result.coupling_multiplier)] = perf_counter() - start
        self.manifest.execution["theory_seconds_by_multiplier"] = timings

    def _compute_correlation_theory(
        self, data: ZeroSeparationCorrelationsData, prediction: TransmissionPrediction
    ) -> None:
        from ..scattering_theory import (
            ScatteringTheoryInputs,
            evaluate_scattering_correlations,
        )

        messages = [[[] for _ in data.correlation_indices] for _ in range(2)]
        for index, energy in enumerate(data.theory_energies):
            inputs = ScatteringTheoryInputs(
                prediction=replace(
                    prediction,
                    mean_scattering_amplitudes=prediction.mean_scattering_amplitudes[
                        :, index : index + 1
                    ],
                    transmission_coefficients=prediction.transmission_coefficients[
                        :, index : index + 1
                    ],
                    diagnostics=prediction.diagnostics[index : index + 1],
                ),
                energy=float(energy),
            )
            references = evaluate_scattering_correlations(
                inputs=inputs,
                epsilon_over_d=[0.0],
                correlation_indices=data.correlation_indices,
                inner_order=self.theory_inner_order,
                **accuracy_options(self),
                atol=self.theory_atol,
                rtol=self.theory_rtol,
            )
            for theory, grid in enumerate(references):
                data.theory_correlation[theory, :, index] = grid.value[:, 0]
                data.theory_outer_error[theory, :, index] = grid.outer_error[:, 0]
                copy_accuracy(
                    data,
                    grid,
                    index=(theory, slice(None), index),
                    selection=(slice(None), 0),
                    work_index=(theory, index),
                )
                object.__setattr__(data, "theory_inner_order", grid.inner_order)
                for component in range(len(data.correlation_indices)):
                    messages[theory][component].append(
                        "\n".join(grid.messages[component][0])
                    )
        object.__setattr__(
            data,
            "theory_messages",
            tuple(tuple(tuple(row) for row in rows) for rows in messages),
        )
