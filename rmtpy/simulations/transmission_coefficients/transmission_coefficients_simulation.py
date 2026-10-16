from collections.abc import Callable, Iterable, Iterator
from numbers import Integral
from pathlib import Path
from typing import cast, override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...ensembles import RandomMatrixEnsemble
from ..base_data import Data
from ..base_plot import Plot
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from .transmission_coefficients import (
    TransmissionCoefficientsData,
    TransmissionCoefficientsPlot,
)
from .weisskopf_estimate import WeisskopfEstimateData, WeisskopfEstimatePlot

NUM_ENERGY_POINTS: int = 500


def load_transmission_coefficients_simulation(
    *,
    directory: str | Path,
) -> TransmissionCoefficientsSimulation:
    return TransmissionCoefficientsSimulation.load(directory)


def plot_transmission_coefficients_simulation(
    *,
    directory: str | Path,
    show_uncertainty: bool = True,
) -> None:
    simulation = load_transmission_coefficients_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty)


def run_transmission_coefficients_simulation(
    *,
    compound: CompoundEnsemble,
    channel_indices: int | Iterable[int],
    realizs: int,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    show_uncertainty: bool = True,
) -> TransmissionCoefficientsSimulation:
    simulation = TransmissionCoefficientsSimulation(
        compound=compound,
        channel_indices=channel_indices,
        realizs=realizs,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(destination_directory, show_uncertainty=show_uncertainty)

    return simulation


def _normalize_channel_indices(channel_indices: object) -> tuple[int, ...]:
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
class TransmissionCoefficientsSimulation(Simulation):
    compound: CompoundEnsemble = attrs.field(converter=CompoundEnsemble.create)
    channel_indices: tuple[int, ...] = attrs.field(
        converter=_normalize_channel_indices,
        validator=_validate_channel_indices,
    )

    energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )

    mean_level_spacings: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        init=False,
        repr=False,
    )

    transmission_coefficient_buffers: tuple[TransmissionCoefficientsData, ...] = (
        attrs.field(
            init=False,
            repr=False,
        )
    )

    weisskopf_estimate_buffer: WeisskopfEstimateData = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        ensemble = self.compound.ensemble
        energy_range = ensemble.spectral_density.plot_range
        center = sum(energy_range) / 2
        energies = np.linspace(
            center + 1.5 * (energy_range[0] - center),
            center + 1.5 * (energy_range[1] - center),
            NUM_ENERGY_POINTS,
            dtype=np.float64,
        )
        energies.flags.writeable = False
        object.__setattr__(self, "energies", energies)

        spectral_density = np.asarray(
            ensemble.spectral_density.weight_pdf(energies), dtype=np.float64
        )
        if spectral_density.shape != energies.shape:
            raise ValueError("Spectral weight density must match the energy grid.")

        mean_level_spacings = np.full(len(energies), np.nan, dtype=np.float64)
        valid_density = np.isfinite(spectral_density) & (spectral_density > 0.0)
        mean_level_spacings[valid_density] = np.reciprocal(
            ensemble.dimension * spectral_density[valid_density]
        )
        mean_level_spacings.flags.writeable = False
        object.__setattr__(self, "mean_level_spacings", mean_level_spacings)

        transmission_coefficients = tuple(
            TransmissionCoefficientsData.create(energies=energies, channel_index=index)
            for index in self.channel_indices
        )
        object.__setattr__(
            self, "transmission_coefficient_buffers", transmission_coefficients
        )
        weisskopf_estimate = WeisskopfEstimateData.create(
            energies=energies,
            mean_level_spacings=mean_level_spacings,
            num_open_channels=self.compound.num_open_channels,
        )
        object.__setattr__(self, "weisskopf_estimate_buffer", weisskopf_estimate)
        super().__attrs_post_init__()

    @property
    @override
    def _rmg(self) -> RandomMatrixEnsemble:
        return self.compound.ensemble

    @property
    @override
    def _root_for_outputs(self) -> Path:
        return super()._root_for_outputs / self.compound.to_path

    @override
    def plot(self, directory: str | Path, /, *, show_uncertainty: bool = True) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")

        directory = Path(directory)
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")

        for data in self:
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
            )
            plot.plot(directory / data.to_path.parent)

    @override
    def _execute(self) -> None:
        expected_shape = (
            len(self.energies),
            self.compound.num_open_channels,
            self.compound.num_open_channels,
        )

        for scattering_matrices, _ in self.compound.scattering_matrix_stream(
            energies=self.energies,
            realizs=self.realizs,
        ):
            scattering_matrices = np.asarray(scattering_matrices)
            if scattering_matrices.shape != expected_shape:
                raise ValueError(
                    "Energy-resolved scattering matrices must have shape "
                    + f"{expected_shape}, got {scattering_matrices.shape}.",
                )

            scattering_diagonal = np.diagonal(scattering_matrices, axis1=1, axis2=2)

            for data, channel_index in zip(
                self.transmission_coefficient_buffers,
                self.channel_indices,
                strict=True,
            ):
                data.add_scattering_diagonal(scattering_diagonal[:, channel_index])

            self.weisskopf_estimate_buffer.add_scattering_diagonal(scattering_diagonal)

        self._finalize()

    @override
    def __iter__(self) -> Iterator[Data]:
        yield from self.transmission_coefficient_buffers
        yield self.weisskopf_estimate_buffer
