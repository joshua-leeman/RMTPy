from collections.abc import Callable, Iterable, Iterator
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
from .partial_width_histogram import PartialWidthHistogram, PartialWidthHistogramPlot
from .total_width_histogram import TotalWidthHistogram, TotalWidthHistogramPlot

type WidthHistogram = PartialWidthHistogram | TotalWidthHistogram


def load_partial_widths_statistics_simulation(
    *,
    directory: str | Path,
) -> PartialWidthsStatisticsSimulation:
    return PartialWidthsStatisticsSimulation.load(directory)


def plot_partial_widths_statistics_simulation(*, directory: str | Path) -> None:
    simulation = load_partial_widths_statistics_simulation(directory=directory)
    simulation.plot(directory)


def run_partial_widths_statistics_simulation(
    *,
    compound: CompoundEnsemble,
    width_indices: Iterable[Iterable[int]],
    realizs: int,
    indices: tuple[int, ...] | None = None,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
) -> PartialWidthsStatisticsSimulation:
    simulation = PartialWidthsStatisticsSimulation(
        compound=compound,
        width_indices=width_indices,
        realizs=realizs,
        indices=indices,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(destination_directory)

    return simulation


def to_width_indices(
    width_indices: Iterable[Iterable[int]],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(index) for index in width_index) for width_index in width_indices
    )


def _validate_width_indices(
    simulation: PartialWidthsStatisticsSimulation,
    _: object,
    width_indices: tuple[tuple[int, ...], ...],
) -> None:
    if not width_indices:
        raise ValueError("`width_indices` must contain at least one selection.")
    if len(set(width_indices)) != len(width_indices):
        raise ValueError("`width_indices` must contain unique selections.")

    dimension = simulation.compound.ensemble.dimension
    num_open_channels = simulation.compound.num_open_channels
    for width_index in width_indices:
        if len(width_index) not in (1, 2):
            raise ValueError(
                "Each width index must be `(state,)` for a total width or "
                + "`(state, channel)` for a partial width.",
            )
        state_index = width_index[0]
        if not 0 <= state_index < dimension:
            raise ValueError(
                f"Width state index must be in [0, {dimension}), got {state_index}.",
            )
        if len(width_index) == 2:
            channel_index = width_index[1]
            if not 0 <= channel_index < num_open_channels:
                raise ValueError(
                    "Width channel index must be in "
                    + f"[0, {num_open_channels}), got {channel_index}.",
                )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class PartialWidthsStatisticsSimulation(Simulation):
    compound: CompoundEnsemble = attrs.field(converter=CompoundEnsemble.create)
    width_indices: tuple[tuple[int, ...], ...] = attrs.field(
        converter=to_width_indices,
        validator=_validate_width_indices,
    )

    width_histogram_buffers: tuple[WidthHistogram, ...] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        histograms: list[WidthHistogram] = []
        for width_index in self.width_indices:
            if len(width_index) == 2:
                histogram = PartialWidthHistogram.create(
                    state_index=width_index[0], channel_index=width_index[1]
                )
            else:
                histogram = TotalWidthHistogram.create(state_index=width_index[0])
            histograms.append(histogram)

        object.__setattr__(self, "width_histogram_buffers", tuple(histograms))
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
    def __iter__(self) -> Iterator[Data]:
        yield from self.width_histogram_buffers

    @override
    def plot(self, directory: str | Path, /) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")

        directory = Path(directory)
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")

        for data in self:
            plot_cls: type[object]
            if isinstance(data, PartialWidthHistogram):
                plot_cls = PartialWidthHistogramPlot
            elif isinstance(data, TotalWidthHistogram):
                plot_cls = TotalWidthHistogramPlot
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")

            plot_factory = cast(Callable[..., Plot], plot_cls)
            plot = plot_factory(data=data, context=self.manifest)
            plot.plot(directory / data.to_path.parent)

    @override
    def _execute(self) -> None:
        for partial_widths in self.compound.partial_widths_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            self._accumulate_partial_widths(partial_widths)

        self._finalize()

    def _accumulate_partial_widths(
        self, partial_widths: np.ndarray[tuple[int, int], np.dtype[np.floating]]
    ) -> None:
        for histogram in self.width_histogram_buffers:
            if isinstance(histogram, PartialWidthHistogram):
                width = float(cast(np.floating, partial_widths[histogram.index]))
            else:
                width = float(np.sum(partial_widths[histogram.state_index]))
            histogram.add_histogram_contribution(np.array([width], dtype=np.float64))
