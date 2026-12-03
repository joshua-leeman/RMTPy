import dataclasses
from typing import ClassVar, override

from ...base_plot import SpacingHistogramPlot
from ...plot_axes import PlotAxes, SpacingHistogramAxes
from .resonance_spacing_histogram_data import ResonanceSpacingHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class ResonanceSpacingHistogramAxes(SpacingHistogramAxes):
    pass


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceSpacingHistogramPlot(SpacingHistogramPlot[ResonanceSpacingHistogram]):
    _histogram_title: ClassVar[str] = "Resonance NNS PDF"

    axes: PlotAxes = dataclasses.field(default_factory=ResonanceSpacingHistogramAxes)

    @property
    @override
    def _mean_spacing(self) -> float:
        return self.data.global_mean_spacing


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceSpacingHistogramAxes(SpacingHistogramAxes):
    pass


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceSpacingHistogramPlot(ResonanceSpacingHistogramPlot):
    axes: PlotAxes = dataclasses.field(
        default_factory=UnfoldedResonanceSpacingHistogramAxes
    )
