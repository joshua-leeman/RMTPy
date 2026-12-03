import dataclasses
from typing import ClassVar, override

from ...base_plot import SpacingHistogramPlot
from ...plot_axes import PlotAxes, SpacingHistogramAxes
from .nn_spacings_histogram_data import SpacingsHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class SpacingsHistogramAxes(SpacingHistogramAxes):
    pass


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class SpacingsHistogramPlot(SpacingHistogramPlot[SpacingsHistogram]):
    _histogram_title: ClassVar[str] = "NNS PDF"

    axes: PlotAxes = dataclasses.field(default_factory=SpacingsHistogramAxes)

    @property
    @override
    def _mean_spacing(self) -> float:
        return self.data.global_mean_spacing


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpacingsHistogramAxes(SpacingHistogramAxes):
    pass


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpacingsHistogramPlot(SpacingsHistogramPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedSpacingsHistogramAxes)
