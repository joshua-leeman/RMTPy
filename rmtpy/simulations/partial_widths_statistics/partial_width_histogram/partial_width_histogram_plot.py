import dataclasses
from typing import ClassVar, override

from ....compounds import SYKCompoundEnsemble
from ...plot_axes import PlotAxes, power_of_ten_labels
from ..width_histogram_plot import MeanScaledWidthHistogramPlot
from .partial_width_histogram_data import PartialWidthHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class PartialWidthHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = tuple(range(-2, 2))
    xticks_minor: tuple[float, ...] = ()
    xtick_labels: tuple[str, ...] = power_of_ten_labels(xticks)

    yticks: tuple[float, ...] = tuple(range(-3, 2))
    yticks_minor: tuple[float, ...] = ()
    ytick_labels: tuple[str, ...] = power_of_ten_labels(yticks)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class PartialWidthHistogramPlot(MeanScaledWidthHistogramPlot[PartialWidthHistogram]):
    _width_kind: ClassVar[str] = "partial"

    axes: PlotAxes = dataclasses.field(default_factory=PartialWidthHistogramAxes)
    xlim: tuple[float, float] = (-2.4, 1.4)
    histogram_color: str = "DarkCyan"

    @property
    @override
    def _porter_thomas_available(self) -> bool:
        compound = self.compound
        return not (
            isinstance(compound, SYKCompoundEnsemble)
            and compound.ensemble.dyson_index == 1
            and not compound.opening_preserves_antiunitary((self.data.channel_index,))
        )
