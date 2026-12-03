import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, cast, override

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from ...grids import compute_bin_centers
from ..base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ..plot_axes import power_of_ten_labels
from ..plot_legend import PlotLegend
from .mean_scaled_histogram import MeanScaledHistogram


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class MeanScaledWidthHistogramPlot[PlotData: MeanScaledHistogram](Plot[PlotData], ABC):
    _width_kind: ClassVar[str] = "partial"

    xlim: tuple[float, float] = (-2.4, 1.4)
    ylim: tuple[float, float] = (-3.2, 1.2)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "DarkCyan"
    histogram_legend: str = "simulation"

    porter_thomas_zorder: int = 2
    porter_thomas_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    porter_thomas_alpha: float = 1.0
    porter_thomas_color: str = "Black"
    porter_thomas_legend: str = "Porter-Thomas"

    @property
    @abstractmethod
    def _porter_thomas_available(self) -> bool:
        raise NotImplementedError

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        legend_labels = (
            self.monte_carlo_label(self.histogram_legend),
            self.porter_thomas_legend,
        )
        legend_handles = (
            Patch(color=self.histogram_color, alpha=self.histogram_alpha),
            Line2D(
                [0],
                [0],
                color=self.porter_thomas_color,
                alpha=self.porter_thomas_alpha,
                linewidth=self.porter_thomas_width,
            ),
        )
        if not self._porter_thomas_available:
            legend_labels, legend_handles = legend_labels[:1], legend_handles[:1]

        indices = "".join(str(index) for index in self.data.index)
        width = rf"\Gamma_{{{indices}}}"
        self.axes.xlabel = rf"${width}/\overline{{{width}}}$"
        self.axes.ylabel = rf"$\overline{{{width}}}\,\widehat{{f}}_{{{width}}}$"
        self.axes.xtick_labels = power_of_ten_labels(self.axes.xticks)
        self.axes.ytick_labels = power_of_ten_labels(self.axes.yticks)

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.97, 0.95),
        )

        self.axes.title = self.simulation_title(
            f"{self._width_kind.title()} Width ${width}$ PDF"
        )

        self.scale_limits_and_ticks(x=lambda value: 10**value, y=lambda value: 10**value)

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        set_xscale = cast(Callable[..., object], self.ax.set_xscale)
        _ = set_xscale("log", base=10)
        set_yscale = cast(Callable[..., object], self.ax.set_yscale)
        _ = set_yscale("log", base=10)
        _ = self.ax.xaxis.set_minor_formatter(NullFormatter())
        _ = self.ax.yaxis.set_minor_formatter(NullFormatter())

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        if not self._porter_thomas_available:
            self.finish_plot(path=path)
            return
        widths = compute_bin_centers(self.data.bins)
        porter_thomas_pdf = self.compound.ensemble.porter_thomas_distribution(
            widths,
            num_open_channels=1
            if self._width_kind == "partial"
            else self.compound.num_open_channels,
        )

        self.draw_curve(
            widths,
            porter_thomas_pdf,
            color=self.porter_thomas_color,
            alpha=self.porter_thomas_alpha,
            width=self.porter_thomas_width,
            zorder=self.porter_thomas_zorder,
            label=self.porter_thomas_legend,
        )

        self.finish_plot(path=path)
