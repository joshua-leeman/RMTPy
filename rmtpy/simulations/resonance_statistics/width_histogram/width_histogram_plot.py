import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from ...base_plot import Plot, format_coupling_label
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from .width_histogram_data import WidthHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class WidthHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = tuple(range(-3, 4))
    xticks_minor: tuple[float, ...] = tuple()
    xlabel: str = r"$x = \log_{10} (\Gamma / E_0)$"
    xtick_labels: tuple[str, ...] = (
        "$-3.0$",
        "$-2.0$",
        "$-1.0$",
        "$0.0$",
        "$+1.0$",
        "$+2.0$",
        "$+3.0$",
    )

    yticks: tuple[float, ...] = tuple(range(-3, 4))
    yticks_minor: tuple[float, ...] = tuple()
    ylabel: str = "$P(x)$"
    ytick_labels: tuple[str, ...] = (
        "$-3.0$",
        "$-2.0$",
        "$-1.0$",
        "$0.0$",
        "$+1.0$",
        "$+2.0$",
        "$+3.0$",
    )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class WidthHistogramPlot(Plot[WidthHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=WidthHistogramAxes)

    xlim: tuple[float, float] = (-3.5, 3.5)
    ylim: tuple[float, float] = (-3.5, 3.5)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "SeaGreen"
    histogram_legend: str = "simulation"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend,)
        legend_handles = (Patch(color=self.histogram_color, alpha=self.histogram_alpha),)

        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )
        coupling_label = format_coupling_label(self.compound)

        self.axes.title = (
            "Pole-width PDF: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{coupling_label}}}"
        )

        self.scale_limits_and_ticks(x=lambda value: 10**value, y=lambda value: 10**value)

        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"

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

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedWidthHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = tuple(range(-3, 4))
    xlabel: str = r"$\zeta = \log_{10} \gamma$"
    xtick_labels: tuple[str, ...] = (
        "$-3.0$",
        "$-2.0$",
        "$-1.0$",
        "$0.0$",
        "$+1.0$",
        "$+2.0$",
        "$+3.0$",
    )

    yticks: tuple[float, ...] = tuple(range(-3, 4))
    ylabel: str = r"$P(\zeta)$"
    ytick_labels: tuple[str, ...] = (
        "$-3.0$",
        "$-2.0$",
        "$-1.0$",
        "$0.0$",
        "$+1.0$",
        "$+2.0$",
        "$+3.0$",
    )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedWidthHistogramPlot(WidthHistogramPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedWidthHistogramAxes)
