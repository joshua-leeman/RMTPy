import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from ....grids import compute_bin_centers
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from .partial_width_histogram_data import PartialWidthHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class PartialWidthHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = tuple(range(-2, 2))
    xticks_minor: tuple[float, ...] = ()
    xtick_labels: tuple[str, ...] = ("$-2.0$", "$-1.0$", "$0.0$", "$+1.0$")

    yticks: tuple[float, ...] = tuple(range(-3, 2))
    yticks_minor: tuple[float, ...] = ()
    ytick_labels: tuple[str, ...] = ("$-3.0$", "$-2.0$", "$-1.0$", "$0.0$", "$+1.0$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class PartialWidthHistogramPlot(Plot[PartialWidthHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=PartialWidthHistogramAxes)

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

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend, self.porter_thomas_legend)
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

        state_index = self.data.state_index
        channel_index = self.data.channel_index
        self.axes.xlabel = f"$\\log_{{10}} y_{{{state_index} {channel_index}}}$"
        self.axes.ylabel = f"$\\log_{{10}} P(y_{{{state_index} {channel_index}}})$"

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.97, 0.95),
        )

        self.axes.title = (
            "Partial Width PDF: "
            + self.compound.ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", $\\mu = {{{state_index}}}$, $a = {{{channel_index}}}$"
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

        widths = compute_bin_centers(self.data.bins)
        porter_thomas_pdf = self.compound.ensemble.porter_thomas_distribution(
            widths,
            num_open_channels=1,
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
