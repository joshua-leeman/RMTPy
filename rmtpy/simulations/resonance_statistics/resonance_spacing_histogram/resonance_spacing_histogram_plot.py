import dataclasses
from pathlib import Path
from typing import override

import numpy as np

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot, format_coupling_label
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from ...spacing_references import SPACING_REFERENCE_LABELS, spacing_legend_handles
from .resonance_spacing_histogram_data import ResonanceSpacingHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class ResonanceSpacingHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0)
    xticks_minor: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5)
    xlabel: str = r"$s / \Delta$"
    xtick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$", "$3.0$", "$4.0$")

    yticks: tuple[float, ...] = (0.5, 1.0)
    yticks_minor: tuple[float, ...] = (0.25, 0.75)
    ylabel: str = r"$P(s) \Delta$"
    ytick_labels: tuple[str, ...] = ("$0.5$", "$1.0$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceSpacingHistogramPlot(Plot[ResonanceSpacingHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=ResonanceSpacingHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (0.0, 4.0)
    ylim: tuple[float, float] = (0.0, 1.2)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "Orange"
    histogram_legend: str = "simulation"

    surmise_zorder: int = 2
    surmise_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    surmise_alpha: float = 1.0

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend, *SPACING_REFERENCE_LABELS)
        legend_handles = spacing_legend_handles(
            histogram_color=self.histogram_color,
            histogram_alpha=self.histogram_alpha,
            width=self.surmise_width,
            alpha=self.surmise_alpha,
        )

        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )
        coupling_label = format_coupling_label(self.compound)

        self.axes.title = (
            "Resonance NNS PDF: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{coupling_label}}}"
        )
        mean_spacing = self.data.global_mean_spacing

        self.scale_limits_and_ticks(
            x=lambda value: value * mean_spacing,
            y=lambda value: value / mean_spacing,
        )

        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        spacings = np.linspace(*self.xlim, self.num_points)
        mean_spacing = self.data.global_mean_spacing
        self.draw_spacing_references(
            spacings,
            mean_spacing=mean_spacing,
            width=self.surmise_width,
            alpha=self.surmise_alpha,
            zorder=self.surmise_zorder,
        )

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceSpacingHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0)
    xticks_minor: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5)
    xlabel: str = r"$\sigma$"
    xtick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$", "$3.0$", "$4.0$")

    yticks: tuple[float, ...] = (0.5, 1.0)
    yticks_minor: tuple[float, ...] = (0.25, 0.75)
    ylabel: str = r"$P(\sigma)$"
    ytick_labels: tuple[str, ...] = ("$0.5$", "$1.0$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceSpacingHistogramPlot(ResonanceSpacingHistogramPlot):
    axes: PlotAxes = dataclasses.field(
        default_factory=UnfoldedResonanceSpacingHistogramAxes,
    )
