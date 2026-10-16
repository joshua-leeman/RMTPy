import dataclasses
from pathlib import Path
from typing import override

from matplotlib.patches import Patch

from ...base_plot import Plot, format_coupling_label
from ...plot_axes import PlotAxes, configure_coefficient_histogram_axes
from ...plot_legend import PlotLegend
from .resonance_coefficients_histogram_data import ResonanceCoefficientsHistogram


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceCoefficientsHistogramPlot(Plot[ResonanceCoefficientsHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=PlotAxes)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "OrangeRed"
    histogram_legend: str = "simulation"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend,)
        legend_handles = (Patch(color=self.histogram_color, alpha=self.histogram_alpha),)

        coefficient_degree = self.data.degree
        self.axes.xlabel = f"$c_{{{coefficient_degree}}}$"
        self.axes.ylabel = f"$P(c_{{{coefficient_degree}}})$"
        horizontal_limits, vertical_limits = configure_coefficient_histogram_axes(
            self.data,
            self.axes,
        )
        self.xlim: tuple[float, ...] = horizontal_limits
        self.ylim: tuple[float, ...] = vertical_limits
        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )
        coupling_label = format_coupling_label(self.compound)

        self.axes.title = (
            "Resonance Coefficients: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{coupling_label}}}"
        )

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        if not self._derived_attributes_are_set:
            self.set_derived_attributes()

        self.build_figure()

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        self.finish_plot(path=path)
