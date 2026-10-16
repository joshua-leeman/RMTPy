import dataclasses
from pathlib import Path
from typing import override

from matplotlib.patches import Patch

from ...base_plot import Plot
from ...plot_axes import PlotAxes, configure_coefficient_histogram_axes
from ...plot_legend import PlotLegend
from .spectral_coefficients_histogram_data import SpectralCoefficientsHistogram


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class SpectralCoefficientsHistogramPlot(Plot[SpectralCoefficientsHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=PlotAxes)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "RoyalBlue"
    histogram_legend: str = "simulation"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend,)
        legend_handles = (Patch(color=self.histogram_color, alpha=self.histogram_alpha),)

        coeff_degree = self.data.degree
        self.axes.xlabel = f"$c_{{{coeff_degree}}}$"
        self.axes.ylabel = f"$P(c_{{{coeff_degree}}})$"
        horizontal_limits, vertical_limits = configure_coefficient_histogram_axes(
            self.data,
            self.axes,
        )
        self.xlim: tuple[float, ...] = horizontal_limits
        self.ylim: tuple[float, ...] = vertical_limits

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )

        self.axes.title = "Spectral Coefficients: " + self.ensemble.to_latex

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
