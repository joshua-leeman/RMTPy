import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from ....grids import compute_bin_centers
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot, format_coupling_label
from ...plot_axes import ConfigurableAxes, PlotAxes
from ...plot_legend import PlotLegend, curve_with_error_label
from .complex_energy_histogram_data import ComplexEnergyHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class ComplexEnergyHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-0.5, 0.5)
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    yticks: tuple[float, ...] = tuple(range(-4, 5, 2))
    yticks_minor: tuple[float, ...] = tuple()
    ylabel: str = r"$\log_{10}(\Gamma / E_0)$"
    ytick_labels: tuple[str, ...] = ("$-4.0$", "$-2.0$", "$0.0$", "$+2.0$", "$+4.0$")

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        _ = axes.tick_params(axis="x", which="minor", length=self.tick_length / 2)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ComplexEnergyHistogramPlot(Plot[ComplexEnergyHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=ComplexEnergyHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (-1.2, 1.2)
    ylim: tuple[float, float] = (-5.0, 5.0)

    histogram_zorder: int = 1
    histogram_alpha: float = 1.0
    histogram_color: str = "OrangeRed"
    histogram_legend: str = "simulation"

    width_curve_zorder: int = 2
    width_curve_alpha: float = 1.0
    width_curve_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    width_curve_color: str = "Cyan"
    width_curve_legend: str = r"$\ensavg{\Gamma(E)}$"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend, self.width_curve_legend)
        legend_handles = (
            Patch(color=self.histogram_color, alpha=self.histogram_alpha),
            Line2D(
                [0],
                [0],
                color=self.width_curve_color,
                alpha=self.width_curve_alpha,
                linewidth=self.width_curve_width,
            ),
        )

        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            on_black_background=True,
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        coupling_label = format_coupling_label(self.compound)

        self.axes.title = (
            "Pole Distribution: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{coupling_label}}}"
        )

        self.scale_limits_and_ticks(
            x=lambda value: (
                value + sum(ensemble.spectral_support) / 2 / ensemble.spectral_radius
            ),
            y=lambda value: 10**value,
            x_label_scale=1.0,
        )

        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        set_xscale = cast(Callable[..., object], self.ax.set_xscale)
        _ = set_xscale("linear")
        set_yscale = cast(Callable[..., object], self.ax.set_yscale)
        _ = set_yscale("log", base=10)
        _ = self.ax.yaxis.set_minor_formatter(NullFormatter())
        _ = self.ax.set_facecolor("Black")
        tick_params = cast(Callable[..., object], self.ax.tick_params)
        _ = tick_params(axis="both", which="both", color="White")
        histogram = self.data.histogram.copy()
        positive_values = histogram[histogram > 0.0]

        if positive_values.size:
            histogram[histogram == 0.0] = np.nan
            color_min = float(np.min(positive_values))
            color_max = float(np.max(positive_values))
            if color_min == color_max:
                color_max = cast(np.float64, np.nextafter(color_max, np.inf))
            x_mesh, y_mesh = np.meshgrid(
                self.data.x_bins,
                self.data.y_bins,
                indexing="ij",
            )
            pcolormesh = cast(Callable[..., object], self.ax.pcolormesh)
            _ = pcolormesh(
                x_mesh,
                y_mesh,
                histogram,
                shading="flat",
                cmap="magma",
                norm=LogNorm(vmin=color_min, vmax=color_max),
                alpha=self.histogram_alpha,
                zorder=self.histogram_zorder,
            )
            resonance_centers = compute_bin_centers(self.data.x_bins)
            average_width_given_center = self.data.conditional_average_vertical_values
            self.draw_curve(
                resonance_centers,
                average_width_given_center,
                color=self.width_curve_color,
                alpha=self.width_curve_alpha,
                width=self.width_curve_width,
                zorder=self.width_curve_zorder,
                label=self.width_curve_legend,
            )
            self.draw_uncertainty_band(
                resonance_centers,
                average_width_given_center,
                self.data.conditional_average_vertical_values_standard_error,
                color=self.width_curve_color,
                zorder=self.width_curve_zorder,
                legend_index=1,
                legend_line=self.ax.lines[0],
                legend_label=curve_with_error_label(
                    self.legend.labels[1],
                    r"\delta_\Gamma(E)",
                ),
            )

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedComplexEnergyHistogramAxes(ComplexEnergyHistogramAxes):
    ylabel: str = r"$\log_{10}\gamma$"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedComplexEnergyHistogramPlot(ComplexEnergyHistogramPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedComplexEnergyHistogramAxes)
