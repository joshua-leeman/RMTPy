import dataclasses
from pathlib import Path
from typing import override

from matplotlib.lines import Line2D

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot, format_coupling_label
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend, curve_with_error_label
from .weisskopf_estimate_data import WeisskopfEstimateData


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class WeisskopfEstimateAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-0.5, 0.5)
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    ylabel: str = r"$\Gamma_{\mathrm{W}}(E)$"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class WeisskopfEstimatePlot(Plot[WeisskopfEstimateData]):
    axes: PlotAxes = dataclasses.field(default_factory=WeisskopfEstimateAxes)

    xlim: tuple[float, float] = (-1.0, 1.0)

    line_zorder: int = 2
    line_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    line_alpha: float = 1.0
    line_color: str = "#28536b"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_handles = (
            Line2D(
                [0],
                [0],
                color=self.line_color,
                alpha=self.line_alpha,
                linewidth=self.line_width,
            ),
        )

        ensemble = self.compound.ensemble

        self.scale_limits_and_ticks(
            x=lambda value: (
                value * ensemble.spectral_radius + sum(ensemble.spectral_support) / 2
            ),
            x_label_scale=ensemble.spectral_radius,
        )
        self.xlim = ensemble.spectral_density.plot_range
        coupling_label = format_coupling_label(self.compound)

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=(coupling_label,),
            loc="upper right",
            bbox=(0.74, 0.95),
        )

        self.axes.title = (
            "Weisskopf Estimate: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
        )

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        self.draw_curve(
            self.data.energies,
            self.data.weisskopf_estimate,
            color=self.line_color,
            alpha=self.line_alpha,
            width=self.line_width,
            zorder=self.line_zorder,
            label=self.axes.ylabel,
        )
        self.draw_uncertainty_band(
            self.data.energies,
            self.data.weisskopf_estimate,
            self.data.weisskopf_estimate_standard_error,
            color=self.line_color,
            zorder=self.line_zorder,
            legend_index=0,
            legend_line=self.ax.lines[0],
            legend_label=curve_with_error_label(
                self.axes.ylabel,
                r"\delta_{\Gamma_{\mathrm{W}}}(E)",
            )
            + f", {self.legend.labels[0]}",
        )

        self.finish_plot(path=path)
