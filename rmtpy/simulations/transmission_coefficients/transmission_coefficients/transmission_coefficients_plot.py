import dataclasses
from pathlib import Path
from typing import override

from matplotlib.lines import Line2D

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot, format_coupling_label
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend, curve_with_error_label
from .transmission_coefficients_data import TransmissionCoefficientsData


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-1.5, -0.5, 0.5, 1.5)
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    ylabel: str = "$T_a(E)$"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsPlot(Plot[TransmissionCoefficientsData]):
    axes: PlotAxes = dataclasses.field(default_factory=TransmissionCoefficientsAxes)

    xlim: tuple[float, float] = (-1.8, 1.8)
    ylim: tuple[float, float] = (0.0, 1.2)

    line_zorder: int = 2
    line_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    line_alpha: float = 1.0
    line_color: str = "#7b2d26"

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
        channel_index = self.data.channel_index

        self.scale_limits_and_ticks(
            x=lambda value: (
                value * ensemble.spectral_radius + sum(ensemble.spectral_support) / 2
            ),
            x_label_scale=ensemble.spectral_radius,
        )
        self.xlim = ensemble.spectral_density.plot_range
        self.axes.ylabel = f"$T_{{{channel_index}}}(E)$"
        coupling_label = format_coupling_label(self.compound)

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=(coupling_label,),
            loc="upper right",
            bbox=(0.98, 0.95),
        )

        self.axes.title = (
            "Transmission Coefficients: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", $a = {{{channel_index}}}$"
        )

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        self.draw_curve(
            self.data.energies,
            self.data.transmission_coefficients,
            color=self.line_color,
            alpha=self.line_alpha,
            width=self.line_width,
            zorder=self.line_zorder,
            label=self.axes.ylabel,
        )
        self.draw_uncertainty_band(
            self.data.energies,
            self.data.transmission_coefficients,
            self.data.transmission_coefficients_standard_error,
            color=self.line_color,
            zorder=self.line_zorder,
            legend_index=0,
            legend_line=self.ax.lines[0],
            legend_label=curve_with_error_label(
                self.axes.ylabel,
                f"\\delta_{{T_{{{self.data.channel_index}}}}}(E)",
            )
            + f", {self.legend.labels[0]}",
        )

        self.finish_plot(path=path)
