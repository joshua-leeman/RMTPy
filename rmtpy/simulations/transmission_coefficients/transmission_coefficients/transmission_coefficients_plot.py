import dataclasses
from pathlib import Path
from typing import override

import numpy as np

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH
from ...coupling_sweep_plot import CouplingPlot
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from ..transmission_prediction import transmission_theory_label
from .transmission_coefficients_data import TransmissionCoefficientsData


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-1.5, -0.5, 0.5, 1.5)
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    ylabel: str = "$T_a(E)$"
    yticks: tuple[float, ...] = tuple(index / 5 for index in range(7))
    ytick_labels: tuple[str, ...] = tuple(f"${value:.1f}$" for value in yticks)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsPlot(CouplingPlot[TransmissionCoefficientsData]):
    axes: PlotAxes = dataclasses.field(default_factory=TransmissionCoefficientsAxes)

    xlim: tuple[float, float] = (-1.8, 1.8)
    ylim: tuple[float, ...] = (0.0, 1.25)

    line_zorder: int = 2
    line_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    line_alpha: float = 1.0
    line_color: str = "#7b2d26"

    @property
    @override
    def _nonnegative_ordinate(self) -> bool:
        return True

    @property
    @override
    def _needs_ylim_padding(self) -> bool:
        return False

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        ensemble = self.compound.ensemble
        channel_index = self.data.channel_index
        radius = ensemble.spectral_radius
        center = sum(ensemble.spectral_support) / 2

        self.scale_limits_and_ticks(
            x=lambda value: value * radius + center,
            x_label_scale=radius,
        )
        self.xlim = ensemble.spectral_density.plot_range
        self.axes.xticks_minor = tuple(
            tick
            for tick in self.axes.xticks_minor
            if self.xlim[0] <= tick <= self.xlim[1]
        )
        self.axes.ylabel = f"$T_{{{channel_index}}}(E)$"
        self.axes.title = self.simulation_title(
            f"Transmission Coefficients $a = {channel_index}$"
        )

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        errors = self.data.transmission_coefficients_standard_error
        displayed_errors = None
        if self.show_uncertainty and np.any(np.isfinite(errors) & (errors >= 0)):
            displayed_errors = np.where(
                np.isfinite(errors) & (errors >= 0), errors, np.nan
            )

        measured_label = self.monte_carlo_label()
        theory_label = transmission_theory_label(self.data.theory_backend)
        self.legend: PlotLegend = PlotLegend(
            labels=(measured_label, theory_label)
            if self.data.theory_computed
            else (measured_label,),
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        self.build_figure()

        measured = self.draw_measurement(
            self.data.energies,
            self.data.transmission_coefficients,
            displayed_errors,
            label=measured_label,
        )
        if self.data.theory_computed:
            self.draw_curve(
                self.data.theory_energies,
                self.data.theory_transmission_coefficients,
                color=self.line_color,
                alpha=self.line_alpha,
                width=self.line_width,
                zorder=self.line_zorder,
                label=theory_label,
            )
        self.legend.handles = (
            (measured, self.ax.lines[-1]) if self.data.theory_computed else (measured,)
        )
        self._rendered_legend: PlotLegend = dataclasses.replace(self.legend)
        self.finish_plot(path=path)
