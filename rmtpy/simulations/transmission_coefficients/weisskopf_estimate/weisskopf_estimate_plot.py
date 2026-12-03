import dataclasses
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import NullFormatter

from ...._plotting import _nonnegative_curves, _set_tick_aligned_ylim
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH
from ...coupling_sweep_plot import CouplingPlot
from ...plot_axes import ConfigurableAxes, PlotAxes, power_of_ten_labels
from ...plot_legend import PlotLegend
from ..transmission_prediction import transmission_theory_label
from .weisskopf_estimate_data import WeisskopfEstimateData


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class WeisskopfEstimateAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-0.5, 0.5)
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")
    yticks: tuple[float, ...] = tuple(range(-4, 5, 2))
    yticks_minor: tuple[float, ...] = ()
    ytick_labels: tuple[str, ...] = power_of_ten_labels(yticks)
    ylabel: str = r"$\Gamma_{\mathrm{W}} / \overline{s}$"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class WeisskopfEstimatePlot(CouplingPlot[WeisskopfEstimateData]):
    axes: PlotAxes = dataclasses.field(default_factory=WeisskopfEstimateAxes)
    linear_ax: Axes = dataclasses.field(init=False, repr=False)
    _linear_axes: PlotAxes = dataclasses.field(init=False, repr=False)
    xlim: tuple[float, float] = (-1.2, 1.2)
    ylim: tuple[float, float] = (-5.0, 5.0)
    line_zorder: int = 2
    line_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    line_alpha: float = 1.0
    line_color: str = "#28536b"

    @property
    @override
    def _nonnegative_ordinate(self) -> bool:
        curves = [(self.data.energies, self.data.weisskopf_estimate)]
        if self.data.theory_computed:
            curves.append(
                (self.data.theory_energies, self.data.theory_weisskopf_estimate)
            )
        return _nonnegative_curves(*curves, xlim=self.xlim)

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return
        ensemble = self.compound.ensemble
        radius = ensemble.spectral_radius
        center = sum(ensemble.spectral_support) / 2
        self.scale_limits_and_ticks(
            x=lambda value: value * radius + center,
            x_label_scale=radius,
            y=lambda value: 10**value,
        )
        self.xlim = (float(self.data.energies[0]), float(self.data.energies[-1]))
        self.axes.title = self.simulation_title("Weisskopf Estimate")
        self._linear_axes = dataclasses.replace(
            self.axes,
            xlabel="",
            ylabel=r"$\Gamma_{\mathrm{W}} / \overline{s}$",
            yticks=(),
            yticks_minor=(),
            ytick_labels=(),
        )
        self.axes.title = ""
        self._derived_attributes_are_set = True

    @override
    def build_figure(self) -> None:
        super().build_figure()
        width, height = self.fig.get_size_inches()
        self.fig.set_size_inches(width, 1.5 * height)
        grid = self.fig.add_gridspec(2, 1, hspace=0.12)
        self.ax.set_subplotspec(grid[1])
        self.linear_ax = self.fig.add_subplot(grid[0], sharex=self.ax)
        self.linear_ax.tick_params(axis="x", labelbottom=False)

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        measured_label = self.monte_carlo_label()
        theory_label = transmission_theory_label(self.data.theory_backend)
        self.legend = PlotLegend(
            labels=(measured_label, theory_label)
            if self.data.theory_computed
            else (measured_label,),
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        self.build_figure()
        self.ax.set_yscale("log", base=10, nonpositive="clip")
        self.ax.yaxis.set_minor_formatter(NullFormatter())
        for axis in (self.ax, self.linear_ax):
            values = self.data.weisskopf_estimate
            valid = np.isfinite(values)
            if axis is self.ax:
                valid &= values > 0
            errors = self.data.weisskopf_estimate_standard_error[valid]
            displayed_errors = None
            if self.show_uncertainty and np.any(np.isfinite(errors) & (errors >= 0)):
                displayed_errors = np.where(
                    np.isfinite(errors) & (errors >= 0), errors, np.nan
                )
            measured = self.draw_measurement(
                self.data.energies[valid],
                values[valid],
                displayed_errors,
                label=measured_label,
                axis=axis,
            )
            if self.data.theory_computed:
                theory = self.data.theory_weisskopf_estimate
                valid_theory = np.isfinite(theory)
                if axis is self.ax:
                    valid_theory &= theory > 0
                self.draw_curve(
                    self.data.theory_energies,
                    np.where(valid_theory, theory, np.nan),
                    color=self.line_color,
                    alpha=self.line_alpha,
                    width=self.line_width,
                    zorder=self.line_zorder,
                    label=theory_label,
                    axis=axis,
                )
            if axis is self.linear_ax:
                self.legend.handles = (
                    (measured, axis.lines[-1])
                    if self.data.theory_computed
                    else (measured,)
                )

        lower, upper = self.linear_ax.get_ylim()
        nonnegative = self._nonnegative_ordinate
        self.linear_ax.set_ylim(
            0.0 if nonnegative else lower, upper + 0.35 * (upper - lower)
        )
        _set_tick_aligned_ylim(self.linear_ax, nonnegative=nonnegative)
        self._linear_axes.configure(cast(ConfigurableAxes, cast(object, self.linear_ax)))
        self.legend.configure(self.linear_ax)
        self._rendered_legend = dataclasses.replace(self.legend, handles=())
        self.finish_plot(path=path)
