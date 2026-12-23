import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ....grids import compute_bin_centers
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import ConfigurableAxes, PlotAxes
from ...plot_legend import PlotLegend
from ...raw_transmission_theory import RawTransmissionTheory
from .complex_energy_histogram_data import ComplexEnergyHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class ComplexEnergyHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = ()
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    yticks: tuple[float, ...] = (-2.0, 0.0, 2.0, 4.0)
    yticks_minor: tuple[float, ...] = tuple()
    ylabel: str = r"$\Gamma / \overline{s}$"
    ytick_labels: tuple[str, ...] = tuple(
        rf"$10^{{{int(n):+d}}}$" if n else "$10^{0}$" for n in yticks
    )

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)

        cast(Axes, cast(object, axes)).minorticks_off()


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ComplexEnergyHistogramPlot(Plot[ComplexEnergyHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=ComplexEnergyHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (-1.2, 1.2)
    ylim: tuple[float, float] = (-2.5, 4.5)

    histogram_zorder: int = 1
    histogram_alpha: float = 1.0
    histogram_color: str = "OrangeRed"
    histogram_legend: str = "simulation"

    width_curve_zorder: int = 2
    width_curve_alpha: float = 1.0
    width_curve_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    width_curve_color: str = "Cyan"
    width_curve_legend: str = r"$\overline{\Gamma_\mu}(E)$"
    raw_theory: RawTransmissionTheory | None = dataclasses.field(default=None, repr=False)
    theory_color: str = "Lime"
    theory_legend: str = "Weisskopf"
    moldauer_simonius_color: str = "#FFFFFF"
    moldauer_simonius_legend: str = "Moldauer–Simonius"

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return
        if (
            self.raw_theory is not None
            and self.raw_theory.theory_backend == "semicircle-optical"
        ):
            self.theory_legend = "Weisskopf theory (semicircle optical)"
            self.moldauer_simonius_legend = (
                "Moldauer–Simonius theory (semicircle optical)"
            )
        elif (
            self.raw_theory is not None
            and self.raw_theory.theory_backend == "gaussian-finite-opening"
        ):
            self.theory_legend = "Weisskopf theory (finite-opening Gaussian)"
            self.moldauer_simonius_legend = (
                "Moldauer–Simonius theory (finite-opening Gaussian)"
            )

        legend_labels = (
            self.monte_carlo_label(self.histogram_legend),
            self.width_curve_legend,
        )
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
        self.axes.title = self.simulation_title(r"$S$-matrix Poles")

        self.scale_limits_and_ticks(
            x=lambda value: (
                value + sum(ensemble.spectral_support) / 2 / ensemble.spectral_radius
            ),
            y=lambda value: 10**value,
            x_label_scale=1.0,
        )
        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        set_xscale = cast(Callable[..., object], self.ax.set_xscale)
        _ = set_xscale("linear")
        _ = self.ax.set_yscale("log", base=10)
        _ = self.ax.set_facecolor("Black")
        tick_params = cast(Callable[..., object], self.ax.tick_params)
        _ = tick_params(axis="both", which="both", color="White")
        histogram = self.data.histogram.copy()
        positive_values = histogram[histogram > 0.0]
        resonance_centers = compute_bin_centers(self.data.x_bins)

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
            norm = LogNorm(vmin=color_min, vmax=color_max)
            _ = self.ax.pcolormesh(
                x_mesh,
                y_mesh,
                histogram,
                shading="flat",
                cmap="magma",
                norm=norm,
                alpha=self.histogram_alpha,
                zorder=self.histogram_zorder,
            )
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
                legend_label=self.legend.labels[1],
            )

        self.draw_overlays()
        self.finish_plot(path=path)

    def draw_overlays(self) -> None:
        if (
            self.data.unfolding != "raw"
            or self.raw_theory is None
            or not self.raw_theory.theory_computed
        ):
            return
        theory = self.raw_theory
        transmissions = theory.theory_transmission_coefficients

        transmissions = np.where(
            np.isfinite(transmissions) & (transmissions >= 0) & (transmissions < 1),
            transmissions,
            np.nan,
        )
        moldauer_simonius = -np.sum(np.log1p(-transmissions), axis=0) / (2 * np.pi)
        energies = theory.theory_energies / self.compound.ensemble.spectral_radius
        references = (
            (
                theory.theory_weisskopf_estimate,
                self.theory_color,
                self.theory_legend,
                "solid",
            ),
            (
                moldauer_simonius,
                self.moldauer_simonius_color,
                self.moldauer_simonius_legend,
                "dashed",
            ),
        )
        for values, color, label, style in references:
            self.draw_curve(
                energies,
                np.where(np.isfinite(values) & (values > 0), values, np.nan),
                color=color,
                alpha=1.0,
                width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
                zorder=3,
                label=label,
                style=style,
            )
            self._rendered_legend.handles = (
                *self._rendered_legend.handles,
                self.ax.lines[-1],
            )
            self._rendered_legend.labels = (*self._rendered_legend.labels, label)
