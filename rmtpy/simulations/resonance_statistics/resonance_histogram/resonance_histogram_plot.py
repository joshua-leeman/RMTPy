import dataclasses
from pathlib import Path
from typing import override

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...density_plotting import configure_density_range, polynomial_weight_label
from ...histograms import CoefficientsHistogram, finalized_coefficient_means
from ...plot_axes import (
    EnergyHistogramAxes,
    PlotAxes,
    latex_tick_labels,
    minor_ticks,
    nice_major_ticks,
)
from ...plot_legend import PlotLegend
from .resonance_histogram_data import ResonanceHistogram

_NUM_Y_MAJOR_INTERVALS: int = 5


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class ResonanceHistogramAxes(EnergyHistogramAxes):
    pass


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceHistogramPlot(Plot[ResonanceHistogram]):
    coefficient_histograms: tuple[CoefficientsHistogram, ...] = ()
    axes: PlotAxes = dataclasses.field(default_factory=ResonanceHistogramAxes)
    _resonance_centers: np.ndarray[tuple[int], np.dtype[np.floating]] | None = (
        dataclasses.field(default=None, init=False, repr=False)
    )
    _resonance_pdf: np.ndarray[tuple[int], np.dtype[np.floating]] | None = (
        dataclasses.field(default=None, init=False, repr=False)
    )
    xlim: tuple[float, float] = (-1.2, 1.2)
    ylim: tuple[float, float] = (0.0, 3.25)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "OrangeRed"
    histogram_legend: str = "simulation"

    pdf_zorder: int = 2
    pdf_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    pdf_alpha: float = 1.0
    pdf_color: str = "Black"
    pdf_legend: str = "theory"

    num_points: int = 1000

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.monte_carlo_label(self.histogram_legend), self.pdf_legend)
        legend_handles = (
            Patch(color=self.histogram_color, alpha=self.histogram_alpha),
            Line2D([0], [0], color=self.pdf_color, linewidth=self.pdf_width),
        )

        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.99, 0.95),
        )

        self.axes.title = self.simulation_title("Resonance PDF")
        self.scale_limits_and_ticks(
            x=lambda value: (
                value * ensemble.spectral_radius + sum(ensemble.spectral_support) / 2
            ),
            x_label_scale=ensemble.spectral_radius,
        )
        resonance_density = self.compound.resonance_density
        self._resonance_centers = np.linspace(*self.xlim, self.num_points)

        if ensemble.max_spectral_polynomial_degree == 0:
            self._resonance_pdf = resonance_density.weight_pdf(self._resonance_centers)
            self.legend.labels = (
                self.legend.labels[0],
                polynomial_weight_label(self.ensemble),
            )
        else:
            coefficients = finalized_coefficient_means(
                self.coefficient_histograms,
                max_degree=ensemble.max_spectral_polynomial_degree,
            )
            if coefficients is None:
                self.legend.handles = self.legend.handles[:1]
                self.legend.labels = self.legend.labels[:1]
            else:
                self._resonance_pdf = resonance_density.variate_pdf(
                    self._resonance_centers,
                    coeffs=coefficients,
                )
                self.legend.labels = (self.legend.labels[0], r"$\overline{\rho(E)}$")

        if self._resonance_pdf is not None and (
            not np.all(np.isfinite(self._resonance_pdf))
        ):
            raise ValueError("Resonance PDF values must be finite.")

        histogram_peak = float(np.max(self.data.histogram, initial=0.0))
        pdf_peak = (
            float(np.max(self._resonance_pdf, initial=0.0))
            if self._resonance_pdf is not None
            else 0.0
        )
        density_peak = max(histogram_peak, pdf_peak)

        configure_density_range(self, density_peak=density_peak)

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        if not self._derived_attributes_are_set:
            self.set_derived_attributes()

        self.build_figure()

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        if self._resonance_centers is not None and self._resonance_pdf is not None:
            self.draw_curve(
                self._resonance_centers,
                self._resonance_pdf,
                color=self.pdf_color,
                alpha=self.pdf_alpha,
                width=self.pdf_width,
                zorder=self.pdf_zorder,
                label=self.legend.labels[1],
            )

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-0.5, 0.0, 0.5)
    xticks_minor: tuple[float, ...] = (-0.25, 0.25)
    xlabel: str = r"$\xi_\mu / D$"
    xtick_labels: tuple[str, ...] = ("$-0.5$", "$0.0$", "$+0.5$")

    yticks: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
    yticks_minor: tuple[float, ...] = (0.25, 0.75, 1.25)
    ylabel: str = r"$D \widehat{f}_\Xi$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$0.5$", "$1.0$", "$1.5$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceHistogramPlot(Plot[ResonanceHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedResonanceHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (-0.6, 0.6)
    ylim: tuple[float, float] = (0.0, 1.5)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "OrangeRed"
    histogram_legend: str = "simulation"

    pdf_zorder: int = 2
    pdf_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    pdf_alpha: float = 1.0
    pdf_color: str = "Black"
    pdf_legend: str = "uniform"

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.monte_carlo_label(self.histogram_legend), self.pdf_legend)
        legend_handles = (
            Patch(color=self.histogram_color, alpha=self.histogram_alpha),
            Line2D([0], [0], color=self.pdf_color, linewidth=self.pdf_width),
        )

        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )
        title = self.unfolding_label

        self.axes.title = self.simulation_title(f"{title} Resonance PDF")

        peak = float(np.max(self.data.histogram, initial=0)) * ensemble.dimension
        if not self._custom_ylim and peak > self.ylim[1]:
            self.axes.yticks = nice_major_ticks(
                0, peak, num_intervals=_NUM_Y_MAJOR_INTERVALS
            )
            self.axes.yticks_minor = minor_ticks(self.axes.yticks)
            self.axes.ytick_labels = latex_tick_labels(
                self.axes.yticks, show_positive_sign=False
            )
            self.ylim = (0, self.axes.yticks[-1])

        self.scale_limits_and_ticks(
            x=lambda value: value * ensemble.dimension,
            y=lambda value: value / ensemble.dimension,
        )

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

        resonance_centers = np.linspace(*self.xlim, self.num_points)
        dimension = self.compound.ensemble.dimension
        unfolded_resonance_pdf = np.zeros(self.num_points)
        unfolded_resonance_pdf[np.abs(resonance_centers) < dimension / 2] = 1 / dimension

        self.draw_curve(
            resonance_centers,
            unfolded_resonance_pdf,
            color=self.pdf_color,
            alpha=self.pdf_alpha,
            width=self.pdf_width,
            zorder=self.pdf_zorder,
            label=self.legend.labels[1],
        )

        self.finish_plot(path=path)
