import dataclasses
from pathlib import Path
from typing import override

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...density_plotting import configure_density_range, polynomial_weight_label
from ...histograms import CoefficientsHistogram, finalized_coefficient_means
from ...plot_axes import EnergyHistogramAxes, PlotAxes
from ...plot_legend import PlotLegend
from .spectral_histogram_data import SpectralHistogram


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class SpectralHistogramAxes(EnergyHistogramAxes):
    pass


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class SpectralHistogramPlot(Plot[SpectralHistogram]):
    coefficient_histograms: tuple[CoefficientsHistogram, ...] = ()
    _energies: np.ndarray[tuple[int], np.dtype[np.floating]] | None = dataclasses.field(
        default=None, init=False, repr=False
    )
    _spectral_pdf: np.ndarray[tuple[int], np.dtype[np.floating]] | None = (
        dataclasses.field(default=None, init=False, repr=False)
    )
    axes: PlotAxes = dataclasses.field(default_factory=SpectralHistogramAxes)

    xlim: tuple[float, float] = (-1.2, 1.2)
    ylim: tuple[float, float] = (0.0, 3.25)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "RoyalBlue"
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

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.99, 0.95),
        )

        self.axes.title = self.simulation_title("Spectral PDF")
        self.scale_limits_and_ticks(
            x=lambda value: (
                value * self.ensemble.spectral_radius
                + sum(self.ensemble.spectral_support) / 2
            ),
            x_label_scale=self.ensemble.spectral_radius,
        )

        spectral_density = self.ensemble.spectral_density
        self._energies = np.linspace(*self.xlim, self.num_points)
        energies = self._energies

        if self.ensemble.max_spectral_polynomial_degree == 0:
            self._spectral_pdf = spectral_density.weight_pdf(energies)
            self.legend.labels = (
                self.legend.labels[0],
                polynomial_weight_label(self.ensemble),
            )
        else:
            coefficients = finalized_coefficient_means(
                self.coefficient_histograms,
                max_degree=self.ensemble.max_spectral_polynomial_degree,
            )
            if coefficients is None:
                self.legend.handles = self.legend.handles[:1]
                self.legend.labels = self.legend.labels[:1]
                self._spectral_pdf = None
            else:
                self._spectral_pdf = spectral_density.variate_pdf(
                    energies, coeffs=coefficients
                )
                self.legend.labels = (self.legend.labels[0], r"$\overline{\rho(E)}$")

        if self._spectral_pdf is not None and not np.all(np.isfinite(self._spectral_pdf)):
            raise ValueError("Spectral PDF values must be finite.")

        density_peak = max(
            float(np.max(self.data.histogram, initial=0.0)),
            float(np.max(self._spectral_pdf, initial=0.0))
            if self._spectral_pdf is not None
            else 0.0,
        )
        configure_density_range(self, density_peak=density_peak)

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

        if self._energies is not None and self._spectral_pdf is not None:
            self.draw_curve(
                self._energies,
                self._spectral_pdf,
                color=self.pdf_color,
                alpha=self.pdf_alpha,
                width=self.pdf_width,
                zorder=self.pdf_zorder,
                label=self.legend.labels[1],
            )

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpectralHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-0.5, 0.0, 0.5)
    xticks_minor: tuple[float, ...] = (-0.25, 0.25)
    xlabel: str = r"$\xi_\mu / D$"
    xtick_labels: tuple[str, ...] = ("$-0.5$", "$0.0$", "$+0.5$")

    yticks: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
    yticks_minor: tuple[float, ...] = (0.25, 0.75, 1.25)
    ylabel: str = r"$D \widehat{f}_\Xi$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$0.5$", "$1.0$", "$1.5$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpectralHistogramPlot(Plot[SpectralHistogram]):
    axes: PlotAxes = dataclasses.field(
        default_factory=UnfoldedSpectralHistogramAxes,
    )
    num_points: int = 1000

    xlim: tuple[float, float] = (-0.6, 0.6)
    ylim: tuple[float, float] = (0.0, 1.5)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "RoyalBlue"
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

        dimension = self.ensemble.dimension

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )
        title = self.unfolding_label

        self.axes.title = self.simulation_title(f"{title} Spectral PDF")

        self.scale_limits_and_ticks(
            x=lambda value: value * dimension,
            y=lambda value: value / dimension,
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

        energies = np.linspace(self.xlim[0], self.xlim[1], self.num_points)
        dimension = self.ensemble.dimension
        unfolded_spectral_pdf = np.zeros(self.num_points)
        unfolded_spectral_pdf[np.abs(energies) < dimension / 2] = 1 / dimension

        self.draw_curve(
            energies,
            unfolded_spectral_pdf,
            color=self.pdf_color,
            alpha=self.pdf_alpha,
            width=self.pdf_width,
            zorder=self.pdf_zorder,
            label=self.legend.labels[1],
        )

        self.finish_plot(path=path)
