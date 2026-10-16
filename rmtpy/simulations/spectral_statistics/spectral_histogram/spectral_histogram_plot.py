import dataclasses
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ....ensembles import PoissonEnsemble, SachdevYeKitaevEnsemble
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...histograms import CoefficientsHistogram, finalized_coefficient_means
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from .spectral_histogram_data import SpectralHistogram

_POLYNOMIAL_WEIGHT_LEGEND: str = "polynomial weight"


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class SpectralHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-0.5, 0.5)
    xlabel: str = "$E / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    yticks: tuple[float, ...] = (0.0, 1.0, 2.0)
    yticks_minor: tuple[float, ...] = (0.0, 1.0, 2.0)
    ylabel: str = r"$\pi E_0 \ensavg{\rho(E)}$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$")

    pois_yticks: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
    pois_yticks_minor: tuple[float, ...] = (0.5, 1.5, 2.5)
    pois_ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$", "$3.0$")

    syk2_yticks: tuple[float, ...] = tuple(range(6))
    syk2_yticks_minor: tuple[float, ...] = tuple(x + 0.5 for x in range(6))
    syk2_ytick_labels: tuple[str, ...] = (
        "$0.0$",
        "$1.0$",
        "$2.0$",
        "$3.0$",
        "$4.0$",
        "$5.0$",
    )

    syk4_yticks: tuple[float, ...] = tuple(range(3))
    syk4_yticks_minor: tuple[float, ...] = tuple(x + 0.5 for x in range(3))
    syk4_ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$")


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
    ylim: tuple[float, float] = (0.0, 2.6)
    pois_ylim: tuple[float, float] = (0.0, 1.25)
    syk2_ylim: tuple[float, float] = (0.0, 4.0)
    syk4_ylim: tuple[float, float] = (0.0, 2.5)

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
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend, self.pdf_legend)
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

        self.axes.title = "Spectral PDF: " + self.ensemble.to_latex
        axes = cast(SpectralHistogramAxes, self.axes)

        if isinstance(self.ensemble, PoissonEnsemble):
            self.ylim = self.pois_ylim
            axes.ytick_labels = axes.pois_ytick_labels
            axes.yticks = axes.pois_yticks
            axes.yticks_minor = axes.pois_yticks_minor
        elif isinstance(self.ensemble, SachdevYeKitaevEnsemble):
            if self.ensemble.q == 2:
                self.ylim = self.syk2_ylim
                axes.ytick_labels = axes.syk2_ytick_labels
                axes.yticks = axes.syk2_yticks
                axes.yticks_minor = axes.syk2_yticks_minor
            elif self.ensemble.q == 4:
                self.ylim = self.syk4_ylim
                axes.ytick_labels = axes.syk4_ytick_labels
                axes.yticks = axes.syk4_yticks
                axes.yticks_minor = axes.syk4_yticks_minor

        self.scale_limits_and_ticks(
            x=lambda value: (
                value * self.ensemble.spectral_radius
                + sum(self.ensemble.spectral_support) / 2
            ),
            y=lambda value: value / np.pi / self.ensemble.spectral_radius,
            x_label_scale=self.ensemble.spectral_radius,
        )

        spectral_density = self.ensemble.spectral_density
        self._energies = np.linspace(*self.xlim, self.num_points)
        energies = self._energies

        if self.ensemble.max_spectral_polynomial_degree == 0:
            self._spectral_pdf = spectral_density.weight_pdf(energies)
            self.legend.labels = (self.legend.labels[0], _POLYNOMIAL_WEIGHT_LEGEND)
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
                self.legend.labels = (self.legend.labels[0], r"$\ensavg{\rho(E)}$")

        if self._spectral_pdf is not None and not np.all(np.isfinite(self._spectral_pdf)):
            raise ValueError("Spectral PDF values must be finite.")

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
                label=self.pdf_legend,
            )

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpectralHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-0.5, 0.0, 0.5)
    xticks_minor: tuple[float, ...] = (-0.25, 0.25)
    xlabel: str = r"$\xi / D$"
    xtick_labels: tuple[str, ...] = ("$-0.5$", "$0.0$", "$+0.5$")

    yticks: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
    yticks_minor: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75)
    ylabel: str = r"$D \ensavg{\rho(\xi)}$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$0.5$", "$1.0$", "$1.5$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpectralHistogramPlot(Plot[SpectralHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedSpectralHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (-0.6, 0.6)
    ylim: tuple[float, float] = (0.0, 1.625)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "RoyalBlue"
    histogram_legend: str = "simulation"

    pdf_zorder: int = 2
    pdf_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    pdf_alpha: float = 1.0
    pdf_color: str = "Black"
    pdf_legend: str = "theory"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend, self.pdf_legend)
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

        self.axes.title = f"{title} Spectral PDF: {self.ensemble.to_latex}"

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
            label=self.pdf_legend,
        )

        self.finish_plot(path=path)
