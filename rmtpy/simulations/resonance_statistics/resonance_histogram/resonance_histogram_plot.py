import dataclasses
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ....ensembles import PoissonEnsemble, SachdevYeKitaevEnsemble
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot, format_coupling_label
from ...histograms import CoefficientsHistogram, finalized_coefficient_means
from ...plot_axes import PlotAxes, latex_tick_labels, minor_ticks, nice_major_ticks
from ...plot_legend import PlotLegend
from .resonance_histogram_data import ResonanceHistogram

_Y_AXIS_PADDING: float = 0.05
_NUM_Y_MAJOR_INTERVALS: int = 5
_POLYNOMIAL_WEIGHT_LEGEND: str = "polynomial weight"


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class ResonanceHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-0.5, 0.5)
    xlabel: str = r"$\mathcal{E} / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    yticks: tuple[float, ...] = (0.0, 1.0, 2.0)
    yticks_minor: tuple[float, ...] = (0.0, 1.0, 2.0)
    ylabel: str = r"$\pi E_0 \ensavg{\rho(\mathcal{E})}$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$")

    pois_yticks: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
    pois_yticks_minor: tuple[float, ...] = (0.5, 1.5, 2.5)
    pois_ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$", "$3.0$")

    syk2_yticks: tuple[float, ...] = tuple(range(6))
    syk2_yticks_minor: tuple[float, ...] = tuple(value + 0.5 for value in range(6))
    syk2_ytick_labels: tuple[str, ...] = (
        "$0.0$",
        "$1.0$",
        "$2.0$",
        "$3.0$",
        "$4.0$",
        "$5.0$",
    )

    syk4_yticks: tuple[float, ...] = tuple(range(3))
    syk4_yticks_minor: tuple[float, ...] = tuple(value + 0.5 for value in range(3))
    syk4_ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$")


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
    ylim: tuple[float, float] = (0.0, 2.6)
    pois_ylim: tuple[float, float] = (0.0, 1.25)
    syk2_ylim: tuple[float, float] = (0.0, 4.0)
    syk4_ylim: tuple[float, float] = (0.0, 2.5)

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
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.histogram_legend, self.pdf_legend)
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
        coupling_label = format_coupling_label(self.compound)

        self.axes.title = (
            "Resonance PDF: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{coupling_label}}}"
        )
        axes = cast(ResonanceHistogramAxes, self.axes)

        if isinstance(ensemble, PoissonEnsemble):
            self.ylim = self.pois_ylim
            axes.ytick_labels = axes.pois_ytick_labels
            axes.yticks = axes.pois_yticks
            axes.yticks_minor = axes.pois_yticks_minor
        elif isinstance(ensemble, SachdevYeKitaevEnsemble):
            if ensemble.q == 2:
                self.ylim = self.syk2_ylim
                axes.ytick_labels = axes.syk2_ytick_labels
                axes.yticks = axes.syk2_yticks
                axes.yticks_minor = axes.syk2_yticks_minor
            elif ensemble.q == 4:
                self.ylim = self.syk4_ylim
                axes.ytick_labels = axes.syk4_ytick_labels
                axes.yticks = axes.syk4_yticks
                axes.yticks_minor = axes.syk4_yticks_minor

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
            self.legend.labels = (self.legend.labels[0], _POLYNOMIAL_WEIGHT_LEGEND)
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
                self.legend.labels = (self.legend.labels[0], r"$\ensavg{\rho(E)}$")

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

        if density_peak > 0.0:
            dimensionless_peak = np.pi * ensemble.spectral_radius * density_peak
            axes.yticks = nice_major_ticks(
                0.0,
                dimensionless_peak * (1.0 + _Y_AXIS_PADDING),
                num_intervals=_NUM_Y_MAJOR_INTERVALS,
            )
            self.ylim = (0.0, axes.yticks[-1])
            axes.yticks_minor = minor_ticks(axes.yticks)
            axes.ytick_labels = latex_tick_labels(axes.yticks, show_positive_sign=False)

        self.scale_limits_and_ticks(
            y=lambda value: value / np.pi / ensemble.spectral_radius,
        )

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

        if self._resonance_centers is not None and self._resonance_pdf is not None:
            self.draw_curve(
                self._resonance_centers,
                self._resonance_pdf,
                color=self.pdf_color,
                alpha=self.pdf_alpha,
                width=self.pdf_width,
                zorder=self.pdf_zorder,
                label=self.pdf_legend,
            )

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-0.5, 0.0, 0.5)
    xticks_minor: tuple[float, ...] = (-0.25, 0.25)
    xlabel: str = r"$\xi / D$"
    xtick_labels: tuple[str, ...] = ("$-0.5$", "$0.0$", "$+0.5$")

    yticks: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
    yticks_minor: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75)
    ylabel: str = r"$D \ensavg{\rho(\xi)}$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$0.5$", "$1.0$", "$1.5$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceHistogramPlot(Plot[ResonanceHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedResonanceHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (-0.6, 0.6)
    ylim: tuple[float, float] = (0.0, 1.625)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "OrangeRed"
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

        ensemble = self.compound.ensemble

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )
        coupling_label = format_coupling_label(self.compound)
        title = self.unfolding_label

        self.axes.title = (
            f"{title} Resonance PDF: {ensemble.to_latex}"
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{coupling_label}}}"
        )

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
            label=self.pdf_legend,
        )

        self.finish_plot(path=path)
