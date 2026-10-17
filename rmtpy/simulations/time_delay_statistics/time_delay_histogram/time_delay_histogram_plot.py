import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullLocator

from rmtpy import universal

from ...base_data import Data
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...form_factors import FormFactorsPlot
from ...plot_axes import (
    ConfigurableAxes,
    LogDimensionTimeAxes,
    LogDimensionUnfoldedTimeAxes,
    PlotAxes,
)
from ...plot_legend import PlotLegend
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from ..spectral_form_factors_overlay import SpectralFormFactorsOverlay
from .time_delay_histogram_data import TimeDelayHistogram

TIME_DELAY_HISTOGRAM_COLOR: str = "#E8B03F"


def format_energy_label(energy: float, energy_scale: float) -> str:
    scaled_energy = energy / energy_scale
    if np.isclose(scaled_energy, 0.0):
        return "$E = 0$"

    return f"$E = {scaled_energy:.2f}E_0$"


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class TimeDelayHistogramAxes(LogDimensionTimeAxes):
    ylabel: str = "$P(u)$"
    right_ticks: bool = True

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        if not self.right_ticks:
            _ = axes.tick_params(axis="y", right=False, labelright=False)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayHistogramPlot(Plot[TimeDelayHistogram]):
    spectral_form_factors: SpectralFormFactorsOverlay | None = dataclasses.field(
        default=None,
        repr=False,
    )
    form_factors_plot: FormFactorsPlot = dataclasses.field(init=False, repr=False)
    form_factors_ax: Axes = dataclasses.field(init=False, repr=False)
    _form_factors_legend_offset: int = dataclasses.field(
        default=0,
        init=False,
        repr=False,
    )

    axes: PlotAxes = dataclasses.field(default_factory=TimeDelayHistogramAxes)
    num_points: int = 1000
    xlim: tuple[float, float] = LOG_D_TIME_SUPPORT
    histogram_zorder: int = 1
    histogram_alpha: float = 0.42
    histogram_color: str = TIME_DELAY_HISTOGRAM_COLOR
    pdf_zorder: int = 2
    pdf_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    pdf_alpha: float = 1.0
    pdf_color: str = "Black"
    pdf_legend: str = "BFB"

    def set_form_factors_derived_attributes(self) -> None:
        if hasattr(self, "form_factors_plot"):
            self.legend.handles = self.legend.handles[: self._form_factors_legend_offset]
            self.legend.labels = self.legend.labels[: self._form_factors_legend_offset]
        if self.spectral_form_factors is None:
            return

        form_factors_plot = self.spectral_form_factors.plot_for(self.data)
        form_factors_plot.set_derived_attributes()
        if not np.allclose(self.xlim, form_factors_plot.xlim, rtol=1e-12, atol=0.0):
            raise ValueError(
                "Spectral form-factor and time-delay plot ranges do not match.",
            )

        self.form_factors_plot = form_factors_plot
        self._form_factors_legend_offset = len(self.legend.handles)
        self.legend.handles += form_factors_plot.legend.handles[:-1]
        self.legend.labels += form_factors_plot.legend.labels[:-1]
        axes = cast(TimeDelayHistogramAxes | UnfoldedTimeDelayHistogramAxes, self.axes)
        axes.right_ticks = False

    def draw_form_factors(self) -> None:
        if self.spectral_form_factors is None or not hasattr(self, "form_factors_plot"):
            return

        form_factors_plot = self.form_factors_plot
        dimension = form_factors_plot.ensemble.dimension
        self.form_factors_ax = cast(Callable[[], Axes], self.ax.twinx)()
        set_yscale = cast(Callable[..., object], self.form_factors_ax.set_yscale)
        _ = set_yscale("log", base=dimension)
        set_y_major_locator = cast(
            Callable[..., object],
            self.form_factors_ax.yaxis.set_major_locator,
        )
        _ = set_y_major_locator(
            LogLocator(base=dimension, numticks=len(form_factors_plot.axes.yticks)),
        )
        form_factors_plot.draw_curves(
            cast(Plot[Data], self),
            axis=self.form_factors_ax,
            legend_offset=self._form_factors_legend_offset,
            include_single=False,
        )
        if form_factors_plot.ylim:
            _ = self.form_factors_ax.set_ylim(form_factors_plot.ylim)
        self.configure_form_factors_axes()

    def configure_form_factors_axes(self) -> None:
        axes = self.form_factors_plot.axes
        form_factors_axes = cast(ConfigurableAxes, cast(object, self.form_factors_ax))
        for spine in form_factors_axes.spines.values():
            _ = spine.set_linewidth(axes.axes_width)

        _ = form_factors_axes.set_ylabel(
            "SFFs",
            fontsize=axes.ylabel_fontsize,
            rotation=270,
            labelpad=15,
        )
        if axes.yticks:
            _ = form_factors_axes.set_yticks(axes.yticks)
        _ = form_factors_axes.tick_params(
            axis="y",
            direction="in",
            left=False,
            right=True,
            which="major",
            length=axes.tick_length,
            labelleft=False,
            labelright=True,
        )
        _ = form_factors_axes.tick_params(
            axis="y",
            which="minor",
            left=False,
            right=False,
            labelleft=False,
            labelright=False,
        )
        if axes.ytick_labels:
            _ = form_factors_axes.set_yticklabels(
                axes.ytick_labels,
                fontsize=axes.tick_fontsize,
            )
        else:
            _ = form_factors_axes.tick_params(axis="y", labelsize=axes.tick_fontsize)

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        ensemble = self.compound.ensemble
        energy = self.data.energy
        energy_label = format_energy_label(energy, ensemble.spectral_radius)
        legend_labels = (energy_label, self.pdf_legend)
        legend_handles = (
            Patch(color=self.histogram_color, alpha=self.histogram_alpha),
            Line2D(
                [0],
                [0],
                color=self.pdf_color,
                alpha=self.pdf_alpha,
                linewidth=self.pdf_width,
            ),
        )

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )

        if self.spectral_form_factors is None:
            descriptive_title = "Time-delay PDF"
        else:
            descriptive_title = "Time-delay PDF vs SFFs"

        self.axes.title = (
            f"{descriptive_title}: "
            + ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
        )
        scale = self.data.scale

        self.scale_limits_and_ticks(
            x=lambda value: cast(float, scale * ensemble.dimension**value),
        )

        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.set_form_factors_derived_attributes()

        self.build_figure()

        set_xscale = cast(Callable[..., object], self.ax.set_xscale)
        _ = set_xscale("log", base=self.compound.ensemble.dimension)
        set_major_locator = cast(Callable[..., object], self.ax.xaxis.set_major_locator)
        _ = set_major_locator(
            LogLocator(
                base=self.compound.ensemble.dimension,
                numticks=len(self.axes.xticks),
            ),
        )
        set_minor_locator = cast(Callable[..., object], self.ax.xaxis.set_minor_locator)
        _ = set_minor_locator(NullLocator())

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        times = np.geomspace(*self.xlim, self.num_points)
        if self.data.unfolding == "raw":
            time_delay_pdf = self.compound.time_delay_pdf(times)
        else:
            time_delay_pdf = universal.time_delay_pdf(
                times,
                num_open_channels=self.compound.num_open_channels,
                heisenberg_time=2 * np.pi,
            )

        self.draw_curve(
            times,
            time_delay_pdf,
            color=self.pdf_color,
            alpha=self.pdf_alpha,
            width=self.pdf_width,
            zorder=self.pdf_zorder,
            label=self.pdf_legend,
        )

        self.draw_form_factors()

        self.finish_plot(path=path)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedTimeDelayHistogramAxes(LogDimensionUnfoldedTimeAxes):
    ylabel: str = r"$P(\upsilon)$"
    right_ticks: bool = True

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        if not self.right_ticks:
            _ = axes.tick_params(axis="y", right=False, labelright=False)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedTimeDelayHistogramPlot(TimeDelayHistogramPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedTimeDelayHistogramAxes)
    xlim: tuple[float, float] = LOG_D_UNFOLDED_TIME_SUPPORT
