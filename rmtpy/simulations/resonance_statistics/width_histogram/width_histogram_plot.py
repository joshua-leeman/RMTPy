import dataclasses
from pathlib import Path
from typing import Literal, override

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ....grids import compute_bin_centers
from ....scattering import RealSeries
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import PlotAxes, latex_tick_labels, minor_ticks, nice_major_ticks
from ...plot_legend import PlotLegend
from ..width_references import (
    perfect_coupling_width_pdf,
    porter_thomas_width_pdf,
    width_reference_parameters,
)
from .width_histogram_data import WidthHistogram

type WidthReference = tuple[RealSeries, RealSeries, str, str, Literal["solid", "dashed"]]


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class WidthHistogramAxes(PlotAxes):
    xlabel: str = r"$\gamma_\mu=\Gamma_\mu(E_\mu)/\Gamma_{\mathrm{W}}(E_\mu)$"
    ylabel: str = r"$p(\gamma_\mu)$"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class WidthHistogramPlot(Plot[WidthHistogram]):
    axes: PlotAxes = dataclasses.field(default_factory=WidthHistogramAxes)
    xlim: tuple[float, float] = (0.0, 5.0)
    ylim: tuple[float, float] = (0.0, 1.0)
    histogram_color: str = "SeaGreen"
    histogram_alpha: float = 0.5
    histogram_zorder: int = 1
    histogram_legend: str = "simulation"
    reference_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    _references: tuple[WidthReference, ...] = dataclasses.field(
        default=(), init=False, repr=False
    )
    _unavailable: str | None = dataclasses.field(default=None, init=False, repr=False)

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return
        self.axes.title = self.simulation_title(r"$S$-matrix Pole Width PDF")
        beta, channels, self._unavailable = width_reference_parameters(self.compound)

        lower = max(self.xlim[0], min(np.diff(self.data.bins)[0] / 2, sum(self.xlim) / 2))
        x = np.linspace(lower, self.xlim[1], 1000)
        if self._unavailable is None:
            self._references = (
                (
                    x,
                    porter_thomas_width_pdf(x, beta=beta, channels=channels),
                    "Porter–Thomas",
                    "Black",
                    "solid",
                ),
                (
                    x,
                    perfect_coupling_width_pdf(x, beta=beta, channels=channels),
                    "perfect coupling",
                    "#0072B2",
                    "dashed",
                ),
            )
        handles: list[Patch | Line2D] = [
            Patch(color=self.histogram_color, alpha=self.histogram_alpha)
        ]
        labels = [self.monte_carlo_label(self.histogram_legend)]
        for _, _, label, color, style in self._references:
            handles.append(
                Line2D(
                    [0], [0], color=color, linestyle=style, linewidth=self.reference_width
                )
            )
            labels.append(label)
        self.legend = PlotLegend(
            handles=tuple(handles),
            labels=tuple(labels),
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        visible = (self.data.bins[:-1] < self.xlim[1]) & (
            self.data.bins[1:] > self.xlim[0]
        )
        peak = float(
            np.max(
                (self.data.histogram + np.nan_to_num(self.data.histogram_standard_error))[
                    visible
                ],
                initial=0,
            )
        )
        for _, values, *_ in self._references:
            peak = max(peak, float(np.max(values, initial=0)))
        if not self._custom_ylim:
            ticks = nice_major_ticks(0, max(peak, 0.1), num_intervals=5)
            self.ylim = (0, ticks[-1])
            self.axes.yticks = ticks
            self.axes.yticks_minor = minor_ticks(ticks)
        elif not self.axes.yticks:
            self.axes.yticks = nice_major_ticks(*self.ylim, num_intervals=5)
            self.axes.yticks_minor = minor_ticks(self.axes.yticks)
        labels = latex_tick_labels(
            self.axes.yticks, show_positive_sign=False, min_decimal_places=1
        )
        self.axes.ytick_labels = tuple(
            "" if value == 0 else label
            for value, label in zip(self.axes.yticks, labels, strict=True)
        )
        ticks = tuple(
            value
            for value in nice_major_ticks(*self.xlim, num_intervals=5)
            if self.xlim[0] <= value <= self.xlim[1]
        )
        self.axes.xticks = ticks
        self.axes.xticks_minor = minor_ticks(ticks)
        self.axes.xtick_labels = latex_tick_labels(
            ticks, show_positive_sign=False, min_decimal_places=1
        )
        self._derived_attributes_are_set = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.build_figure()
        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )
        self.draw_uncertainty_band(
            compute_bin_centers(self.data.bins),
            self.data.histogram,
            self.data.histogram_standard_error,
            color=self.histogram_color,
            zorder=2,
        )
        for x, values, label, color, style in self._references:
            self.draw_curve(
                x,
                values,
                label=label,
                color=color,
                style=style,
                alpha=1,
                width=self.reference_width,
                zorder=3,
            )
        if self._unavailable:
            self.ax.text(
                0.98,
                0.7,
                self._unavailable,
                transform=self.ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                wrap=True,
            )
        if self.data.zero_width_count:
            self.ax.text(
                0.98,
                0.6,
                f"zero-width atom: {self.data.zero_width_count / max(1, self.data.eligible_count):.3g}",
                transform=self.ax.transAxes,
                ha="right",
                fontsize=10,
            )
        self.finish_plot(path=path)
