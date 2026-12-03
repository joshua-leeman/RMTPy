import dataclasses
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

from ..._plotting import _pad_ylim
from ..base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ..plot_axes import (
    ConfigurableAxes,
    PlotAxes,
    latex_tick_labels,
    nice_major_ticks,
    power_of_ten_labels,
)
from ..plot_legend import PlotLegend
from .cdo_estimate.cdo_estimate_data import CDOEstimateData
from .cdo_estimate_plot_axes import CDOAxes, configure_scales, configure_time_axes

type Observable = Literal["purity", "von_neumann_entropy", "mean_state_trace_distance"]
LABELS: dict[Observable, tuple[str, str]] = {
    "purity": (
        "Purity of the Ensemble-Averaged State",
        r"$\gamma(t)$",
    ),
    "von_neumann_entropy": (
        "Von Neumann Entropy of the Ensemble-Averaged State",
        r"$S(t)$",
    ),
    "mean_state_trace_distance": (
        "Trace Distance: Mean State and Measured-SFF Estimate",
        r"$d_{\mathrm{Tr}}(\overline{\rho},\sigma_{\mathrm{SFF}})$",
    ),
}


@dataclasses.dataclass(kw_only=True, eq=False)
class MeanStateObservablePlot(Plot[CDOEstimateData], ABC):
    axes: PlotAxes = dataclasses.field(default_factory=CDOAxes)

    @property
    @override
    def _nonnegative_ordinate(self) -> bool:
        return True

    @property
    @abstractmethod
    def quantity(self) -> Observable:
        raise NotImplementedError

    @property
    @override
    def file_name(self) -> str:
        suffix = self.data.file_name.removeprefix("cdo_estimate")
        return f"{self.quantity}{suffix}_plot"

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return
        default_xlim = configure_time_axes(self.axes, self.data)
        if not self.xlim:
            self.xlim = default_xlim
        title, label = LABELS[self.quantity]
        self.axes.title = self.simulation_title(title)
        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"
        if self.quantity == "mean_state_trace_distance" and self.ensemble.dyson_index in (
            0,
            4,
        ):
            self.axes.title += "\nExperimental CDO: channel formula unvalidated"
        self.axes.ylabel = label
        legend_label = (
            self.data.reference_labels[0] + " (measured SFF)"
            if self.quantity == "mean_state_trace_distance"
            else label
        )
        self.legend = PlotLegend(
            handles=(
                Line2D([0], [0], color="black", linewidth=ENSEMBLE_AVERAGED_CURVE_WIDTH),
            ),
            labels=(self.monte_carlo_label() + "\n" + legend_label,),
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        self._derived_attributes_are_set = True

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        self.set_derived_attributes()
        self.build_figure()
        dimension = self.data.dimension
        configure_scales(self.ax, dimension=dimension)
        values = getattr(self.data, self.quantity)
        valid = np.isfinite(values)
        self.draw_curve(
            self.data.times,
            np.where(valid, values, np.nan),
            color="black",
            alpha=1,
            width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
            zorder=3,
            label=self.legend.labels[0],
        )
        visible = (
            valid & (self.data.times >= self.xlim[0]) & (self.data.times <= self.xlim[1])
        )
        finite = values[visible]
        if not len(finite):
            quantity_label = (
                "trace distances"
                if self.quantity == "mean_state_trace_distance"
                else "purity values"
                if self.quantity == "purity"
                else "entropy values"
            )
            self.ax.text(
                0.5,
                0.5,
                f"No finite {quantity_label} in the displayed time range.",
                transform=self.ax.transAxes,
                ha="center",
                va="center",
            )
        if self.ylim:
            lower, upper = self.ylim
            ticks = nice_major_ticks(lower, upper)
            ticks = tuple(tick for tick in ticks if lower <= tick <= upper)
        elif len(finite) and np.any(finite != 0):
            lower, upper = min(0.0, float(finite.min())), max(0.0, float(finite.max()))
            headroom = 0.1 * (upper - lower)
            ticks = nice_major_ticks(
                lower - headroom if lower < 0 else lower,
                upper + headroom if upper > 0 else upper,
                num_intervals=5,
            )
            lower, upper = ticks[0], ticks[-1]
        else:
            lower = 0.0
            upper = 1 / dimension if self.quantity == "mean_state_trace_distance" else 1.0
            ticks = tuple(float(v) for v in np.linspace(lower, upper, 6))
        self.axes.yticks = ticks
        self.axes.ytick_labels = latex_tick_labels(ticks, show_positive_sign=False)
        self.ax.set_ylim(lower, upper)
        self.finish_plot(path)


@dataclasses.dataclass(kw_only=True, eq=False)
class MeanStateRelaxationPlot(MeanStateObservablePlot, ABC):
    deviation_ax: Axes = dataclasses.field(init=False, repr=False)
    deviation_ylim: tuple[float, ...] = ()
    _deviation_axes: PlotAxes = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.deviation_ylim and (
            len(self.deviation_ylim) != 2
            or not all(math.isfinite(value) for value in self.deviation_ylim)
            or not 0 < self.deviation_ylim[0] < self.deviation_ylim[1]
        ):
            raise ValueError(
                "Deviation y limits must be finite, positive, and increasing."
            )

    @override
    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return
        super().set_derived_attributes()
        self._deviation_axes = dataclasses.replace(
            self.axes,
            title="",
            ylabel=r"$\gamma(t)-1/D$" if self.quantity == "purity" else r"$\ln D-S(t)$",
            yticks=(),
            ytick_labels=(),
            yticks_minor=(),
        )

        for axes in (self.axes, self._deviation_axes):
            tick_indices = tuple(
                index
                for index, tick in enumerate(axes.xticks)
                if self.xlim[0] <= tick <= self.xlim[1]
            )
            axes.xtick_labels = tuple(axes.xtick_labels[index] for index in tick_indices)
            axes.xticks = tuple(axes.xticks[index] for index in tick_indices)
            axes.xticks_minor = tuple(
                tick for tick in axes.xticks_minor if self.xlim[0] <= tick <= self.xlim[1]
            )
        self.axes.xlabel = ""
        if self.quantity == "von_neumann_entropy":
            self.legend.loc = "lower right"
            self.legend.bbox = (0.98, 0.05)

    @override
    def build_figure(self) -> None:
        super().build_figure()
        width, height = self.fig.get_size_inches()
        self.fig.set_size_inches(width, 1.5 * height)
        grid = self.fig.add_gridspec(2, 1, hspace=0.12)
        self.ax.set_subplotspec(grid[0])
        self.deviation_ax = self.fig.add_subplot(grid[1], sharex=self.ax)
        self.ax.tick_params(axis="x", labelbottom=False)

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.build_figure()
        dimension = self.data.dimension
        purity = self.quantity == "purity"
        values = getattr(self.data, self.quantity)
        level = 1 / dimension if purity else float(np.log(dimension))
        deviations = values - level if purity else level - values
        guide = dimension**-2 if purity else dimension**-1
        valid = np.isfinite(values)
        visible = (self.data.times >= self.xlim[0]) & (self.data.times <= self.xlim[1])
        configure_scales(self.ax, dimension=dimension)
        configure_scales(self.deviation_ax, dimension=dimension, y_log_base=10)
        self.draw_curve(
            self.data.times,
            np.where(valid, values, np.nan),
            color="black",
            alpha=1,
            width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
            zorder=3,
            label=self.legend.labels[0],
        )
        reference_label = (
            r"Maximally mixed: $1/D$" if purity else r"Maximally mixed: $\ln D$"
        )
        self.draw_curve(
            self.data.times,
            np.full(self.data.num_times, level),
            color="#777777",
            alpha=1,
            width=1,
            zorder=1,
            label=reference_label,
            style="dashed",
        )
        self._rendered_legend.handles += (self.ax.lines[-1],)
        self._rendered_legend.labels += (reference_label,)
        finite = values[valid & visible]
        if not len(finite):
            self.ax.text(
                0.5,
                0.5,
                "No finite observable values in the displayed time range.",
                transform=self.ax.transAxes,
                ha="center",
                va="center",
            )
        if self.ylim:
            lower, upper = self.ylim
            ticks = tuple(
                tick for tick in nice_major_ticks(lower, upper) if lower <= tick <= upper
            )
        else:
            lower = min(0.0, float(finite.min())) if len(finite) else 0.0
            upper = max(level, float(finite.max())) if len(finite) else level
            headroom = 0.1 * (upper - lower)
            ticks = nice_major_ticks(
                lower - headroom if lower < 0 else lower, upper + headroom
            )
            lower, upper = ticks[0], ticks[-1]
        self.axes.yticks = ticks
        self.axes.ytick_labels = latex_tick_labels(ticks, show_positive_sign=False)
        self.ax.set_ylim(lower, upper)

        positive = np.isfinite(deviations) & (deviations > 0)
        self.draw_curve(
            self.data.times,
            np.where(positive, deviations, np.nan),
            axis=self.deviation_ax,
            color="black",
            alpha=1,
            width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
            zorder=3,
            label=self._deviation_axes.ylabel,
        )
        guide_label = (r"$D^{-2}$" if purity else r"$D^{-1}$") + " (scale guide)"
        self.draw_curve(
            self.data.times,
            np.full(self.data.num_times, guide),
            axis=self.deviation_ax,
            color="#888888",
            alpha=1,
            width=1,
            zorder=1,
            label=guide_label,
            style="dotted",
        )
        positive_values = deviations[positive & visible]
        if self.deviation_ylim:
            lower, upper = self.deviation_ylim
        elif len(positive_values):
            first = math.floor(math.log10(min(guide, float(positive_values.min()))))
            last = math.ceil(math.log10(max(guide, float(positive_values.max()))))
            if first == last:
                first, last = first - 1, last + 1
            lower, upper = 10.0**first, 10.0**last
        else:
            lower, upper = guide / 10, guide * 10
        if not len(positive_values):
            self.deviation_ax.text(
                0.5,
                0.5,
                "No positive departures in the displayed time range.",
                transform=self.deviation_ax.transAxes,
                ha="center",
                va="center",
            )
        self.deviation_ax.set_ylim(lower, upper)
        self._deviation_axes.yticks = tuple(
            float(tick)
            for tick in LogLocator(base=10, numticks=7).tick_values(lower, upper)
            if lower <= tick <= upper
        )
        self._deviation_axes.ytick_labels = power_of_ten_labels(
            tuple(round(math.log10(tick)) for tick in self._deviation_axes.yticks)
        )
        self._deviation_axes.configure(
            cast(ConfigurableAxes, cast(object, self.deviation_ax))
        )
        if not self.deviation_ylim and len(positive_values):
            _pad_ylim(self.deviation_ax)
        self.deviation_ax.set_xlim(self.xlim[0], self.xlim[1])
        PlotLegend(
            handles=tuple(self.deviation_ax.lines),
            labels=(self._deviation_axes.ylabel, guide_label),
            loc="upper right",
            bbox=(0.98, 0.95),
        ).configure(self.deviation_ax)
        self.finish_plot(path)


@dataclasses.dataclass(kw_only=True, eq=False)
class PurityPlot(MeanStateRelaxationPlot):
    @property
    @override
    def quantity(self) -> Observable:
        return "purity"


@dataclasses.dataclass(kw_only=True, eq=False)
class VonNeumannEntropyPlot(MeanStateRelaxationPlot):
    @property
    @override
    def quantity(self) -> Observable:
        return "von_neumann_entropy"


@dataclasses.dataclass(kw_only=True, eq=False)
class MeanStateTraceDistancePlot(MeanStateObservablePlot):
    @property
    @override
    def quantity(self) -> Observable:
        return "mean_state_trace_distance"
