import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Protocol, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import LogLocator, MaxNLocator

from .histograms import Histogram

MAJOR_TICK_STEPS: tuple[float, ...] = (1.0, 2.0, 2.5, 5.0, 10.0)


def power_of_ten_labels(exponents: Sequence[float]) -> tuple[str, ...]:
    return tuple(
        "$10^{0}$" if exponent == 0 else rf"$10^{{{int(exponent):+d}}}$"
        for exponent in exponents
    )


class Spine(Protocol):
    def set_linewidth(self, width: float) -> object: ...


class ConfigurableAxes(Protocol):
    @property
    def spines(self) -> Mapping[str, Spine]: ...
    def get_xscale(self) -> str: ...
    def get_yscale(self) -> str: ...
    def get_ylim(self) -> tuple[float, float]: ...
    def set_ylim(self, limits: tuple[float, float], /) -> object: ...
    def set_title(self, title: str, *, fontsize: float = ...) -> object: ...
    def set_xlabel(self, xlabel: str, *, fontsize: float = ...) -> object: ...

    def set_ylabel(
        self,
        ylabel: str,
        *,
        fontsize: float = ...,
        rotation: float = ...,
        labelpad: float = ...,
    ) -> object: ...
    def set_xticks(self, ticks: Sequence[float], *, minor: bool = False) -> object: ...
    def set_yticks(self, ticks: Sequence[float], *, minor: bool = False) -> object: ...

    def set_xticklabels(
        self,
        labels: Sequence[str],
        *,
        fontsize: float = ...,
    ) -> object: ...

    def set_yticklabels(
        self,
        labels: Sequence[str],
        *,
        fontsize: float = ...,
    ) -> object: ...

    def tick_params(
        self,
        axis: Literal["x", "y", "both"] = "both",
        *,
        which: Literal["major", "minor", "both"] = "major",
        direction: Literal["in", "out", "inout"] = "in",
        top: bool = True,
        bottom: bool = True,
        left: bool = True,
        right: bool = True,
        labelbottom: bool = True,
        labeltop: bool = True,
        labelleft: bool = True,
        labelright: bool = True,
        length: float = ...,
        labelsize: float = ...,
    ) -> object: ...


def nice_major_ticks(
    lower: float, upper: float, *, num_intervals: int = 5, symmetric: bool = False
) -> tuple[float, ...]:
    locator = MaxNLocator(
        nbins=num_intervals,
        steps=MAJOR_TICK_STEPS,
        min_n_ticks=3,
        symmetric=symmetric,
    )

    return tuple(float(value) for value in locator.tick_values(lower, upper))


def major_tick_step(major_ticks: tuple[float, ...]) -> float:
    nn_major_ticks = zip(major_ticks, major_ticks[1:], strict=False)
    tick_steps = [right - left for left, right in nn_major_ticks if right > left]

    return min(tick_steps)


def minor_ticks(major_ticks: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(
        0.5 * (major_ticks[index] + major_ticks[index + 1])
        for index in range(len(major_ticks) - 1)
    )


def latex_tick_labels(
    major_ticks: tuple[float, ...],
    *,
    show_positive_sign: bool,
    min_decimal_places: int = 0,
) -> tuple[str, ...]:
    decimal_places = 0
    if len(major_ticks) > 1:
        step = major_tick_step(major_ticks)
    else:
        step = abs(major_ticks[0]) if major_ticks else 1.0

    if step > 0.0:
        decimal_places = max(0, -math.floor(math.log10(step)))
        scaled_step = step * math.pow(10.0, decimal_places)
        if not math.isclose(
            scaled_step, round(scaled_step), rel_tol=1e-09, abs_tol=1e-09
        ):
            decimal_places += 1

    decimal_places = max(decimal_places, min_decimal_places)
    while decimal_places < 6 and any(
        not math.isclose(
            tick * math.pow(10.0, decimal_places),
            round(tick * math.pow(10.0, decimal_places)),
            rel_tol=1e-09,
            abs_tol=1e-09,
        )
        for tick in major_ticks
    ):
        decimal_places += 1

    zero_tolerance = abs(step) * 1e-09
    labels: list[str] = []
    for tick in major_ticks:
        value = 0.0 if abs(tick) <= zero_tolerance else tick
        sign = "+" if show_positive_sign and value > 0.0 else ""
        labels.append(f"${sign}{value:.{decimal_places}f}$")

    return tuple(labels)


def configure_coefficient_histogram_axes(
    data: Histogram,
    axes: PlotAxes,
    /,
) -> tuple[tuple[float, float], tuple[float, float]]:
    total_count = int(np.sum(data.counts))

    if total_count:
        cumulative_counts = np.cumsum(data.counts)
        quantile_indices = np.searchsorted(
            cumulative_counts, np.multiply((0.01, 0.99), total_count), side="left"
        )
        lower_index, upper_index = cast(list[int], quantile_indices.tolist())
        lower = float(cast(np.floating, data.bins[lower_index]))
        upper = float(cast(np.floating, data.bins[upper_index + 1]))
    else:
        lower = float(cast(np.floating, data.bins[0]))
        upper = float(cast(np.floating, data.bins[-1]))

    occupied_extent = max(abs(lower), abs(upper))
    enclosing_ticks = nice_major_ticks(
        -occupied_extent, occupied_extent, num_intervals=4, symmetric=True
    )
    axes.xticks = enclosing_ticks
    horizontal_padding = 0.5 * major_tick_step(axes.xticks)
    xlim = (axes.xticks[0] - horizontal_padding, axes.xticks[-1] + horizontal_padding)
    axes.xticks_minor = minor_ticks(axes.xticks)
    axes.xtick_labels = latex_tick_labels(axes.xticks, show_positive_sign=False)

    histogram_peak = float(np.max(data.histogram, initial=0.0))
    y_tick_target = histogram_peak if histogram_peak > 0.0 else 1.0
    axes.yticks = nice_major_ticks(0.0, y_tick_target)
    ylim = (0.0, axes.yticks[-1])
    axes.yticks_minor = minor_ticks(axes.yticks)
    axes.ytick_labels = latex_tick_labels(
        axes.yticks, show_positive_sign=False, min_decimal_places=1
    )

    return (xlim, ylim)


def configure_form_factor_axes(
    axes: Axes, /, *, dimension: int, x_tick_count: int, y_tick_count: int
) -> None:
    set_xscale = cast(Callable[..., object], axes.set_xscale)
    set_yscale = cast(Callable[..., object], axes.set_yscale)

    _ = set_xscale("log", base=dimension)
    _ = set_yscale("log", base=dimension)

    set_x_locator = cast(Callable[..., object], axes.xaxis.set_major_locator)
    set_y_locator = cast(Callable[..., object], axes.yaxis.set_major_locator)

    _ = set_x_locator(LogLocator(base=dimension, numticks=x_tick_count))
    _ = set_y_locator(LogLocator(base=dimension, numticks=y_tick_count))


def configure_form_factor_minor_ticks(axes: ConfigurableAxes, /) -> None:
    _ = axes.tick_params(
        axis="both", which="minor", bottom=False, top=False, left=False, right=False
    )


def _axis_limits(limits: tuple[float, ...], /) -> tuple[float, float]:
    if len(limits) != 2:
        raise ValueError("`xlim` and `ylim` must contain exactly two values.")

    return (limits[0], limits[1])


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class PlotAxes:
    axes_width: float = 1.0
    title: str = ""

    xlabel: str = ""
    ylabel: str = ""
    ylabel_fontsize: int = 12
    xlabel_fontsize: int = 12

    xticks: tuple[float, ...] = ()
    yticks: tuple[float, ...] = ()
    xticks_minor: tuple[float, ...] = ()
    yticks_minor: tuple[float, ...] = ()

    tick_length: float = 6.0
    tick_fontsize: int = 10

    xtick_labels: tuple[str, ...] = ()
    ytick_labels: tuple[str, ...] = ()

    def configure(self, axes: ConfigurableAxes) -> None:
        vertical_limits = axes.get_ylim()
        lower, upper = sorted(vertical_limits)
        ytick_indices = tuple(
            index for index, tick in enumerate(self.yticks) if lower <= tick <= upper
        )
        yticks = tuple(self.yticks[index] for index in ytick_indices)
        ytick_labels = (
            tuple(self.ytick_labels[index] for index in ytick_indices)
            if self.ytick_labels
            else ()
        )
        yticks_minor = tuple(tick for tick in self.yticks_minor if lower <= tick <= upper)
        for spine in axes.spines.values():
            _ = spine.set_linewidth(self.axes_width)

        is_log_log = axes.get_xscale() == axes.get_yscale() == "log"
        if self.title:
            _ = axes.set_title(self.title, fontsize=self.xlabel_fontsize)
        if self.xlabel:
            _ = axes.set_xlabel(self.xlabel, fontsize=self.xlabel_fontsize)
        if self.ylabel:
            _ = axes.set_ylabel(self.ylabel, fontsize=self.ylabel_fontsize)

        if self.xticks:
            _ = axes.set_xticks(self.xticks)
        if self.yticks:
            _ = axes.set_yticks(yticks)

        if self.xticks_minor:
            _ = axes.set_xticks(self.xticks_minor, minor=True)
        elif is_log_log and len(self.xticks) > 1:
            x_tick_pairs = zip(self.xticks, self.xticks[1:], strict=False)
            x_minor_ticks = tuple(
                math.sqrt(left_tick * right_tick)
                for left_tick, right_tick in x_tick_pairs
            )
            _ = axes.set_xticks(
                x_minor_ticks,
                minor=True,
            )

        if self.yticks_minor:
            _ = axes.set_yticks(yticks_minor, minor=True)
        elif is_log_log and len(yticks) > 1:
            y_tick_pairs = zip(yticks, yticks[1:], strict=False)
            y_minor_ticks = tuple(
                math.sqrt(left_tick * right_tick)
                for left_tick, right_tick in y_tick_pairs
            )
            _ = axes.set_yticks(
                y_minor_ticks,
                minor=True,
            )

        _ = axes.tick_params(
            direction="in",
            top=True,
            bottom=True,
            left=True,
            right=True,
            which="both",
            length=self.tick_length,
        )
        if is_log_log:
            _ = axes.tick_params(
                axis="both",
                which="minor",
                length=self.tick_length / 2,
                labelbottom=False,
                labeltop=False,
                labelleft=False,
                labelright=False,
            )
        if self.xtick_labels:
            _ = axes.set_xticklabels(self.xtick_labels, fontsize=self.tick_fontsize)
        else:
            _ = axes.tick_params(axis="x", labelsize=self.tick_fontsize)

        if self.ytick_labels:
            _ = axes.set_yticklabels(ytick_labels, fontsize=self.tick_fontsize)
        else:
            _ = axes.tick_params(axis="y", labelsize=self.tick_fontsize)

        _ = axes.set_ylim(vertical_limits)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class LogDimensionTimeAxes(PlotAxes):
    xticks: tuple[float, ...] = (0.0, 0.5, 1.0)
    xlabel: str = r"$\log_D (N_\text{m} t / t_0)$"
    xtick_labels: tuple[str, ...] = (
        r"$0.0$",
        r"$0.5$",
        r"$1.0$",
    )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class LogDimensionUnfoldedTimeAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, -0.5, 0.0)
    xlabel: str = r"$\log_D (\tau / \tau_\text{\tiny H})$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$-0.5$", "$0.0$")


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class EnergyHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, 0.0, 1.0)
    xticks_minor: tuple[float, ...] = (-0.5, 0.5)
    xlabel: str = r"$E_\mu / E_0$"
    xtick_labels: tuple[str, ...] = ("$-1.0$", "$0.0$", "$+1.0$")

    yticks: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
    yticks_minor: tuple[float, ...] = (0.5, 1.5, 2.5)
    ylabel: str = r"$\pi E_0 \widehat{f}_{E_\mu}$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$1.0$", "$2.0$", "$3.0$")


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class SpacingHistogramAxes(PlotAxes):
    xticks: tuple[float, ...] = (0.0, 1.0, 2.0)
    xticks_minor: tuple[float, ...] = (0.5, 1.5)
    xlabel: str = r"$s / \overline{s}$"
    xtick_labels: tuple[str, ...] = ("", "$1.0$", "$2.0$")

    yticks: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
    yticks_minor: tuple[float, ...] = (0.25, 0.75, 1.25)
    ylabel: str = r"$\overline{s}\,\widehat{f}_S$"
    ytick_labels: tuple[str, ...] = ("$0.0$", "$0.5$", "$1.0$", "$1.5$")
