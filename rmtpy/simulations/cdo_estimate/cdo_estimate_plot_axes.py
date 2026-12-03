import dataclasses
import math
from collections.abc import Callable
from typing import cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

from ..plot_axes import (
    ConfigurableAxes,
    LogDimensionTimeAxes,
    LogDimensionUnfoldedTimeAxes,
    PlotAxes,
    configure_form_factor_axes,
    configure_form_factor_minor_ticks,
    latex_tick_labels,
    nice_major_ticks,
)
from ..time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from .cdo_estimate.cdo_estimate_data import CDOEstimateData, RealFeatures, RealSeries
from .cdo_estimate_statistics import CDOQuantity

MAX_MAJOR_TICKS: int = 8
LINEAR_Y_PROFILES: dict[tuple[CDOQuantity, bool], tuple[float, float, float, int]] = {
    ("hilbert_schmidt_divergence", False): (0, 1, 0.25, 2),
    ("kullback_leibler_divergence", False): (0, 1, 0.25, 2),
    ("hilbert_schmidt_divergence", True): (0, 2, 1, 1),
    ("kullback_leibler_divergence", True): (0, 0.5, 0.25, 2),
}


@dataclasses.dataclass(kw_only=True, eq=False)
class CDOAxes(PlotAxes):
    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        configure_form_factor_minor_ticks(axes)
        _ = axes.tick_params(
            axis="both",
            which="minor",
            labelbottom=False,
            labeltop=False,
            labelleft=False,
            labelright=False,
        )


def configure_time_axes(axes: PlotAxes, data: CDOEstimateData) -> tuple[float, float]:
    raw = data.unfolding == "raw"
    template = LogDimensionTimeAxes() if raw else LogDimensionUnfoldedTimeAxes()
    support = LOG_D_TIME_SUPPORT if raw else LOG_D_UNFOLDED_TIME_SUPPORT
    axes.xlabel = template.xlabel
    axes.xtick_labels = template.xtick_labels
    axes.xticks = tuple(data.scale * data.dimension**power for power in template.xticks)
    axes.xticks_minor = tuple(
        math.sqrt(left * right)
        for left, right in zip(axes.xticks, axes.xticks[1:], strict=False)
    )
    return (
        data.scale * data.dimension ** support[0],
        data.scale * data.dimension ** support[1],
    )


def configure_scales(ax: Axes, *, dimension: int, y_log_base: int | None = None) -> None:
    configure_form_factor_axes(ax, dimension=dimension, x_tick_count=3, y_tick_count=3)
    set_yscale = cast(Callable[..., object], ax.set_yscale)
    _ = set_yscale("linear") if y_log_base is None else set_yscale("log", base=y_log_base)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def _path_values_at_time(vertices: RealFeatures, time: float) -> RealSeries:
    """Intersect a curve or band with a time on its logarithmic x-axis."""
    finite = np.isfinite(vertices).all(axis=1) & (vertices[:, 0] > 0)
    exact = vertices[finite & (vertices[:, 0] == time), 1]
    left, right = vertices[:-1], vertices[1:]
    crossing = (
        finite[:-1]
        & finite[1:]
        & (np.minimum(left[:, 0], right[:, 0]) < time)
        & (time < np.maximum(left[:, 0], right[:, 0]))
    )
    left, right = left[crossing], right[crossing]
    fraction = (np.log(time) - np.log(left[:, 0])) / (
        np.log(right[:, 0]) - np.log(left[:, 0])
    )
    return np.concatenate((exact, left[:, 1] + fraction * (right[:, 1] - left[:, 1])))


def _finite_extents(
    ax: Axes, *, xlim: tuple[float, ...] = (), interpolate: bool = False
) -> tuple[float, float] | None:
    paths = [np.asarray(line.get_path().vertices, dtype=float) for line in ax.lines]
    for collection in ax.collections:
        for path in collection.get_paths():
            vertices = np.asarray(path.vertices, dtype=float)

            if len(vertices) and np.ptp(vertices[:, 0]) > 0:
                paths.append(vertices)
    lower, upper = math.inf, -math.inf
    for vertices in paths:
        valid = np.isfinite(vertices).all(axis=1)
        if xlim:
            valid &= (vertices[:, 0] >= xlim[0]) & (vertices[:, 0] <= xlim[1])
        values = vertices[valid, 1]
        if xlim and interpolate:
            values = np.concatenate(
                (values, *(_path_values_at_time(vertices, time) for time in xlim))
            )
        if ax.get_yscale() == "log":
            values = values[values > 0]
        if len(values):
            lower, upper = (
                min(lower, float(cast(np.floating, values.min()))),
                max(upper, float(cast(np.floating, values.max()))),
            )
    return (lower, upper) if lower <= upper else None


def configure_linear_y_axis(
    ax: Axes,
    axes: PlotAxes,
    *,
    dimension: int,
    quantity: CDOQuantity,
    scaled_excess: bool,
    limits: tuple[float, ...] = (),
    xlim: tuple[float, ...] = (),
    max_major_ticks: int = MAX_MAJOR_TICKS,
    integer_ticks: bool = False,
) -> None:
    lower, upper, minimum_step, decimals = LINEAR_Y_PROFILES[quantity, scaled_excess]
    if integer_ticks:
        minimum_step, decimals = max(1, minimum_step), 0
    extents = _finite_extents(ax, xlim=xlim)
    if extents is not None:
        upper = max(upper, extents[1])
    if limits:
        lower, upper = limits
    exponent = math.floor(math.log10(minimum_step))
    while True:
        for factor in (1, 2, 2.5, 5):
            if decimals == 0 and factor == 2.5:
                continue
            step = factor * 10.0**exponent
            if step < minimum_step or not math.isclose(
                step, round(step, decimals), rel_tol=1e-12
            ):
                continue
            first = math.floor(lower / step + 1e-12)
            last = math.ceil(upper / step - 1e-12)
            if last - first + 1 <= max_major_ticks:
                ticks = tuple(
                    0.0 if index == 0 else index * step
                    for index in range(first, last + 1)
                )
                break
        else:
            exponent += 1
            continue
        break
    if limits:
        ticks = tuple(tick for tick in ticks if lower <= tick <= upper)
        display_limits = lower, upper
    else:
        display_limits = ticks[0], ticks[-1]
    exponent = math.floor(math.log10(step)) if max(abs(lower), abs(upper)) >= 1e4 else 0
    labels = latex_tick_labels(
        tuple(tick / 10.0**exponent for tick in ticks),
        show_positive_sign=False,
        min_decimal_places=decimals,
    )
    formatter = FixedFormatter(labels)
    if exponent:
        formatter.set_offset_string(rf"$\times 10^{{{exponent}}}$")
    axes.yticks = ticks

    axes.ytick_labels = ()
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(formatter)
    _ = ax.set_ylim(display_limits)


def configure_zoom_y_axis(
    ax: Axes, axes: PlotAxes, *, limits: tuple[float, float]
) -> None:
    ticks = tuple(
        tick
        for tick in nice_major_ticks(*limits, num_intervals=5)
        if limits[0] <= tick <= limits[1]
    )
    axes.yticks = ticks
    axes.ytick_labels = ()
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(
        FixedFormatter(latex_tick_labels(ticks, show_positive_sign=False))
    )
    _ = ax.set_ylim(limits)


def configure_survival_y_axis(
    ax: Axes, axes: PlotAxes, *, dimension: int, limits: tuple[float, ...] = ()
) -> None:
    lower, upper = dimension**-2.2, dimension**0.2
    powers = (-2, -1, 0)
    if limits:
        lower, upper = limits
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
        raise ValueError("Survival y limits must be finite, positive, and increasing.")
    axes.yticks = tuple(
        dimension**power for power in powers if lower <= dimension**power <= upper
    )
    axes.ytick_labels = tuple(
        "$1$" if power == 0 else rf"$D^{{{power}}}$"
        for power in powers
        if lower <= dimension**power <= upper
    )
    _ = ax.set_ylim(lower, upper)


def configure_ratio_y_axis(ax: Axes, *, limits: tuple[float, ...] = ()) -> None:
    extents = _finite_extents(ax)
    if limits:
        lower, upper = limits
    elif extents is None:
        lower, upper = 10**-0.05, 10**0.05
    elif math.isclose(extents[0], extents[1], rel_tol=1e-14):
        center = math.log10(extents[0])
        lower, upper = 10 ** (center - 0.05), 10 ** (center + 0.05)
    else:
        lower, upper = extents
    log_lower, log_upper = math.log10(lower), math.log10(upper)
    ticks = tuple(
        dict.fromkeys(
            10**power for power in nice_major_ticks(log_lower, log_upper, num_intervals=7)
        )
    )
    if limits:
        ticks = tuple(tick for tick in ticks if lower <= tick <= upper)
    else:
        lower, upper = ticks[0], ticks[-1]
    precision = 4
    while precision < 17 and len({f"{value:.{precision}g}" for value in ticks}) < len(
        ticks
    ):
        precision += 1
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(
        FixedFormatter(
            ["$10^{0}$" if value == 1 else f"{value:.{precision}g}" for value in ticks]
        )
    )
    _ = ax.set_ylim((lower, upper))
