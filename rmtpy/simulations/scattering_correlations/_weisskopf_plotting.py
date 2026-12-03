"""Axes for channel-scaled correlations in Weisskopf separation units."""

import numpy as np

from ...naming import format_fixed_decimal
from ..plot_axes import latex_tick_labels, nice_major_ticks
from .coordinates import MAX_SEPARATION

REFERENCE_NAMES = ("GOE", "GUE")


def _format_center_energy(energy: float) -> str:
    return "0" if energy == 0 else format_fixed_decimal(energy)


def _configure_axes(plot, *, extents, references=None, residual=False):
    plot.xlim = plot.xlim or (0.0, MAX_SEPARATION)
    plot.axes.xticks = tuple(float(t) for t in range(6))
    plot.axes.xtick_labels = latex_tick_labels(
        plot.axes.xticks, show_positive_sign=False, min_decimal_places=1
    )
    plot.axes.xticks_minor = ()
    if plot._custom_ylim:
        limits = tuple(plot.ylim)
        ticks = nice_major_ticks(*limits)
    elif residual or (
        references is not None
        and np.all(np.isfinite(references))
        and np.max(np.abs(references)) <= 1e-3
    ):
        limits = (-1.2, 1.2)
        ticks = (-1.0, -0.5, 0.0, 0.5, 1.0)
    else:
        values = np.concatenate([np.asarray(a).ravel() for a in extents])
        values = values[np.isfinite(values)]
        maximum = float(np.max(values, initial=0.0))
        limits = (-0.1, 1.1 * maximum if maximum > 0 else 0.1)
        ticks = tuple(t for t in nice_major_ticks(0.0, limits[1]) if t >= 0)
    plot.ylim = limits
    plot.axes.yticks = tuple(t for t in ticks if limits[0] <= t <= limits[1])
    plot.axes.ytick_labels = latex_tick_labels(
        plot.axes.yticks, show_positive_sign=False, min_decimal_places=1
    )
    plot.axes.yticks_minor = ()
