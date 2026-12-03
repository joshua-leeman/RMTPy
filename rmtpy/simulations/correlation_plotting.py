from collections.abc import Sequence

import numpy as np

from .plot_axes import PlotAxes, _axis_limits, latex_tick_labels, nice_major_ticks


def configure_correlation_y_axis(
    axes: PlotAxes,
    /,
    *,
    extents: Sequence[np.ndarray],
    references: np.ndarray | None,
    ylim: tuple[float, ...] = (),
) -> tuple[float, ...]:
    """Configure ticks and unpadded limits in the displayed correlation units."""
    if ylim:
        lower, upper = sorted(_axis_limits(ylim))
        ticks = nice_major_ticks(lower, upper)
    else:
        finite = np.concatenate([extent.ravel() for extent in extents])
        finite = finite[np.isfinite(finite)]
        lower = min(0.0, float(np.min(finite, initial=0.0)))
        upper = max(0.0, float(np.max(finite, initial=0.0)))
        zero_reference = (
            references is not None
            and references.size > 0
            and np.all(np.isfinite(references))
            and np.all(np.abs(references) <= 1e-6)
        )
        if zero_reference:
            extent = max(0.01, abs(lower), abs(upper))
            lower, upper = -extent, extent
        elif lower == upper:
            lower, upper = -0.05, 0.05
        ticks = nice_major_ticks(lower, upper, symmetric=bool(zero_reference))
        lower, upper = ticks[0], ticks[-1]
        ylim = (lower, upper)

    axes.yticks = tuple(tick for tick in ticks if lower <= tick <= upper)
    axes.ytick_labels = latex_tick_labels(
        axes.yticks, show_positive_sign=False, min_decimal_places=1
    )
    axes.yticks_minor = ()
    return ylim
