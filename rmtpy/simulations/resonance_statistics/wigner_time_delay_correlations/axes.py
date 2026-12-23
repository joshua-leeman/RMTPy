from collections.abc import Sequence

import numpy as np

from ...base_data import Data
from ...base_plot import Plot
from ...correlation_plotting import configure_correlation_y_axis
from ...plot_axes import latex_tick_labels, nice_major_ticks


def _configure_axes[PlotData: Data](
    plot: Plot[PlotData],
    /,
    *,
    extents: Sequence[np.ndarray],
    references: np.ndarray | None,
) -> None:
    if not plot.xlim:
        plot.xlim = (-10.0, 10.0)
    xticks = (
        (-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0)
        if plot.xlim == (-10.0, 10.0)
        else nice_major_ticks(*plot.xlim, num_intervals=4)
    )
    plot.axes.xticks = tuple(
        tick for tick in xticks if plot.xlim[0] <= tick <= plot.xlim[1]
    )
    plot.axes.xtick_labels = latex_tick_labels(
        plot.axes.xticks, show_positive_sign=False, min_decimal_places=1
    )
    plot.axes.xticks_minor = ()
    plot.ylim = configure_correlation_y_axis(
        plot.axes,
        extents=extents,
        references=references,
        ylim=plot.ylim if plot._custom_ylim else (),
    )
