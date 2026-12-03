"""Shared presentation of physical spectral and resonance densities."""

import numpy as np

from ..ensembles import ManyBodyEnsemble, PoissonEnsemble, SachdevYeKitaevEnsemble
from .base_data import Data
from .base_plot import Plot
from .plot_axes import latex_tick_labels, minor_ticks, nice_major_ticks


def polynomial_weight_label(ensemble: ManyBodyEnsemble) -> str:
    if isinstance(ensemble, PoissonEnsemble):
        return r"$\rho_{\mathrm{unif}}(E)$"
    if isinstance(ensemble, SachdevYeKitaevEnsemble):
        return r"$\rho_{\mathrm{QH}}(E)$"
    return r"$\rho_{\mathrm{SC}}(E)$"


def configure_density_range[PlotData: Data](
    plot: Plot[PlotData], *, density_peak: float
) -> None:
    """Expand the dimensionless range for tall peaks, then use physical units."""
    scale = np.pi * plot.ensemble.spectral_radius
    if not plot._custom_ylim and density_peak * scale > plot.ylim[1]:
        plot.axes.yticks = nice_major_ticks(0.0, density_peak * scale)
        plot.axes.yticks_minor = minor_ticks(plot.axes.yticks)
        plot.axes.ytick_labels = latex_tick_labels(
            plot.axes.yticks, show_positive_sign=False, min_decimal_places=1
        )
        plot.ylim = (0.0, plot.axes.yticks[-1])
    plot.scale_limits_and_ticks(y=lambda value: value / scale)
