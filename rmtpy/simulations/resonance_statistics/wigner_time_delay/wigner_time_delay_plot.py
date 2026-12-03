import dataclasses
from pathlib import Path
from typing import override

import numpy as np

from ...._plotting import _nonnegative_curves
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import PlotAxes, latex_tick_labels, minor_ticks, nice_major_ticks
from ...plot_legend import PlotLegend
from ..resonance_histogram.resonance_histogram_plot import ResonanceHistogramAxes
from .wigner_time_delay_data import WignerTimeDelayData


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class WignerTimeDelayPlot(Plot[WignerTimeDelayData]):
    axes: PlotAxes = dataclasses.field(
        default_factory=lambda: dataclasses.replace(
            ResonanceHistogramAxes(),
            xlabel=r"$E/E_0$",
            ylabel=r"$\overline{t_\text{W}}(E)$",
        )
    )

    @property
    @override
    def _nonnegative_ordinate(self) -> bool:
        return _nonnegative_curves(
            (self.data.energies, self.data.mean_delay),
            (self.data.reference_energies, self.data.reference_mean_delay),
            xlim=self.xlim,
        )

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return
        custom_ylim = self._custom_ylim
        xscale = self.ensemble.spectral_radius
        if self.xlim:
            self.scale_limits_and_ticks(x=lambda value: value * xscale)
        else:
            self.xlim = (float(self.data.energies[0]), float(self.data.energies[-1]))
            self.axes.xticks = tuple(value * xscale for value in self.axes.xticks)
            self.axes.xticks_minor = tuple(
                value * xscale for value in self.axes.xticks_minor
            )
        if not custom_ylim:
            visible = (self.data.energies >= self.xlim[0]) & (
                self.data.energies <= self.xlim[1]
            )
            reference_visible = (self.data.reference_energies >= self.xlim[0]) & (
                self.data.reference_energies <= self.xlim[1]
            )
            errors = (
                np.nan_to_num(self.data.standard_error, nan=0)
                if self.show_uncertainty
                else np.zeros_like(self.data.energies)
            )
            lower = self.data.mean_delay - errors
            upper = self.data.mean_delay + errors
            trough = (
                0.0
                if self._nonnegative_ordinate
                else min(
                    float(np.min(lower[visible & np.isfinite(lower)], initial=0)),
                    float(
                        np.min(
                            self.data.reference_mean_delay[
                                reference_visible
                                & np.isfinite(self.data.reference_mean_delay)
                            ],
                            initial=0,
                        )
                    ),
                )
            )
            peak = max(
                float(np.max(upper[visible & np.isfinite(upper)], initial=0)),
                float(
                    np.max(self.data.reference_mean_delay[reference_visible], initial=0)
                ),
            )
            ticks = nice_major_ticks(trough, peak if peak > 0 else 1, num_intervals=5)
            self.ylim = (ticks[0], ticks[-1])
            self.axes.yticks = ticks
            self.axes.yticks_minor = minor_ticks(ticks)
            self.axes.ytick_labels = latex_tick_labels(
                ticks, show_positive_sign=False, min_decimal_places=1
            )
        self.axes.title = self.simulation_title("Wigner Time Delay")
        self.legend = PlotLegend(
            labels=(self.monte_carlo_label(), r"$t_\text{H}(E)/\Lambda$"),
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        self._derived_attributes_are_set = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.build_figure()
        self.draw_curve(
            self.data.reference_energies,
            self.data.reference_mean_delay,
            color="#0072B2",
            alpha=1.0,
            width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
            zorder=2,
            label=self.legend.labels[1],
        )
        reference = self.ax.lines[-1]
        errors = self.data.standard_error
        displayed = (
            np.where(np.isfinite(errors) & (errors >= 0), errors, np.nan)
            if self.show_uncertainty and np.any(np.isfinite(errors))
            else None
        )
        measured = self.draw_measurement(
            self.data.energies,
            self.data.mean_delay,
            displayed,
            label=self.legend.labels[0],
        )
        self.legend.handles = (measured, reference)
        self._rendered_legend.handles = self.legend.handles
        self.finish_plot(path)
