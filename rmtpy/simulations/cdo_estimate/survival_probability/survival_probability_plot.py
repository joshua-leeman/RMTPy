import dataclasses
from pathlib import Path
from typing import override

import numpy as np
from matplotlib.lines import Line2D

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from ..cdo_estimate import CDOEstimateData
from ..cdo_estimate_plot_axes import (
    CDOAxes,
    configure_scales,
    configure_survival_y_axis,
    configure_time_axes,
)

SURVIVAL_COLOR: str = "#0072B2"


@dataclasses.dataclass(kw_only=True, eq=False)
class SurvivalProbabilityPlot(Plot[CDOEstimateData]):
    axes: PlotAxes = dataclasses.field(default_factory=CDOAxes)

    @property
    @override
    def file_name(self) -> str:
        return (
            self.data.file_name.replace("cdo_estimate", "mean_survival_probability", 1)
            + "_plot"
        )

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return
        default_xlim = configure_time_axes(self.axes, self.data)
        if not self.xlim:
            self.xlim = default_xlim
        self.axes.ylabel = r"$\overline{|\langle k|e^{-iHt}|k\rangle|^2}$"
        self.axes.title = self.simulation_title("Mean Survival Probability")
        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"
        self.legend: PlotLegend = PlotLegend(
            handles=(
                Line2D(
                    [0],
                    [0],
                    color=SURVIVAL_COLOR,
                    linewidth=ENSEMBLE_AVERAGED_CURVE_WIDTH,
                ),
            ),
            labels=(self.monte_carlo_label(),),
            loc="upper right",
            bbox=(0.98, 0.95),
        )
        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.build_figure()
        configure_scales(
            self.ax,
            dimension=self.data.dimension,
            y_log_base=self.data.dimension,
        )
        values = self.data.survival_probability
        self.draw_curve(
            self.data.times,
            np.where(np.isfinite(values) & (values > 0), values, np.nan),
            color=SURVIVAL_COLOR,
            alpha=1.0,
            width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
            zorder=2,
            label=self.legend.labels[0],
        )
        self.draw_uncertainty_band(
            self.data.times,
            values,
            self.data.survival_probability_standard_error,
            color=SURVIVAL_COLOR,
            zorder=2,
            legend_index=0,
            legend_line=self.ax.lines[-1],
            legend_label=self.legend.labels[0],
        )
        beta = self.ensemble.dyson_index
        if beta in (1, 2):
            dimension = self.data.dimension
            plateau = 3 / (dimension + 2) if beta == 1 else 2 / (dimension + 1)
            label = r"Theory: $3/(D+2)$" if beta == 1 else r"Theory: $2/(D+1)$"
            reference = self.ax.axhline(
                plateau, color="black", linestyle="dashed", linewidth=1, label=label
            )
            self._rendered_legend.handles += (reference,)
            self._rendered_legend.labels += (label,)
        configure_survival_y_axis(
            self.ax, self.axes, dimension=self.data.dimension, limits=self.ylim
        )
        self.finish_plot(path)
