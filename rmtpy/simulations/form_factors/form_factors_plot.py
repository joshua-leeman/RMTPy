import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from ..base_data import Data
from ..base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ..plot_axes import (
    ConfigurableAxes,
    LogDimensionTimeAxes,
    LogDimensionUnfoldedTimeAxes,
    PlotAxes,
    configure_form_factor_axes,
    configure_form_factor_minor_ticks,
)
from ..plot_legend import PlotLegend, curve_with_error_label
from ..time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from .form_factors_data import FormFactorsData

FORM_FACTOR_COLOR: str = "#0072B2"


CONNECTED_FORM_FACTOR_COLOR: str = "#D54300"


SINGLE_REALIZATION_FORM_FACTOR_COLOR: str = "#009E73"


SINGLE_REALIZATION_CURVE_WIDTH: float = 0.5


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class FormFactorsAxes(LogDimensionTimeAxes):
    yticks: tuple[float, ...] = (-2, -1, 0)
    ytick_labels: tuple[str, ...] = ("$D^{-2}$", "$D^{-1}$", "$1$")

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        configure_form_factor_minor_ticks(axes)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedFormFactorsAxes(LogDimensionUnfoldedTimeAxes):
    yticks: tuple[float, ...] = (-2, -1, 0)
    ytick_labels: tuple[str, ...] = ("$D^{-2}$", "$D^{-1}$", "$1$")

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        configure_form_factor_minor_ticks(axes)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class FormFactorsPlot(Plot[FormFactorsData]):
    _title_prefix: ClassVar[str] = "Form Factors"

    axes: PlotAxes = dataclasses.field(default_factory=FormFactorsAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = LOG_D_TIME_SUPPORT
    ylim: tuple[float, float] = (-2.2, 0.2)

    sff_zorder: int = 2
    sff_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    sff_alpha: float = 1.0
    sff_color: str = FORM_FACTOR_COLOR
    sff_legend: str = "$K(u)$"

    csff_zorder: int = 2
    csff_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    csff_alpha: float = 1.0
    csff_color: str = CONNECTED_FORM_FACTOR_COLOR
    csff_legend: str = r"$K_{\text{\tiny c}}(u)$"

    single_sff_zorder: int = 1
    single_sff_width: float = SINGLE_REALIZATION_CURVE_WIDTH
    single_sff_alpha: float = 1.0
    single_sff_color: str = SINGLE_REALIZATION_FORM_FACTOR_COLOR
    single_sff_legend: str = "$K^{(1)}(u)$"

    universal_sff_zorder: int = 2
    universal_sff_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    universal_sff_alpha: float = 1.0
    universal_sff_color: str = "Black"
    universal_sff_style: str = "dotted"
    universal_sff_legend: str = "universal"

    @property
    @override
    def unfolding_label(self) -> str:
        label = super().unfolding_label
        width = self.data.gaussian_window_width_fraction
        if width is not None:
            label = (
                label.removesuffix("-unfolded")
                + f"-$\\mathcal{{N}}({width:g}D)$-unfolded"
            )

        return label

    @property
    def _title(self) -> str:
        title = self._title_prefix + ": " + self.ensemble.to_latex

        if self.data.unfolding == "raw":
            return title

        return f"{self.unfolding_label} {title}"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return

        if (
            self.data.unfolding != "raw"
            and self.ensemble.universality_class is not None
            and self.universal_sff_legend == "universal"
        ):
            self.universal_sff_legend = (
                rf"$K^{{\text{{\tiny {self.ensemble.universality_class}}}}}"
                + r"_{\text{\tiny c}}(\upsilon)$"
            )

        sff_handle = Line2D(
            [0],
            [0],
            color=self.sff_color,
            alpha=self.sff_alpha,
            linewidth=self.sff_width,
        )
        csff_handle = Line2D(
            [0],
            [0],
            color=self.csff_color,
            alpha=self.csff_alpha,
            linewidth=self.csff_width,
        )
        handles = [sff_handle, csff_handle]
        labels = [self.sff_legend, self.csff_legend]

        if self.data.unfolding != "raw":
            universal_handle = Line2D(
                [0],
                [0],
                color=self.universal_sff_color,
                alpha=self.universal_sff_alpha,
                linewidth=self.universal_sff_width,
            )
            handles.append(universal_handle)
            labels.append(self.universal_sff_legend)

        single_handle = Line2D(
            [0],
            [0],
            color=self.single_sff_color,
            alpha=self.single_sff_alpha,
            linewidth=self.single_sff_width,
        )
        handles.append(single_handle)
        labels.append(self.single_sff_legend)

        if self.data.unfolding != "raw":
            set_linestyle = cast(Callable[..., object], handles[2].set_linestyle)
            _ = set_linestyle(self.universal_sff_style)

        self.legend: PlotLegend = PlotLegend(
            handles=tuple(handles),
            labels=tuple(labels),
            loc="upper right",
            bbox=(0.94, 0.95),
        )

        self.axes.title = self._title

        self.scale_limits_and_ticks(
            x=lambda value: math.pow(self.ensemble.dimension, value) * self.data.scale,
            y=lambda value: math.pow(self.ensemble.dimension, value),
        )

        self._derived_attributes_are_set: bool = True

    def draw_curves(
        self,
        plot: Plot[Data],
        /,
        *,
        axis: Axes | None = None,
        legend_offset: int = 0,
        include_single: bool = True,
    ) -> None:
        target_axis = plot.ax if axis is None else axis
        time_symbol = "u" if self.data.unfolding == "raw" else r"\upsilon"

        plot.draw_curve(
            self.data.times,
            self.data.form_factor,
            axis=target_axis,
            color=self.sff_color,
            alpha=self.sff_alpha,
            width=self.sff_width,
            zorder=self.sff_zorder,
            label=self.sff_legend,
        )
        plot.draw_uncertainty_band(
            self.data.times,
            self.data.form_factor,
            self.data.form_factor_standard_error,
            axis=target_axis,
            color=self.sff_color,
            zorder=self.sff_zorder,
            legend_index=legend_offset,
            legend_line=target_axis.lines[-1],
            legend_label=curve_with_error_label(
                plot.legend.labels[legend_offset],
                rf"\delta_{{K}}({time_symbol})",
            ),
        )

        plot.draw_curve(
            self.data.times,
            self.data.connected_form_factor,
            axis=target_axis,
            color=self.csff_color,
            alpha=self.csff_alpha,
            width=self.csff_width,
            zorder=self.csff_zorder,
            label=self.csff_legend,
        )
        connected_symbol = r"K_{\text{\tiny c}}"
        plot.draw_uncertainty_band(
            self.data.times,
            self.data.connected_form_factor,
            self.data.connected_form_factor_standard_error,
            axis=target_axis,
            color=self.csff_color,
            zorder=self.csff_zorder,
            legend_index=legend_offset + 1,
            legend_line=target_axis.lines[-1],
            legend_label=curve_with_error_label(
                plot.legend.labels[legend_offset + 1],
                rf"\delta_{{{connected_symbol}}}({time_symbol})",
            ),
        )

        if self.data.unfolding != "raw":
            universal_sff = cast(
                np.ndarray[tuple[int], np.dtype[np.floating]],
                self.ensemble.universal_connected_bulk_sff(
                    self.data.times,
                    gaussian_window_width=self.data.gaussian_window_width,
                ),
            )
            plot.draw_curve(
                self.data.times,
                universal_sff,
                axis=target_axis,
                color=self.universal_sff_color,
                alpha=self.universal_sff_alpha,
                width=self.universal_sff_width,
                zorder=self.universal_sff_zorder,
                label=self.universal_sff_legend,
                style=self.universal_sff_style,
            )

        if include_single:
            plot.draw_curve(
                self.data.times,
                self.data.single_realiz_form_factor,
                axis=target_axis,
                color=self.single_sff_color,
                alpha=self.single_sff_alpha,
                width=self.single_sff_width,
                zorder=self.single_sff_zorder,
                label=self.single_sff_legend,
            )

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        configure_form_factor_axes(
            self.ax,
            dimension=self.ensemble.dimension,
            x_tick_count=len(self.axes.xticks),
            y_tick_count=len(self.axes.yticks),
        )
        self.draw_curves(cast(Plot[Data], self))

        self.finish_plot(path)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedFormFactorsPlot(FormFactorsPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedFormFactorsAxes)

    xlim: tuple[float, float] = LOG_D_UNFOLDED_TIME_SUPPORT

    sff_legend: str = r"$K(\upsilon)$"

    csff_legend: str = r"$K_{\text{\tiny c}}(\upsilon)$"

    single_sff_legend: str = r"$K^{(1)}(\upsilon)$"
