import dataclasses
import math
from pathlib import Path
from typing import ClassVar, override

from matplotlib.lines import Line2D

from ....naming import format_number
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import (
    ConfigurableAxes,
    LogDimensionTimeAxes,
    LogDimensionUnfoldedTimeAxes,
    PlotAxes,
    configure_form_factor_axes,
    configure_form_factor_minor_ticks,
)
from ...plot_legend import PlotLegend
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from .form_factors_data import FormFactorsData

FORM_FACTOR_COLOR: str = "#0072B2"


CONNECTED_FORM_FACTOR_COLOR: str = "#D54300"


SINGLE_REALIZATION_FORM_FACTOR_COLOR: str = "#009E73"


SINGLE_REALIZATION_CURVE_WIDTH: float = 0.5


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class FormFactorsAxes(LogDimensionTimeAxes):
    ylabel: str = r"$\log_D K$"
    yticks: tuple[float, ...] = (-2.0, -1.0, 0.0)
    ytick_labels: tuple[str, ...] = ("$-2.0$", "$-1.0$", "$0.0$")

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        configure_form_factor_minor_ticks(axes)


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedFormFactorsAxes(LogDimensionUnfoldedTimeAxes):
    ylabel: str = r"$\log_D K$"
    yticks: tuple[float, ...] = (-2, -1, 0)
    ytick_labels: tuple[str, ...] = ("$-2.0$", "$-1.0$", "$0.0$")

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        configure_form_factor_minor_ticks(axes)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class FormFactorsPlot(Plot[FormFactorsData]):
    _title_prefix: ClassVar[str] = "Form Factors"

    axes: PlotAxes = dataclasses.field(
        default_factory=FormFactorsAxes,
    )
    num_points: int = 1000

    xlim: tuple[float, float] = LOG_D_TIME_SUPPORT
    ylim: tuple[float, float] = (-2.2, 0.2)

    sff_zorder: int = 2
    sff_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    sff_alpha: float = 1.0
    sff_color: str = FORM_FACTOR_COLOR
    sff_legend: str = "$K(t)$"

    csff_zorder: int = 2
    csff_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    csff_alpha: float = 1.0
    csff_color: str = CONNECTED_FORM_FACTOR_COLOR
    csff_legend: str = r"$K_{\mathrm{conn}}(t)$"

    single_sff_zorder: int = 1
    single_sff_width: float = SINGLE_REALIZATION_CURVE_WIDTH
    single_sff_alpha: float = 1.0
    single_sff_color: str = SINGLE_REALIZATION_FORM_FACTOR_COLOR
    single_sff_legend: str = "single realization"

    @property
    @override
    def unfolding_label(self) -> str:
        label = super().unfolding_label
        width = self.data.gaussian_window_width_fraction
        if width is not None:
            label = (
                label.removesuffix("-unfolded")
                + f"-$\\mathcal{{N}}({format_number(width)}D)$-unfolded"
            )

        return label

    @property
    def _title(self) -> str:
        title = self._title_prefix

        if self.data.unfolding == "raw":
            return title

        return f"{self.unfolding_label} {title}"

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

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

        single_handle = Line2D(
            [0],
            [0],
            color=self.single_sff_color,
            alpha=self.single_sff_alpha,
            linewidth=self.single_sff_width,
        )
        handles.append(single_handle)
        labels.append(self.single_sff_legend)

        self.legend: PlotLegend = PlotLegend(
            handles=tuple(handles),
            labels=tuple(labels),
            loc="upper right",
            bbox=(0.94, 0.98),
        )

        self.axes.title = self.simulation_title(self._title)

        self.scale_limits_and_ticks(
            x=lambda value: math.pow(self.ensemble.dimension, value) * self.data.scale,
            y=lambda value: math.pow(self.ensemble.dimension, value),
        )

        self._derived_attributes_are_set: bool = True

    def draw_curves(self) -> None:
        self.draw_curve(
            self.data.times,
            self.data.form_factor,
            axis=self.ax,
            color=self.sff_color,
            alpha=self.sff_alpha,
            width=self.sff_width,
            zorder=self.sff_zorder,
            label=self.sff_legend,
        )
        self.draw_uncertainty_band(
            self.data.times,
            self.data.form_factor,
            self.data.form_factor_standard_error,
            axis=self.ax,
            color=self.sff_color,
            zorder=self.sff_zorder,
            legend_index=0,
            legend_line=self.ax.lines[-1],
            legend_label=self.legend.labels[0],
        )

        self.draw_curve(
            self.data.times,
            self.data.connected_form_factor,
            axis=self.ax,
            color=self.csff_color,
            alpha=self.csff_alpha,
            width=self.csff_width,
            zorder=self.csff_zorder,
            label=self.csff_legend,
        )
        self.draw_uncertainty_band(
            self.data.times,
            self.data.connected_form_factor,
            self.data.connected_form_factor_standard_error,
            axis=self.ax,
            color=self.csff_color,
            zorder=self.csff_zorder,
            legend_index=1,
            legend_line=self.ax.lines[-1],
            legend_label=self.legend.labels[1],
        )

        self.draw_curve(
            self.data.times,
            self.data.single_realiz_form_factor,
            axis=self.ax,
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
        self.draw_curves()

        self.finish_plot(path)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedFormFactorsPlot(FormFactorsPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedFormFactorsAxes)

    xlim: tuple[float, float] = LOG_D_UNFOLDED_TIME_SUPPORT

    sff_legend: str = r"$K(\tau)$"

    csff_legend: str = r"$K_{\mathrm{conn}}(\tau)$"

    single_sff_legend: str = "single realization"
