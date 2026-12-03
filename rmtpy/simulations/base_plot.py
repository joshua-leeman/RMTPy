import dataclasses
import logging
import math
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import ClassVar, cast, override

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .._plotting import _pad_ylim, _set_tick_aligned_ylim
from ..compounds import CompoundEnsemble
from ..conversion import RMT_CONVERTER
from ..ensembles import ManyBodyEnsemble
from ..naming import format_fixed_decimal
from ..serialization import unwrap_json_value
from ..universal import wigner_surmise
from .base_data import Data
from .base_simulation import SimulationManifest
from .histograms import CoefficientsHistogram, Histogram
from .plot_axes import (
    ConfigurableAxes,
    PlotAxes,
    SpacingHistogramAxes,
    _axis_limits,
    configure_coefficient_histogram_axes,
    latex_tick_labels,
)
from .plot_legend import PlotLegend
from .spacing_references import (
    SPACING_REFERENCE_LABELS,
    SPACING_REFERENCES,
    spacing_legend_handles,
)

UNFOLDING_LABELS_BY_TYPE: dict[str, str] = {"variate": "Var", "weight": "Wgt"}

ENSEMBLE_AVERAGED_CURVE_WIDTH: float = 1.4
MONTE_CARLO_MARKER_SIZE: float = 3.0


def format_coupling_label(compound: CompoundEnsemble, /) -> str:
    alpha = compound.coupling_alpha
    if alpha == -math.inf:
        return r"$\alpha = -\infty$"

    return f"$\\alpha = {{{format_fixed_decimal(alpha)}}}$"


def _configure_matplotlib() -> None:
    matplotlib.rcParams["axes.axisbelow"] = False
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = "Latin Modern Roman"
    try:
        matplotlib.rcParams["text.usetex"] = True
        matplotlib.rcParams["text.latex.preamble"] = "\n".join(
            [
                r"\usepackage{amsmath}",
                r"\usepackage{amssymb}",
                r"\newcommand{\diff}{\mathrm{d}}",
            ],
        )
    except (KeyError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Could not configure LaTeX rendering for Matplotlib: %s", exc
        )


def _plot_configuration(value: object) -> object:
    if not isinstance(value, dict):
        return value
    else:
        value = cast(dict[object, object], value)

    mapping = {key: _plot_configuration(item) for key, item in value.items()}
    parameters = mapping.get("parameters")
    if (
        set(mapping) == {"type", "parameters"}
        and isinstance(parameters, dict)
        and ("seed" in parameters)
    ):
        parameters["seed"] = 0

    return mapping


@dataclasses.dataclass(kw_only=True, eq=False)
class Plot[PlotData: Data = Data](ABC):
    data: PlotData
    context: SimulationManifest = dataclasses.field(repr=False)

    fig: Figure = dataclasses.field(init=False, repr=False)
    ax: Axes = dataclasses.field(init=False, repr=False)

    xlim: tuple[float, ...] = ()
    ylim: tuple[float, ...] = ()

    axes: PlotAxes = dataclasses.field(default_factory=PlotAxes)

    legend: PlotLegend = dataclasses.field(default_factory=PlotLegend)

    dpi: int = 300

    overwrite: bool = False
    show_uncertainty: bool = True
    uncertainty_band_alpha: float = 0.18

    _derived_attributes_are_set: bool = dataclasses.field(
        default=False,
        init=False,
        repr=False,
    )
    _rendered_legend: PlotLegend = dataclasses.field(
        default_factory=PlotLegend,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.uncertainty_band_alpha <= 1.0:
            raise ValueError("Uncertainty band opacity must lie between zero and one.")

        _configure_matplotlib()

    @cached_property
    def _custom_ylim(self) -> bool:
        default_ylim = next(
            field.default for field in dataclasses.fields(self) if field.name == "ylim"
        )
        return self.ylim != default_ylim

    @cached_property
    def compound(self) -> CompoundEnsemble:
        return self.store_manifest_arg("compound", CompoundEnsemble)

    @cached_property
    def ensemble(self) -> ManyBodyEnsemble:
        parameters = cast(dict[str, object], self.context.configuration["parameters"])
        if "ensemble" in parameters:
            return self.store_manifest_arg("ensemble", ManyBodyEnsemble)

        return self.compound.ensemble

    @property
    def _nonnegative_ordinate(self) -> bool:
        return isinstance(self.data, Histogram)

    @property
    def _needs_ylim_padding(self) -> bool:
        return not self._custom_ylim

    @property
    def file_name(self) -> str:
        return self.data.file_name.removesuffix("_data") + "_plot"

    @property
    def unfolding_label(self) -> str:
        label = UNFOLDING_LABELS_BY_TYPE[self.data.unfolding]
        degree = self.data.polynomial_degree
        if degree is not None:
            label += f"({degree})"

        return f"{label}-unfolded"

    @abstractmethod
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        pass

    def build_figure(self) -> None:
        _ = self._custom_ylim
        self._rendered_legend = dataclasses.replace(self.legend)
        self.fig, self.ax = plt.subplots()

    def monte_carlo_label(self, label: str = "simulation") -> str:
        if label not in ("simulation", "Monte Carlo"):
            return label

        return "MC"

    def simulation_statement(self, *, coupling_sweep: bool = False) -> str:
        parameters = cast(dict[str, object], self.context.configuration["parameters"])
        if "compound" in parameters:
            expression = self.compound.format_latex(coupling_sweep=coupling_sweep)
            return rf"$S \sim {expression.strip('$')}$"
        return rf"$H \sim {self.ensemble.to_latex.strip('$')}$"

    def simulation_title(self, title: str, *, coupling_sweep: bool = False) -> str:
        return f"{title}: {self.simulation_statement(coupling_sweep=coupling_sweep)}"

    def draw_measurement(
        self,
        coordinates: np.ndarray,
        values: np.ndarray,
        errors: np.ndarray | None,
        *,
        label: str,
        zorder: float = 3,
        axis: Axes | None = None,
    ) -> ErrorbarContainer:
        target_axis = self.ax if axis is None else axis
        return target_axis.errorbar(
            coordinates,
            values,
            yerr=errors,
            fmt="o",
            linestyle="none",
            color="black",
            markersize=MONTE_CARLO_MARKER_SIZE,
            capsize=3,
            elinewidth=1,
            zorder=zorder,
            label=label,
        )

    def draw_histogram(
        self,
        *,
        color: str,
        alpha: float,
        zorder: int,
        weights: np.ndarray | None = None,
    ) -> None:
        if not isinstance(self.data, Histogram):
            raise ValueError("Data must be a `Histogram` instance")

        histogram = cast(Callable[..., object], self.ax.hist)
        _ = histogram(
            self.data.bins[:-1],
            bins=self.data.bins.tolist(),
            weights=self.data.histogram if weights is None else weights,
            color=color,
            alpha=alpha,
            zorder=zorder,
        )

    def draw_curve(
        self,
        coordinates: np.ndarray[tuple[int], np.dtype[np.floating]],
        values: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        color: str,
        alpha: float,
        width: float,
        zorder: int,
        label: str,
        style: str = "solid",
        axis: Axes | None = None,
    ) -> None:
        target_axis = self.ax if axis is None else axis
        draw_line = cast(Callable[..., object], target_axis.plot)
        _ = draw_line(
            coordinates,
            values,
            color=color,
            alpha=alpha,
            linewidth=width,
            zorder=zorder,
            label=label,
            linestyle=style,
        )

    def draw_uncertainty_band(
        self,
        coordinates: np.ndarray[tuple[int], np.dtype[np.floating]],
        values: np.ndarray[tuple[int], np.dtype[np.floating]],
        standard_error: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        color: str,
        zorder: int,
        axis: Axes | None = None,
        legend_index: int | None = None,
        legend_line: Line2D | None = None,
        legend_label: str | None = None,
        legend: PlotLegend | None = None,
    ) -> None:
        if not self.show_uncertainty or self.uncertainty_band_alpha == 0:
            return

        target_axis = self.ax if axis is None else axis
        lower_bound = values - standard_error
        upper_bound = values + standard_error

        valid = (
            np.isfinite(coordinates) & np.isfinite(lower_bound) & np.isfinite(upper_bound)
        )
        if target_axis.get_yscale() == "log":
            valid &= (lower_bound > 0) & (upper_bound > 0)
        if target_axis.get_xscale() == "log":
            valid &= coordinates > 0

        connected_segments = valid[:-1] & valid[1:]
        if not np.any(
            connected_segments & ((standard_error[:-1] > 0) | (standard_error[1:] > 0)),
        ):
            return

        fill_between = cast(Callable[..., object], target_axis.fill_between)
        _ = fill_between(
            coordinates,
            np.where(valid, lower_bound, np.nan),
            np.where(valid, upper_bound, np.nan),
            where=valid,
            interpolate=False,
            color=color,
            alpha=self.uncertainty_band_alpha,
            zorder=zorder - 0.5,
        )

        if (
            legend_index is not None
            and legend_line is not None
            and (legend_label is not None)
        ):
            target_legend = self._rendered_legend if legend is None else legend
            target_legend.combine_uncertainty(
                legend_index,
                (
                    Patch(
                        facecolor=color,
                        edgecolor="none",
                        alpha=self.uncertainty_band_alpha,
                    ),
                    legend_line,
                ),
                legend_label,
            )

    def scale_limits_and_ticks(
        self,
        *,
        x: Callable[[float], float] | None = None,
        y: Callable[[float], float] | None = None,
        x_label_scale: float | None = None,
    ) -> None:
        if x is not None:
            if self.xlim:
                self.xlim = (x(self.xlim[0]), x(self.xlim[1]))
            self.axes.xticks = tuple(x(value) for value in self.axes.xticks)
            self.axes.xticks_minor = tuple(x(value) for value in self.axes.xticks_minor)
        if x_label_scale is not None:
            self.axes.xtick_labels = latex_tick_labels(
                tuple(value / x_label_scale for value in self.axes.xticks),
                show_positive_sign=False,
                min_decimal_places=1,
            )
        if y is not None:
            if self.ylim:
                self.ylim = (y(self.ylim[0]), y(self.ylim[1]))
            self.axes.yticks = tuple(y(value) for value in self.axes.yticks)
            self.axes.yticks_minor = tuple(y(value) for value in self.axes.yticks_minor)

    def finish_plot(self, path: str | Path) -> None:
        if not hasattr(self, "fig") or not hasattr(self, "ax"):
            raise AttributeError("Figure and axis not yet created.")

        try:
            if self.xlim:
                _ = self.ax.set_xlim(_axis_limits(self.xlim))
            if self.ylim:
                _ = self.ax.set_ylim(_axis_limits(self.ylim))
            elif self.ax.get_autoscaley_on():
                _set_tick_aligned_ylim(self.ax, nonnegative=self._nonnegative_ordinate)

            self.axes.configure(axes=cast(ConfigurableAxes, cast(object, self.ax)))
            if self._needs_ylim_padding:
                _pad_ylim(self.ax, nonnegative=self._nonnegative_ordinate)
            self._rendered_legend.configure(ax=self.ax)

            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            destination = path / f"{self.file_name}.png"
            if destination.exists() and not self.overwrite:
                raise FileExistsError(f"Plot already exists: {destination}")

            temporary = path / f".{self.file_name}.{uuid.uuid4().hex}.partial.png"
            try:
                save_figure = cast(Callable[..., None], self.fig.savefig)
                save_figure(temporary, format="png", dpi=self.dpi, bbox_inches="tight")

                with open(temporary, "rb") as file:
                    os.fsync(file.fileno())

                if self.overwrite:
                    os.replace(temporary, destination)
                else:
                    os.link(temporary, destination)

                descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                temporary.unlink(missing_ok=True)
        finally:
            figure = cast(object, self.fig)
            if isinstance(figure, Figure):
                plt.close(figure)

    def store_manifest_arg[T](self, key: str, cls: type[T]) -> T:
        parameters = self.context.configuration["parameters"]
        if not isinstance(parameters, dict):
            raise ValueError("Simulation configuration parameters are malformed.")

        try:
            value = parameters[key]
        except KeyError as exc:
            raise ValueError(f"Simulation parameter not found: {key}.") from exc

        value = unwrap_json_value(value)
        if isinstance(value, cls):
            value = cast(object, RMT_CONVERTER.unstructure(value))
        return RMT_CONVERTER.structure(_plot_configuration(value), cls)

    def draw_spacing_references(
        self,
        spacings: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        width: float,
        alpha: float,
        zorder: int,
        mean_spacing: float = 1.0,
    ) -> None:
        for label, dyson_index, color, style in SPACING_REFERENCES:
            values = (
                wigner_surmise(spacings / mean_spacing, dyson_index=dyson_index)
                / mean_spacing
            )
            self.draw_curve(
                spacings,
                values,
                color=color,
                style=style,
                width=width,
                alpha=alpha,
                zorder=zorder,
                label=label,
            )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class CoefficientsHistogramPlot[PlotData: CoefficientsHistogram](Plot[PlotData], ABC):
    axes: PlotAxes = dataclasses.field(default_factory=PlotAxes)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "RoyalBlue"
    histogram_legend: str = "simulation"

    @property
    @abstractmethod
    def _histogram_title(self) -> str:
        raise NotImplementedError

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        legend_labels = (self.monte_carlo_label(self.histogram_legend),)
        legend_handles = (Patch(color=self.histogram_color, alpha=self.histogram_alpha),)

        coefficient_degree = self.data.degree
        self.axes.xlabel = f"$c_{{{coefficient_degree}}}$"
        self.axes.ylabel = rf"$\widehat{{f}}_{{C_{{{coefficient_degree}}}}}$"
        horizontal_limits, vertical_limits = configure_coefficient_histogram_axes(
            self.data,
            self.axes,
        )
        self.xlim: tuple[float, ...] = horizontal_limits
        self.ylim: tuple[float, ...] = self.ylim or vertical_limits

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )

        self.axes.title = self.simulation_title(self._histogram_title)

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        if not self._derived_attributes_are_set:
            self.set_derived_attributes()

        self.build_figure()

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        self.finish_plot(path=path)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class SpacingHistogramPlot[PlotData: Histogram](Plot[PlotData], ABC):
    _histogram_title: ClassVar[str] = "NNS PDF"

    axes: PlotAxes = dataclasses.field(default_factory=SpacingHistogramAxes)
    num_points: int = 1000

    xlim: tuple[float, float] = (0.0, 2.5)
    ylim: tuple[float, float] = (0.0, 1.5)

    histogram_zorder: int = 1
    histogram_alpha: float = 0.5
    histogram_color: str = "Orange"
    histogram_legend: str = "simulation"

    surmise_zorder: int = 2
    surmise_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    surmise_alpha: float = 1.0

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        legend_labels = (
            self.monte_carlo_label(self.histogram_legend),
            *SPACING_REFERENCE_LABELS,
        )
        legend_handles = spacing_legend_handles(
            histogram_color=self.histogram_color,
            histogram_alpha=self.histogram_alpha,
            width=self.surmise_width,
            alpha=self.surmise_alpha,
        )

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.95),
        )

        self.axes.title = self.simulation_title(self._histogram_title)
        mean_spacing = self._mean_spacing

        self.scale_limits_and_ticks(
            x=lambda value: value * mean_spacing,
            y=lambda value: value / mean_spacing,
        )

        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"

        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()

        self.build_figure()

        self.draw_histogram(
            color=self.histogram_color,
            alpha=self.histogram_alpha,
            zorder=self.histogram_zorder,
        )

        spacings = np.linspace(*self.xlim, self.num_points)
        mean_spacing = self._mean_spacing
        self.draw_spacing_references(
            spacings,
            mean_spacing=mean_spacing,
            width=self.surmise_width,
            alpha=self.surmise_alpha,
            zorder=self.surmise_zorder,
        )

        self.finish_plot(path=path)

    @property
    @abstractmethod
    def _mean_spacing(self) -> float:
        raise NotImplementedError
