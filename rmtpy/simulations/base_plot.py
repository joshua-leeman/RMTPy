import dataclasses
import logging
import math
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Literal, Protocol, cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator

from ..compounds import CompoundEnsemble
from ..conversion import RMT_CONVERTER, unwrap_json_value
from ..ensembles import ManyBodyEnsemble
from ..universal import wigner_surmise
from .base_data import Data
from .base_simulation import SimulationManifest
from .histograms import Histogram

type LegendAlignment = Literal["left", "center", "right"]
type LegendHandle = Artist | tuple[Artist, ...]
type LegendLocation = Literal[
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
]

type SpacingReference = tuple[
    str, int, str, Literal["solid", "dashed", "dashdot", "dotted"]
]

UNFOLDING_LABELS_BY_TYPE: dict[str, str] = {"variate": "Var", "weight": "Wgt"}

ENSEMBLE_AVERAGED_CURVE_WIDTH: float = 1.4
SINGLE_REALIZATION_CURVE_WIDTH: float = 0.5

FORM_FACTOR_COLOR: str = "#0072B2"
CONNECTED_FORM_FACTOR_COLOR: str = "#D54300"
SINGLE_REALIZATION_FORM_FACTOR_COLOR: str = "#009E73"

SPACING_REFERENCES: tuple[SpacingReference, ...] = (
    ("GOE", 1, "#0072B2", "solid"),
    ("GUE", 2, "#009E73", "dashed"),
    ("GSE", 4, "#CC79A7", "dashdot"),
    ("Poisson", 0, "#000000", "dotted"),
)
SPACING_REFERENCE_LABELS: tuple[str, ...] = tuple(
    label for label, _, _, _ in SPACING_REFERENCES
)

MAJOR_TICK_STEPS: tuple[float, ...] = (1.0, 2.0, 2.5, 5.0, 10.0)


class Spine(Protocol):
    def set_linewidth(self, width: float) -> object: ...


class ConfigurableAxes(Protocol):
    @property
    def spines(self) -> Mapping[str, Spine]: ...

    def get_xscale(self) -> str: ...

    def get_yscale(self) -> str: ...

    def set_title(self, title: str, *, fontsize: float = ...) -> object: ...

    def set_xlabel(self, xlabel: str, *, fontsize: float = ...) -> object: ...

    def set_ylabel(
        self,
        ylabel: str,
        *,
        fontsize: float = ...,
        rotation: float = ...,
        labelpad: float = ...,
    ) -> object: ...

    def set_xticks(self, ticks: Sequence[float], *, minor: bool = False) -> object: ...

    def set_yticks(self, ticks: Sequence[float], *, minor: bool = False) -> object: ...

    def set_xticklabels(
        self,
        labels: Sequence[str],
        *,
        fontsize: float = ...,
    ) -> object: ...

    def set_yticklabels(
        self,
        labels: Sequence[str],
        *,
        fontsize: float = ...,
    ) -> object: ...

    def tick_params(
        self,
        axis: Literal["x", "y", "both"] = "both",
        *,
        which: Literal["major", "minor", "both"] = "major",
        direction: Literal["in", "out", "inout"] = "in",
        top: bool = True,
        bottom: bool = True,
        left: bool = True,
        right: bool = True,
        labelbottom: bool = True,
        labeltop: bool = True,
        labelleft: bool = True,
        labelright: bool = True,
        length: float = ...,
        labelsize: float = ...,
    ) -> object: ...


def nice_major_ticks(
    lower: float, upper: float, *, num_intervals: int = 5, symmetric: bool = False
) -> tuple[float, ...]:
    locator = MaxNLocator(
        nbins=num_intervals,
        steps=MAJOR_TICK_STEPS,
        min_n_ticks=3,
        symmetric=symmetric,
    )

    return tuple(float(value) for value in locator.tick_values(lower, upper))


def major_tick_step(major_ticks: tuple[float, ...]) -> float:
    nn_major_ticks = zip(major_ticks, major_ticks[1:], strict=False)
    tick_steps = [right - left for left, right in nn_major_ticks if right > left]

    return min(tick_steps)


def minor_ticks(major_ticks: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(
        0.5 * (major_ticks[index] + major_ticks[index + 1])
        for index in range(len(major_ticks) - 1)
    )


def latex_tick_labels(
    major_ticks: tuple[float, ...],
    *,
    show_positive_sign: bool,
    min_decimal_places: int = 0,
) -> tuple[str, ...]:
    decimal_places = 0
    if len(major_ticks) > 1:
        step = major_tick_step(major_ticks)
    else:
        step = abs(major_ticks[0]) if major_ticks else 1.0

    if step > 0.0:
        decimal_places = max(0, -math.floor(math.log10(step)))
        scaled_step = step * math.pow(10.0, decimal_places)
        if not math.isclose(
            scaled_step, round(scaled_step), rel_tol=1e-09, abs_tol=1e-09
        ):
            decimal_places += 1

    decimal_places = max(decimal_places, min_decimal_places)
    while decimal_places < 6 and any(
        not math.isclose(
            tick * math.pow(10.0, decimal_places),
            round(tick * math.pow(10.0, decimal_places)),
            rel_tol=1e-09,
            abs_tol=1e-09,
        )
        for tick in major_ticks
    ):
        decimal_places += 1

    zero_tolerance = abs(step) * 1e-09
    labels: list[str] = []
    for tick in major_ticks:
        value = 0.0 if abs(tick) <= zero_tolerance else tick
        sign = "+" if show_positive_sign and value > 0.0 else ""
        labels.append(f"${sign}{value:.{decimal_places}f}$")

    return tuple(labels)


def configure_coefficient_histogram_axes(
    data: Histogram,
    axes: PlotAxes,
    /,
) -> tuple[tuple[float, float], tuple[float, float]]:
    total_count = int(np.sum(data.counts))

    if total_count:
        cumulative_counts = np.cumsum(data.counts)
        quantile_indices = np.searchsorted(
            cumulative_counts, np.multiply((0.01, 0.99), total_count), side="left"
        )
        lower_index, upper_index = cast(list[int], quantile_indices.tolist())
        lower = float(cast(np.floating, data.bins[lower_index]))
        upper = float(cast(np.floating, data.bins[upper_index + 1]))
    else:
        lower = float(cast(np.floating, data.bins[0]))
        upper = float(cast(np.floating, data.bins[-1]))

    occupied_extent = max(abs(lower), abs(upper))
    enclosing_ticks = nice_major_ticks(
        -occupied_extent, occupied_extent, num_intervals=4, symmetric=True
    )
    axes.xticks = enclosing_ticks
    horizontal_padding = 0.5 * major_tick_step(axes.xticks)
    xlim = (axes.xticks[0] - horizontal_padding, axes.xticks[-1] + horizontal_padding)
    axes.xticks_minor = minor_ticks(axes.xticks)
    axes.xtick_labels = latex_tick_labels(axes.xticks, show_positive_sign=True)

    histogram_peak = float(np.max(data.histogram, initial=0.0))
    padded_peak = histogram_peak * (1.0 + 0.05)
    y_tick_target = padded_peak if padded_peak > 0.0 else 1.0
    axes.yticks = nice_major_ticks(0.0, y_tick_target)
    ylim = (0.0, axes.yticks[-1])
    axes.yticks_minor = minor_ticks(axes.yticks)
    axes.ytick_labels = latex_tick_labels(
        axes.yticks, show_positive_sign=False, min_decimal_places=1
    )

    return (xlim, ylim)


def format_coupling_label(compound: CompoundEnsemble, /) -> str:
    mean_coupling_squared = float(np.mean(compound.couplings**2))
    coupling_exponent = math.log10(
        mean_coupling_squared / compound.ensemble.spectral_radius,
    )
    if abs(coupling_exponent) < 0.005:
        coupling_exponent = 0.0

    return f"$\\alpha = {{{coupling_exponent:.1f}}}$"


def configure_form_factor_axes(
    axes: Axes, /, *, dimension: int, x_tick_count: int, y_tick_count: int
) -> None:
    set_xscale = cast(Callable[..., object], axes.set_xscale)
    set_yscale = cast(Callable[..., object], axes.set_yscale)

    _ = set_xscale("log", base=dimension)
    _ = set_yscale("log", base=dimension)

    set_x_locator = cast(Callable[..., object], axes.xaxis.set_major_locator)
    set_y_locator = cast(Callable[..., object], axes.yaxis.set_major_locator)

    _ = set_x_locator(LogLocator(base=dimension, numticks=x_tick_count))
    _ = set_y_locator(LogLocator(base=dimension, numticks=y_tick_count))


def configure_form_factor_minor_ticks(axes: ConfigurableAxes, /) -> None:
    _ = axes.tick_params(
        axis="both", which="minor", bottom=False, top=False, left=False, right=False
    )


def spacing_legend_handles(
    *, histogram_color: str, histogram_alpha: float, width: float, alpha: float
) -> tuple[Patch | Line2D, ...]:
    histogram_handle = Patch(color=histogram_color, alpha=histogram_alpha)
    reference_handles = tuple(
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=style,
            linewidth=width,
            alpha=alpha,
            label=label,
        )
        for label, _, color, style in SPACING_REFERENCES
    )

    return (histogram_handle, *reference_handles)


def _configure_matplotlib() -> None:
    matplotlib.rcParams["axes.axisbelow"] = False
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = "Latin Modern Roman"
    try:
        matplotlib.rcParams["text.usetex"] = True
        matplotlib.rcParams["text.latex.preamble"] = "\n".join(
            [
                r"\usepackage{amsmath}",
                r"\newcommand{\ensavg}[1]{\langle\hspace{-0.7ex}\langle #1 \rangle\hspace{-0.7ex}\rangle}",
                r"\newcommand{\diff}{\mathrm{d}}",
            ],
        )
    except (KeyError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Could not configure LaTeX rendering for Matplotlib: %s",
            exc,
        )


def _axis_limits(limits: tuple[float, ...], /) -> tuple[float, float]:
    if len(limits) != 2:
        raise ValueError("`xlim` and `ylim` must contain exactly two values.")

    return (limits[0], limits[1])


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


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class PlotAxes:
    axes_width: float = 1.0
    title: str = ""

    xlabel: str = ""
    ylabel: str = ""
    ylabel_fontsize: int = 12
    xlabel_fontsize: int = 12

    xticks: tuple[float, ...] = ()
    yticks: tuple[float, ...] = ()
    xticks_minor: tuple[float, ...] = ()
    yticks_minor: tuple[float, ...] = ()

    tick_length: float = 6.0
    tick_fontsize: int = 10

    xtick_labels: tuple[str, ...] = ()
    ytick_labels: tuple[str, ...] = ()

    def configure(self, axes: ConfigurableAxes) -> None:
        for spine in axes.spines.values():
            _ = spine.set_linewidth(self.axes_width)

        is_log_log = axes.get_xscale() == axes.get_yscale() == "log"
        if self.title:
            _ = axes.set_title(self.title, fontsize=self.xlabel_fontsize)
        if self.xlabel:
            _ = axes.set_xlabel(self.xlabel, fontsize=self.xlabel_fontsize)
        if self.ylabel:
            _ = axes.set_ylabel(self.ylabel, fontsize=self.ylabel_fontsize)

        if self.xticks:
            _ = axes.set_xticks(self.xticks)
        if self.yticks:
            _ = axes.set_yticks(self.yticks)

        if self.xticks_minor:
            _ = axes.set_xticks(self.xticks_minor, minor=True)
        elif is_log_log and len(self.xticks) > 1:
            x_tick_pairs = zip(self.xticks, self.xticks[1:], strict=False)
            x_minor_ticks = tuple(
                math.sqrt(left_tick * right_tick)
                for left_tick, right_tick in x_tick_pairs
            )
            _ = axes.set_xticks(
                x_minor_ticks,
                minor=True,
            )

        if self.yticks_minor:
            _ = axes.set_yticks(self.yticks_minor, minor=True)
        elif is_log_log and len(self.yticks) > 1:
            y_tick_pairs = zip(self.yticks, self.yticks[1:], strict=False)
            y_minor_ticks = tuple(
                math.sqrt(left_tick * right_tick)
                for left_tick, right_tick in y_tick_pairs
            )
            _ = axes.set_yticks(
                y_minor_ticks,
                minor=True,
            )

        _ = axes.tick_params(
            direction="in",
            top=True,
            bottom=True,
            left=True,
            right=True,
            which="both",
            length=self.tick_length,
        )
        if is_log_log:
            _ = axes.tick_params(
                axis="both",
                which="minor",
                length=self.tick_length / 2,
                labelbottom=False,
                labeltop=False,
                labelleft=False,
                labelright=False,
            )
        if self.xtick_labels:
            _ = axes.set_xticklabels(self.xtick_labels, fontsize=self.tick_fontsize)
        else:
            _ = axes.tick_params(axis="x", labelsize=self.tick_fontsize)

        if self.ytick_labels:
            _ = axes.set_yticklabels(self.ytick_labels, fontsize=self.tick_fontsize)
        else:
            _ = axes.tick_params(axis="y", labelsize=self.tick_fontsize)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class LogDimensionTimeAxes(PlotAxes):
    xticks: tuple[float, ...] = (0.0, 0.5, 1.0)
    xlabel: str = "$u = t / t_0$"
    xtick_labels: tuple[str, ...] = (
        r"$N_\text{m}^{-1}$",
        r"$D^{1/2} N_\text{m}^{-1}$",
        r"$D N_\text{m}^{-1}$",
    )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class LogDimensionUnfoldedTimeAxes(PlotAxes):
    xticks: tuple[float, ...] = (-1.0, -0.5, 0.0)
    xlabel: str = r"$\upsilon = \tau / \tau_\text{\tiny H}$"
    xtick_labels: tuple[str, ...] = ("$D^{-1}$", "$D^{-1/2}$", "$1$")


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class PlotLegend:
    handles: tuple[LegendHandle, ...] = ()
    labels: tuple[str, ...] = ()
    fontsize: int = 10
    textalignment: LegendAlignment = "left"
    on_black_background: bool = False
    loc: LegendLocation = "best"
    bbox: tuple[float, ...] = ()
    frameon: bool = False

    def combine_uncertainty(
        self, index: int, handle: tuple[Artist, ...], label: str, /
    ) -> None:
        self.handles = (*self.handles[:index], handle, *self.handles[index + 1 :])
        self.labels = (*self.labels[:index], label, *self.labels[index + 1 :])

    def configure(self, ax: Axes) -> None:
        if self.handles and self.labels:
            configure_legend = cast(Callable[..., Legend], ax.legend)
            legend = configure_legend(
                handles=self.handles,
                labels=self.labels,
                loc=self.loc,
                bbox_to_anchor=self.bbox,
                frameon=self.frameon,
                fontsize=self.fontsize,
                alignment=self.textalignment,
                handler_map={tuple: HandlerTuple(ndivide=1)},
            )
            if self.on_black_background:
                for text in legend.get_texts():
                    text.set_color("white")


def curve_with_error_label(label: str, standard_error: str, /) -> str:
    if label.startswith("$") and label.endswith("$") and (label.count("$") == 2):
        return f"{label[:-1]} \\pm {standard_error}$"

    return f"{label} $\\pm {standard_error}$"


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
    def compound(self) -> CompoundEnsemble:
        return self.store_manifest_arg("compound", CompoundEnsemble)

    @cached_property
    def ensemble(self) -> ManyBodyEnsemble:
        parameters = cast(dict[str, object], self.context.configuration["parameters"])
        if "ensemble" in parameters:
            return self.store_manifest_arg("ensemble", ManyBodyEnsemble)

        return self.compound.ensemble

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
        pass

    def build_figure(self) -> None:
        self._rendered_legend = dataclasses.replace(self.legend)
        self.fig, self.ax = plt.subplots()

    def draw_histogram(self, *, color: str, alpha: float, zorder: int) -> None:
        if not isinstance(self.data, Histogram):
            raise ValueError("Data must be a `Histogram` instance")

        histogram = cast(Callable[..., object], self.ax.hist)
        _ = histogram(
            self.data.bins[:-1],
            bins=self.data.bins.tolist(),
            weights=self.data.histogram,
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
            self._rendered_legend.combine_uncertainty(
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
                show_positive_sign=True,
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

            self.axes.configure(axes=cast(ConfigurableAxes, cast(object, self.ax)))
            self._rendered_legend.configure(ax=self.ax)

            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            destination = path / f"{self.file_name}.png"
            if destination.exists():
                raise FileExistsError(f"Plot already exists: {destination}")

            temporary = path / f".{self.file_name}.{uuid.uuid4().hex}.partial.png"
            try:
                save_figure = cast(Callable[..., None], self.fig.savefig)
                save_figure(temporary, format="png", dpi=self.dpi, bbox_inches="tight")

                with open(temporary, "rb") as file:
                    os.fsync(file.fileno())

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
        structured_value = RMT_CONVERTER.structure(_plot_configuration(value), cls)

        return structured_value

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
