import dataclasses
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import cast, override

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullLocator
from matplotlib.typing import LineStyleType
from scipy.optimize import brentq

from rmtpy import universal

from ...._plotting import _pad_ylim
from ....naming import format_fixed_decimal, format_number
from ....plans import generation_for
from ....records import Estimate
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH
from ...coupling_sweep_plot import CouplingPlot
from ...plot_axes import (
    ConfigurableAxes,
    LogDimensionTimeAxes,
    LogDimensionUnfoldedTimeAxes,
    PlotAxes,
    latex_tick_labels,
    nice_major_ticks,
    power_of_ten_labels,
)
from ...plot_legend import PlotLegend
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT
from ..spectral_form_factors_overlay import SpectralFormFactorsOverlay
from .time_delay_histogram_data import TimeDelayHistogram

TIME_DELAY_HISTOGRAM_COLOR: str = "#E8B03F"
TIME_DELAY_MEAN_COLOR: str = "#CC79A7"
COLLISION_TIME_HISTOGRAM_COLOR: str = "#9B8AC4"
COLLISION_TIME_MEAN_COLOR: str = "#007A5E"


def _scaled_delay_support(transmission: float) -> tuple[float, float]:
    if transmission == 1.0:
        return 3 - np.sqrt(8), 3 + np.sqrt(8)
    g = np.longdouble(2) / transmission - 1

    def discriminant(value: float) -> float:
        s = np.longdouble(value)
        return float(
            -(s**4)
            + 6 * g * s**3
            + (11 - 12 * g**2) * s**2
            + 8 * g * (g**2 - 1) * s
            + 1
            - g**2
        )

    absolute_tolerance = float(np.nextafter(0.0, 1.0))
    relative_tolerance = 4 * np.finfo(float).eps
    return (
        brentq(
            discriminant,
            float(1 / (64 * g)),
            1.0,
            xtol=absolute_tolerance,
            rtol=relative_tolerance,
        ),
        brentq(
            discriminant,
            1.0,
            float(16 * g),
            xtol=absolute_tolerance,
            rtol=relative_tolerance,
        ),
    )


def format_energy_label(energy: float, energy_scale: float) -> str:
    scaled_energy = energy / energy_scale
    units = "" if scaled_energy == 0.0 else "E_0"
    return f"$E = {format_fixed_decimal(scaled_energy)}{units}$"


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class TimeDelayHistogramAxes(LogDimensionTimeAxes):
    xlabel: str = r"$t / t_0$"
    ylabel: str = r"$t_0\widehat{f}_T$"
    right_ticks: bool = True

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        if not self.right_ticks:
            _ = axes.tick_params(axis="y", right=False, labelright=False)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayHistogramPlot(CouplingPlot[TimeDelayHistogram]):
    spectral_form_factors: SpectralFormFactorsOverlay | None = dataclasses.field(
        default=None,
        repr=False,
    )
    power: Estimate = dataclasses.field(init=False, repr=False)
    form_factors_ax: Axes = dataclasses.field(init=False, repr=False)
    log_ax: Axes = dataclasses.field(init=False, repr=False)
    log_form_factors_ax: Axes = dataclasses.field(init=False, repr=False)
    _log_axes: PlotAxes = dataclasses.field(init=False, repr=False)
    _form_factors_legend_offset: int = dataclasses.field(
        default=0,
        init=False,
        repr=False,
    )

    axes: PlotAxes = dataclasses.field(default_factory=TimeDelayHistogramAxes)
    num_points: int = 1000
    xlim: tuple[float, float] = LOG_D_TIME_SUPPORT
    log_ylim: tuple[float, ...] = ()
    histogram_zorder: int = 1
    histogram_alpha: float = 0.42
    histogram_color: str | None = None
    pdf_zorder: int = 2
    pdf_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    pdf_alpha: float = 1.0
    pdf_color: str = "Black"
    pdf_legend: str = r"Eq.\ (16)"
    weisskopf_color: str = "Black"
    weisskopf_style: LineStyleType = "dashed"
    weisskopf_width: float = 1.8
    weisskopf_zorder: int = 10
    weisskopf_legend: str = "Weisskopf time"
    mean_delay_color: str | None = None
    mean_delay_style: LineStyleType = "solid"
    mean_delay_width: float = 1.8
    mean_delay_zorder: int = 11
    mean_delay_legend: str = "Monte Carlo mean delay"

    def __post_init__(self) -> None:
        super().__post_init__()
        collision = self.data.quantity == "collision"
        if self.histogram_color is None:
            self.histogram_color = (
                COLLISION_TIME_HISTOGRAM_COLOR
                if collision
                else TIME_DELAY_HISTOGRAM_COLOR
            )
        if self.mean_delay_color is None:
            self.mean_delay_color = (
                COLLISION_TIME_MEAN_COLOR if collision else TIME_DELAY_MEAN_COLOR
            )
        if self.ylim and (
            len(self.ylim) != 2
            or not np.all(np.isfinite(self.ylim))
            or not 0 <= self.ylim[0] < self.ylim[1]
        ):
            raise ValueError(
                "Linear density limits must be finite, nonnegative and increasing."
            )
        if self.log_ylim and (
            len(self.log_ylim) != 2
            or not np.all(np.isfinite(self.log_ylim))
            or not 0 < self.log_ylim[0] < self.log_ylim[1]
        ):
            raise ValueError(
                "Log density limits must be finite, positive and increasing."
            )

    @property
    def time_scale(self) -> float:
        return self.data.scale * (
            self.ensemble.num_majoranas if self.data.unfolding == "raw" else 1
        )

    @property
    def has_pdf_reference(self) -> bool:
        transmission = self.data.mean_transmission
        return (
            transmission is not None
            and transmission > 0
            and (self.data.unfolding != "raw" or self.data.heisenberg_time is not None)
        )

    @override
    def build_figure(self) -> None:
        super().build_figure()
        width, height = self.fig.get_size_inches()
        self.fig.set_size_inches(width, 1.5 * height)
        grid = self.fig.add_gridspec(2, 1, hspace=0.12)
        self.ax.set_subplotspec(grid[0])
        self.log_ax = self.fig.add_subplot(grid[1], sharex=self.ax)
        self.ax.tick_params(axis="x", labelbottom=False)

    def draw_weisskopf_time(self) -> None:
        reference = self.data.reference_time
        if reference is None:
            return

        for axis in self._marker_axes():
            draw_line = cast(Callable[..., object], axis.axvline)
            _ = draw_line(
                reference,
                color=self.weisskopf_color,
                linestyle=self.weisskopf_style,
                linewidth=self.weisskopf_width,
                zorder=self.weisskopf_zorder,
                label=self._format_time_marker_label(self.weisskopf_legend, reference),
            )

    def draw_mean_time_delay(self) -> None:
        mean = self.data.mean_time_delay
        if mean is None or not np.isfinite(mean) or mean <= 0.0:
            return

        for axis in self._marker_axes():
            draw_line = cast(Callable[..., object], axis.axvline)
            _ = draw_line(
                mean,
                color=self.mean_delay_color,
                linestyle=self.mean_delay_style,
                linewidth=self.mean_delay_width,
                zorder=self.mean_delay_zorder,
                label=self._format_time_marker_label(
                    self.mean_delay_legend, mean, is_mean=True
                ),
            )

    def set_form_factors_derived_attributes(self) -> None:
        if hasattr(self, "power"):
            self.legend.handles = self.legend.handles[: self._form_factors_legend_offset]
            self.legend.labels = self.legend.labels[: self._form_factors_legend_offset]
        if self.spectral_form_factors is None:
            return

        self.power = self.spectral_form_factors.validate(self.data)
        if self.power.generation != generation_for(self.ensemble):
            raise ValueError("Incompatible spectrum and delay ensemble.")
        self._form_factors_legend_offset = len(self.legend.handles)
        symbol = "t" if self.power.coordinate == "raw" else r"\tau"
        counts = f"{self.power.retained}/{self.power.attempted}"
        for quantity, color, name in (
            ("ordinary", "#0072B2", "K"),
            ("connected", "#D54300", r"K_{\mathrm{conn}}"),
        ):
            self.legend.handles += (
                Line2D([0], [0], color=color, linewidth=ENSEMBLE_AVERAGED_CURVE_WIDTH),
            )
            label = rf"${name}({symbol})$ ({counts})"
            if not np.any(np.isfinite(getattr(self.power, quantity))):
                label += " unavailable"
            self.legend.labels += (label,)
        axes = cast(TimeDelayHistogramAxes | UnfoldedTimeDelayHistogramAxes, self.axes)
        axes.right_ticks = False
        cast(
            TimeDelayHistogramAxes | UnfoldedTimeDelayHistogramAxes, self._log_axes
        ).right_ticks = False

    def draw_form_factors(self) -> None:
        if self.spectral_form_factors is None or not hasattr(self, "power"):
            return

        dimension = self.power.generation.dimension
        order = np.argsort(self.power.times, kind="stable")
        order = order[self.power.times[order] > 0]
        times = self.power.times[order]
        upper_legend = None
        for primary, name in (
            (self.ax, "form_factors_ax"),
            (self.log_ax, "log_form_factors_ax"),
        ):
            twin = primary.twinx()
            setattr(self, name, twin)
            twin.set_yscale("log", base=dimension)
            twin.set_ylim(dimension**-2.2, dimension**0.2)
            for index, quantity in enumerate(
                ("ordinary", "connected"), self._form_factors_legend_offset
            ):
                handle = cast(Line2D, self.legend.handles[index])
                label = self.legend.labels[index]
                values = getattr(self.power, quantity)[order]
                errors = getattr(self.power, quantity + "_se")[order]
                color = str(handle.get_color())
                self.draw_curve(
                    times,
                    np.where(values > 0, values, np.nan),
                    axis=twin,
                    color=color,
                    alpha=1.0,
                    width=handle.get_linewidth(),
                    zorder=2,
                    label=label,
                )
                self.draw_uncertainty_band(
                    times,
                    values,
                    errors,
                    axis=twin,
                    color=color,
                    zorder=2,
                    legend_index=index,
                    legend_line=handle,
                    legend_label=label,
                )
            self.configure_form_factors_axes(twin)
            _pad_ylim(twin)
            if primary is self.ax:
                upper_legend = dataclasses.replace(self._rendered_legend)
        if upper_legend is not None:
            offset = self._form_factors_legend_offset
            form_factors_legend = dataclasses.replace(
                upper_legend,
                handles=upper_legend.handles[offset:],
                labels=upper_legend.labels[offset:],
                loc="lower right",
                bbox=(0.94, 0.02),
            )
            form_factors_legend.configure(ax=self.form_factors_ax)
            self._rendered_legend = dataclasses.replace(
                upper_legend,
                handles=upper_legend.handles[:offset],
                labels=upper_legend.labels[:offset],
            )

    def configure_form_factors_axes(self, target_axis: Axes) -> None:
        dimension = self.power.generation.dimension
        axes = dataclasses.replace(
            self.axes,
            yticks=(dimension**-2, dimension**-1, 1.0),
            ytick_labels=("$-2.0$", "$-1.0$", "$0.0$"),
        )
        form_factors_axes = cast(ConfigurableAxes, cast(object, target_axis))
        vertical_limits = form_factors_axes.get_ylim()
        lower, upper = sorted(vertical_limits)
        indices = tuple(
            index for index, tick in enumerate(axes.yticks) if lower <= tick <= upper
        )
        for spine in form_factors_axes.spines.values():
            _ = spine.set_linewidth(axes.axes_width)

        _ = form_factors_axes.set_ylabel(
            r"$\log_D K$",
            fontsize=axes.ylabel_fontsize,
            rotation=270,
            labelpad=15,
        )
        if axes.yticks:
            _ = form_factors_axes.set_yticks(
                tuple(axes.yticks[index] for index in indices)
            )
        _ = form_factors_axes.tick_params(
            axis="y",
            direction="in",
            left=False,
            right=True,
            which="major",
            length=axes.tick_length,
            labelleft=False,
            labelright=True,
        )
        _ = form_factors_axes.tick_params(
            axis="y",
            which="minor",
            left=False,
            right=False,
            labelleft=False,
            labelright=False,
        )
        if axes.ytick_labels:
            _ = form_factors_axes.set_yticklabels(
                tuple(axes.ytick_labels[index] for index in indices),
                fontsize=axes.tick_fontsize,
            )
        else:
            _ = form_factors_axes.tick_params(axis="y", labelsize=axes.tick_fontsize)
        _ = form_factors_axes.set_ylim(vertical_limits)

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return

        ensemble = self.compound.ensemble
        energy = self.data.energy
        radius = ensemble.spectral_radius
        energy_label = format_energy_label(energy, radius)
        if any(
            other != energy and format_energy_label(other, radius) == energy_label
            for other in self.store_manifest_arg("energies", list)
        ):
            energy_label = f"$E = {energy}$"
        legend_labels = (self.monte_carlo_label(),)
        legend_handles = (Patch(color=self.histogram_color, alpha=self.histogram_alpha),)
        if self.has_pdf_reference:
            legend_labels += (self.pdf_legend,)
            legend_handles += (
                Line2D(
                    [0],
                    [0],
                    color=self.pdf_color,
                    alpha=self.pdf_alpha,
                    linewidth=self.pdf_width,
                ),
            )

        self.legend: PlotLegend = PlotLegend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox=(0.94, 0.98),
        )
        reference = self.data.reference_time
        if reference is not None:
            self.legend.handles += (
                Line2D(
                    [0],
                    [0],
                    color=self.weisskopf_color,
                    linestyle=self.weisskopf_style,
                    linewidth=self.weisskopf_width,
                ),
            )
            self.legend.labels += (
                self._format_time_marker_label(self.weisskopf_legend, reference),
            )
        mean = self.data.mean_time_delay
        if mean is not None and np.isfinite(mean) and mean > 0.0:
            self.legend.handles += (
                Line2D(
                    [0],
                    [0],
                    color=self.mean_delay_color,
                    linestyle=self.mean_delay_style,
                    linewidth=self.mean_delay_width,
                ),
            )
            self.legend.labels += (
                self._format_time_marker_label(
                    self.mean_delay_legend, mean, is_mean=True
                ),
            )

        descriptive_title = (
            "Collision-time PDF"
            if self.data.quantity == "collision"
            else "Time-delay PDF"
        )

        self.axes.title = self.simulation_title(f"{descriptive_title} {energy_label}")
        scale = self.data.scale

        self.xlim = (float(self.data.bins[0]), float(self.data.bins[-1]))
        self.axes.xticks = tuple(
            float(scale * ensemble.dimension**value) for value in self.axes.xticks
        )

        indices = [
            i
            for i, value in enumerate(self.axes.xticks)
            if self.xlim[0] <= value <= self.xlim[1]
        ]
        self.axes.xticks = tuple(self.axes.xticks[i] for i in indices)
        self.axes.xtick_labels = tuple(self.axes.xtick_labels[i] for i in indices)

        if self.data.unfolding != "raw":
            self.axes.title = f"{self.unfolding_label} {self.axes.title}"

        self._log_axes = dataclasses.replace(
            self.axes,
            title="",
            yticks=(),
            ytick_labels=(),
            yticks_minor=(),
        )
        self.axes.xlabel = ""

        self._derived_attributes_are_set: bool = True

    def configure_density_axis(self, reference_pdf: np.ndarray | None = None) -> None:
        scale = self.time_scale
        if self._custom_ylim:
            lower, upper = self.ylim
            ticks = nice_major_ticks(lower * scale, upper * scale)
            ticks = tuple(
                value for value in ticks if lower * scale <= value <= upper * scale
            )
        else:
            values = self.data.histogram
            if reference_pdf is not None:
                values = np.concatenate((values, reference_pdf))
            finite = values[np.isfinite(values) & (values >= 0)]
            upper = float(finite.max()) if finite.size else 0.0
            ticks = nice_major_ticks(0, upper * scale if upper > 0 else 1.0)
            self.ax.set_ylim(0, ticks[-1] / scale)
        self.axes.yticks = tuple(value / scale for value in ticks)
        self.axes.ytick_labels = latex_tick_labels(ticks, show_positive_sign=False)
        self.axes.yticks_minor = ()

    def configure_log_density_axis(self, reference_pdf: np.ndarray | None = None) -> None:
        scale = self.time_scale
        if self.log_ylim:
            lower, upper = self.log_ylim
            lower, upper = lower * scale, upper * scale
        else:
            values = self.data.histogram
            if reference_pdf is not None:
                values = np.concatenate((values, reference_pdf))
            positive = values[np.isfinite(values) & (values > 0)] * scale
            if positive.size:
                lower = float(10.0 ** np.floor(np.log10(positive.min())))
                upper = float(10.0 ** np.ceil(np.log10(positive.max())))
                if lower == upper:
                    lower, upper = lower / 10, upper * 10
            else:
                lower, upper = 1e-3, 1.0
        exponents = np.arange(
            np.ceil(np.log10(lower)), np.floor(np.log10(upper)) + 1, dtype=int
        )

        stride = max(1, int(np.ceil(len(exponents) / 8)))
        self._log_axes.yticks = tuple(
            float(10.0**exponent / scale) for exponent in exponents[::stride]
        )
        self._log_axes.ytick_labels = power_of_ten_labels(exponents[::stride].tolist())
        if not self._log_axes.yticks:
            ticks = np.geomspace(lower, upper, 3)
            self._log_axes.yticks = tuple(float(value / scale) for value in ticks)
            self._log_axes.ytick_labels = tuple(
                f"${format_number(float(value))}$" for value in ticks
            )
        self.log_ax.set_ylim(lower / scale, upper / scale)
        self._log_axes.configure(cast(ConfigurableAxes, cast(object, self.log_ax)))
        if not self.log_ylim:
            _pad_ylim(self.log_ax)

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.set_form_factors_derived_attributes()

        self.build_figure()

        set_xscale = cast(Callable[..., object], self.ax.set_xscale)
        _ = set_xscale("log", base=self.compound.ensemble.dimension)
        self.log_ax.set_yscale("log", base=10, nonpositive="clip")
        self.log_ax.yaxis.set_major_locator(LogLocator(base=10))
        set_major_locator = cast(Callable[..., object], self.ax.xaxis.set_major_locator)
        _ = set_major_locator(
            LogLocator(
                base=self.compound.ensemble.dimension,
                numticks=max(2, len(self.axes.xticks)),
            )
        )
        set_minor_locator = cast(Callable[..., object], self.ax.xaxis.set_minor_locator)
        _ = set_minor_locator(NullLocator())

        for axis in (self.ax, self.log_ax):
            visible = np.isfinite(self.data.histogram)
            if axis is self.log_ax:
                visible &= self.data.histogram > 0
            axis.bar(
                self.data.bins[:-1][visible],
                self.data.histogram[visible],
                width=np.diff(self.data.bins)[visible],
                align="edge",
                color=self.histogram_color,
                alpha=self.histogram_alpha,
                zorder=self.histogram_zorder,
            )

        time_delay_pdf = None
        times = np.geomspace(*self.xlim, self.num_points)
        if self.has_pdf_reference:
            time_delay_pdf = self._reference_pdf(times)
        self.configure_log_density_axis(time_delay_pdf)
        if self.has_pdf_reference:
            times, time_delay_pdf = self._refine_reference(times)
            lower, upper = self._reference_support()
            for axis in (self.ax, self.log_ax):
                values = time_delay_pdf
                if axis is self.log_ax:
                    values = np.ma.masked_where(
                        ~np.isfinite(values) | (times < lower) | (times > upper), values
                    )
                self.draw_curve(
                    times,
                    values,
                    axis=axis,
                    color=self.pdf_color,
                    alpha=self.pdf_alpha,
                    width=self.pdf_width,
                    zorder=self.pdf_zorder,
                    label=self.pdf_legend,
                )

        self.configure_density_axis(time_delay_pdf)
        self.draw_form_factors()
        self.draw_weisskopf_time()
        self.draw_mean_time_delay()
        self._remove_lower_minor_ticks()
        self.finish_plot(path=path)

    def _marker_axes(self) -> tuple[Axes, Axes]:
        if self.spectral_form_factors is not None:
            return self.form_factors_ax, self.log_form_factors_ax
        return self.ax, self.log_ax

    def _format_time_marker_label(
        self, caption: str, time: float, *, is_mean: bool = False
    ) -> str:
        symbol = "t" if self.data.unfolding == "raw" else r"\tau"
        if is_mean:
            mean_label = format_number(time / self.time_scale)
            standard_error = self.data.mean_time_delay_standard_error
            error_label = r"\mathrm{N/A}"
            if standard_error is not None:
                mantissa, _, exponent = mean_label.partition("e")
                decimal_places = len(mantissa.partition(".")[2])
                error = Decimal(str(standard_error / self.time_scale)).scaleb(
                    -int(exponent or "0")
                )
                error_label = f"{error:.{decimal_places}f}"
                if exponent:
                    error_label += f"e{exponent}"
            expression = (
                rf"\overline{{{symbol}}} / {symbol}_0 = "
                rf"{mean_label} \pm {error_label}"
            )
            default_caption = self.mean_delay_legend == "Monte Carlo mean delay"
        elif self.data.quantity == "collision":
            expression = rf"{symbol}_{{\mathrm{{W}}}} / {symbol}_0 = {format_number(time / self.time_scale)}"
            default_caption = self.weisskopf_legend == "Weisskopf time"
        else:
            expression = rf"{symbol}_{{\mathrm{{H}}}} / \Lambda"
            default_caption = self.weisskopf_legend == "Weisskopf time"
        return f"${expression}$" if default_caption else f"{caption} (${expression}$)"

    def _reference_pdf(self, times: np.ndarray) -> np.ndarray:
        transmission = cast(float, self.data.mean_transmission)
        factor = transmission if self.data.quantity == "collision" else 1.0
        return factor * universal.time_delay_pdf(
            factor * times,
            num_open_channels=self.compound.num_open_channels,
            heisenberg_time=cast(float, self.data.heisenberg_time)
            if self.data.unfolding == "raw"
            else 2 * np.pi,
            transmission=transmission,
        )

    def _reference_support(self) -> tuple[float, float]:
        transmission = cast(float, self.data.mean_transmission)
        factor = transmission if self.data.quantity == "collision" else 1.0
        heisenberg_time = (
            cast(float, self.data.heisenberg_time)
            if self.data.unfolding == "raw"
            else 2 * np.pi
        )
        scale = heisenberg_time / (self.compound.num_open_channels * factor)
        lower, upper = _scaled_delay_support(transmission)
        return lower * scale, upper * scale

    def _refine_reference(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = self._reference_support()
        extra = []
        floor = self.log_ax.get_ylim()[0]
        for edge, sign in ((lower, 1.0), (upper, -1.0)):
            if not self.xlim[0] <= edge <= self.xlim[1]:
                continue
            distance = min((upper - lower) / 4, edge)
            candidates = edge + sign * distance * np.geomspace(
                0.5, np.finfo(float).eps, 96
            )
            candidates = np.append(
                candidates, np.nextafter(edge, upper if sign > 0 else lower)
            )
            candidates = candidates[
                (candidates > lower)
                & (candidates < upper)
                & (candidates >= self.xlim[0])
                & (candidates <= self.xlim[1])
            ]
            values = self._reference_pdf(candidates)
            below = np.flatnonzero(np.isfinite(values) & (values <= 0.1 * floor))
            if below.size:
                candidates = candidates[: below[0] + 1]
            extra.extend(candidates.tolist())
            extra.append(edge)
        times = np.unique(np.concatenate((times, extra)))
        values = self._reference_pdf(times)
        values[(times <= lower) | (times >= upper)] = 0.0
        return times, values

    def _remove_lower_minor_ticks(self) -> None:
        self.log_ax.xaxis.set_minor_locator(NullLocator())
        self.log_ax.yaxis.set_minor_locator(NullLocator())
        self.log_ax.tick_params(
            axis="both", which="minor", bottom=False, top=False, left=False, right=False
        )
        if self.spectral_form_factors is not None:
            self.log_form_factors_ax.xaxis.set_minor_locator(NullLocator())
            self.log_form_factors_ax.yaxis.set_minor_locator(NullLocator())
            self.log_form_factors_ax.tick_params(
                axis="both",
                which="minor",
                bottom=False,
                top=False,
                left=False,
                right=False,
            )


@dataclasses.dataclass(slots=True, kw_only=True, eq=False, weakref_slot=False)
class UnfoldedTimeDelayHistogramAxes(LogDimensionUnfoldedTimeAxes):
    xlabel: str = r"$\tau / \tau_0$"
    ylabel: str = r"$\tau_0\widehat{f}_{\widetilde T}$"
    right_ticks: bool = True

    @override
    def configure(self, axes: ConfigurableAxes) -> None:
        super().configure(axes)
        if not self.right_ticks:
            _ = axes.tick_params(axis="y", right=False, labelright=False)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedTimeDelayHistogramPlot(TimeDelayHistogramPlot):
    axes: PlotAxes = dataclasses.field(default_factory=UnfoldedTimeDelayHistogramAxes)
    xlim: tuple[float, float] = LOG_D_UNFOLDED_TIME_SUPPORT
