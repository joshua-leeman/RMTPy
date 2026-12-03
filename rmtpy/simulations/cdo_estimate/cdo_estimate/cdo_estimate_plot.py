import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast, override

import attrs
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from ...._plotting import _pad_ylim
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_axes import ConfigurableAxes, PlotAxes
from ...plot_legend import PlotLegend
from ..cdo_estimate_plot_axes import (
    CDOAxes,
    _finite_extents,
    _path_values_at_time,
    configure_linear_y_axis,
    configure_ratio_y_axis,
    configure_scales,
    configure_time_axes,
    configure_zoom_y_axis,
)
from ..cdo_estimate_statistics import CDOQuantity
from ..density_statistics import LossMode, plotted_loss
from .cdo_estimate_data import CDOEstimateData, CDOFormFactor, RealSeries

type CDOPlotMode = Literal["paired"] | LossMode
type ScaledExcessView = Literal["auto", "full", "late_time"]

type CDOReferences = tuple[tuple[int, CDOFormFactor], ...]
type CDOCurve = tuple[RealSeries, RealSeries | None]

REFERENCE_APPEARANCES: dict[
    str, tuple[str, Literal["solid", "dashed", "dashdot", "dotted"]]
] = {
    "ensemble": ("#000000", "solid"),
    "GOE": ("#0072B2", "dashed"),
    "GUE": ("#D54300", "dashdot"),
    "GSE": ("#009E73", "dotted"),
}

CDO_LABELS: dict[CDOQuantity, tuple[str, str]] = {
    "hilbert_schmidt_divergence": (
        "CDO Hilbert--Schmidt Divergence",
        r"\Delta_{\mathrm{HS};\mathcal{E}}",
    ),
    "kullback_leibler_divergence": (
        "CDO Kullback--Leibler Divergence",
        r"\Delta_{\mathrm{KL};\mathcal{E}}",
    ),
}

CDO_EXCESS_POWERS: dict[CDOQuantity, int] = {
    "hilbert_schmidt_divergence": 2,
    "kullback_leibler_divergence": 1,
}


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class CDOEstimatePlot(Plot[CDOEstimateData]):
    form_factors: tuple[CDOFormFactor, ...] = dataclasses.field(repr=False)
    quantity: CDOQuantity = "hilbert_schmidt_divergence"
    axes: PlotAxes = dataclasses.field(default_factory=CDOAxes)
    line_width: float = ENSEMBLE_AVERAGED_CURVE_WIDTH
    mode: CDOPlotMode = "paired"
    scaled_excess_ax: Axes = dataclasses.field(init=False, repr=False)
    scaled_excess_ylim: tuple[float, ...] = ()
    scaled_excess_view: ScaledExcessView = "auto"
    scaled_excess_inset_ax: Axes | None = dataclasses.field(
        default=None, init=False, repr=False
    )
    _references: CDOReferences = dataclasses.field(init=False, repr=False)
    _scaled_excess_references: CDOReferences = dataclasses.field(init=False, repr=False)
    _scaled_excess_axes: PlotAxes = dataclasses.field(init=False, repr=False)
    _scaled_excess_legend: PlotLegend = dataclasses.field(init=False, repr=False)
    _rendered_scaled_excess_legend: PlotLegend = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.scaled_excess_view not in ("auto", "full", "late_time"):
            raise ValueError(f"Unknown scaled-excess view: {self.scaled_excess_view}.")
        if self.scaled_excess_ylim and (
            len(self.scaled_excess_ylim) != 2
            or not all(math.isfinite(value) for value in self.scaled_excess_ylim)
            or not self.scaled_excess_ylim[0] < self.scaled_excess_ylim[1]
        ):
            raise ValueError("Scaled-excess y limits must be finite and increasing.")

    @property
    @override
    def _nonnegative_ordinate(self) -> bool:
        return True

    @property
    @override
    def _needs_ylim_padding(self) -> bool:
        # The standalone zoom already has padded limits; keep finish_plot from
        # adding the ordinary full-range padding a second time.
        return super()._needs_ylim_padding and not (
            self.mode == "scaled_excess" and self.scaled_excess_inset_ax is not None
        )

    @property
    @override
    def file_name(self) -> str:
        suffix = self.data.file_name.removeprefix("cdo_estimate")
        mode_suffix = f"_{self.mode}" if self.mode not in ("paired", "absolute") else ""
        return f"cdo_{self.quantity}{mode_suffix}{suffix}_plot"

    def set_derived_attributes(self) -> None:
        _ = self._custom_ylim
        if self._derived_attributes_are_set:
            return
        if self.mode not in ("paired", "absolute", "ratio", "scaled_excess"):
            raise ValueError(f"Unknown CDO plot mode: {self.mode}.")
        default_xlim = configure_time_axes(self.axes, self.data)
        if not self.xlim:
            self.xlim = default_xlim
        upper_mode = "absolute" if self.mode == "paired" else self.mode
        self.axes.ylabel = self._ylabel(upper_mode)
        title_prefix, _ = CDO_LABELS[self.quantity]
        mode_title = " Ratio" if self.mode == "ratio" else ""
        title = self.simulation_title(f"{title_prefix}{mode_title}")
        if self.data.unfolding != "raw":
            title = f"{self.unfolding_label} {title}"
        self.axes.title = title
        if self.ensemble.dyson_index in (0, 4):
            self.axes.title += "\nExperimental CDO: channel formula unvalidated"
        roles = (
            ("ensemble", "GSE")
            if self.ensemble.dyson_index == 4
            else ("ensemble", "GOE", "GUE")
        )
        self._references = tuple(
            (
                index,
                attrs.evolve(
                    reference,
                    label=(
                        self.monte_carlo_label()
                        if reference.role == "ensemble"
                        else rf"$\mathcal{{E}}=\mathrm{{{reference.role}}}$"
                    ),
                ),
            )
            for index, reference in enumerate(self.form_factors)
            if reference.role in roles
            and (self.mode != "scaled_excess" or reference.role != "ensemble")
        )
        self.legend: PlotLegend = self._make_legend(self._references, upper_mode)
        if self.mode == "paired":
            self.legend.loc = "lower right"
            self.legend.bbox = (0.98, 0.05)
            self._scaled_excess_references = tuple(
                (index, reference)
                for index, reference in self._references
                if reference.role != "ensemble"
            )
            self._scaled_excess_legend = self._make_legend(
                self._scaled_excess_references, "scaled_excess"
            )
            self._scaled_excess_axes = dataclasses.replace(
                self.axes,
                title="",
                ylabel=self._ylabel("scaled_excess"),
                yticks=(),
                ytick_labels=(),
                yticks_minor=(),
            )

            for axes in (self.axes, self._scaled_excess_axes):
                tick_indices = tuple(
                    index
                    for index, tick in enumerate(axes.xticks)
                    if self.xlim[0] <= tick <= self.xlim[1]
                )
                axes.xtick_labels = tuple(
                    axes.xtick_labels[index] for index in tick_indices
                )
                axes.xticks = tuple(axes.xticks[index] for index in tick_indices)
                axes.xticks_minor = tuple(
                    tick
                    for tick in axes.xticks_minor
                    if self.xlim[0] <= tick <= self.xlim[1]
                )
            self.axes.xlabel = ""
        self._derived_attributes_are_set: bool = True

    @override
    def build_figure(self) -> None:
        super().build_figure()
        self.scaled_excess_inset_ax = None
        if self.mode == "paired":
            width, height = self.fig.get_size_inches()
            self.fig.set_size_inches(width, 1.5 * height)
            grid = self.fig.add_gridspec(2, 1, hspace=0.12)
            self.ax.set_subplotspec(grid[0])
            self.scaled_excess_ax = self.fig.add_subplot(grid[1], sharex=self.ax)
            self.ax.tick_params(axis="x", labelbottom=False)
            self._rendered_scaled_excess_legend = dataclasses.replace(
                self._scaled_excess_legend
            )

    @override
    def plot(self, path: str | Path) -> None:
        self.set_derived_attributes()
        self.build_figure()
        self._plot_panel(
            ax=self.ax,
            axes=self.axes,
            mode="absolute" if self.mode == "paired" else self.mode,
            references=self._references,
            legend=self._rendered_legend,
            limits=self.ylim,
        )
        if self.mode == "paired":
            self._plot_panel(
                ax=self.scaled_excess_ax,
                axes=self._scaled_excess_axes,
                mode="scaled_excess",
                references=self._scaled_excess_references,
                legend=self._rendered_scaled_excess_legend,
                limits=self.scaled_excess_ylim,
            )
            self._scaled_excess_axes.configure(
                cast(ConfigurableAxes, cast(object, self.scaled_excess_ax))
            )
            if not self.scaled_excess_ylim and self.scaled_excess_inset_ax is None:
                _pad_ylim(self.scaled_excess_ax, nonnegative=True)
            _ = self.scaled_excess_ax.set_xlim(self.xlim[0], self.xlim[1])
        self.finish_plot(path)

    def _curve_opacity(self, role: str, mode: LossMode) -> float:
        return 0.75 if mode == "scaled_excess" and role in ("GOE", "GUE") else 1.0

    def _ylabel(self, mode: LossMode) -> str:
        _, ylabel = CDO_LABELS[self.quantity]
        is_hilbert_schmidt = self.quantity == "hilbert_schmidt_divergence"
        symbol = rf"\overline{{{ylabel}}}(t)"
        baseline = r"(1-\gamma(t))" if is_hilbert_schmidt else "S(t)"
        if mode == "absolute":
            normalization = r"(1-1/D)" if is_hilbert_schmidt else r"\ln D"
            return rf"${symbol} / {normalization}$"
        if mode == "ratio":
            return rf"$\frac{{{symbol}}}{{{baseline}}}$"
        scale_label = "D^2" if is_hilbert_schmidt else "D"
        return rf"${scale_label}\left[{symbol}-{baseline}\right]$"

    def _make_legend(self, references: CDOReferences, mode: LossMode) -> PlotLegend:
        return PlotLegend(
            handles=tuple(
                Line2D(
                    [0],
                    [0],
                    color=REFERENCE_APPEARANCES[reference.role][0],
                    linestyle=REFERENCE_APPEARANCES[reference.role][1],
                    linewidth=self.line_width,
                    alpha=self._curve_opacity(reference.role, mode),
                )
                for _, reference in references
            ),
            labels=tuple(reference.label for _, reference in references),
            loc="upper right",
            bbox=(0.98, 0.95),
        )

    def _plot_panel(
        self,
        *,
        ax: Axes,
        axes: PlotAxes,
        mode: LossMode,
        references: CDOReferences,
        legend: PlotLegend,
        limits: tuple[float, ...],
    ) -> None:
        configure_scales(
            ax,
            dimension=self.data.dimension,
            y_log_base=10 if mode == "ratio" else None,
        )
        singular = False
        finite_estimates_present = False
        curves: list[CDOCurve] = []
        for legend_index, (index, reference) in enumerate(references):
            color, style = REFERENCE_APPEARANCES[reference.role]
            values, errors = plotted_loss(self.data, self.quantity, mode, index)
            curves.append((values, errors))
            singular |= bool(np.any(~np.isfinite(values)))
            valid = np.isfinite(values)
            if mode == "ratio":
                valid &= values > 0
            finite_estimates_present |= bool(np.any(valid))
            self.draw_curve(
                self.data.times,
                np.where(valid, values, np.nan),
                color=color,
                alpha=self._curve_opacity(reference.role, mode),
                width=self.line_width,
                zorder=2 if reference.role == "ensemble" else 3,
                label=reference.label,
                style=style,
                axis=ax,
            )
            if errors is not None:
                self.draw_uncertainty_band(
                    self.data.times,
                    values,
                    errors,
                    color=color,
                    zorder=2,
                    axis=ax,
                    legend_index=legend_index,
                    legend_line=ax.lines[-1],
                    legend_label=reference.label,
                    legend=legend,
                )
        if mode == "ratio":
            configure_ratio_y_axis(ax, limits=limits)
        else:
            configure_linear_y_axis(
                ax,
                axes,
                dimension=self.data.dimension,
                quantity=self.quantity,
                scaled_excess=mode == "scaled_excess",
                limits=limits,
            )
        if mode == "scaled_excess":
            zoom_limits = self._late_time_zoom_limits(
                ax, references=references, limits=limits
            )
            if zoom_limits is not None:
                self._draw_scaled_excess_inset(ax, axes, references, curves)
                configure_zoom_y_axis(ax, axes, limits=zoom_limits)
                _ = ax.text(
                    0.02,
                    0.97,
                    "Late-time zoom",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=axes.tick_fontsize,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.9,
                        "pad": 1,
                    },
                    zorder=6,
                )
        if mode != "ratio" and (singular or not finite_estimates_present):
            annotation = (
                "Nonfinite estimates are omitted."
                if finite_estimates_present
                else "No finite estimates."
            )
            draw_text = cast(Callable[..., object], ax.text)
            _ = draw_text(
                0.5,
                0.5,
                annotation,
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

    def _late_time_zoom_limits(
        self, ax: Axes, *, references: CDOReferences, limits: tuple[float, ...]
    ) -> tuple[float, float] | None:
        if limits or self.scaled_excess_view == "full":
            return None
        dimension_root = math.sqrt(self.data.dimension)
        midpoint = (
            self.data.scale * dimension_root
            if self.data.unfolding == "raw"
            else self.data.scale / dimension_root
        )
        midpoint_values = tuple(
            float(value)
            for (_, reference), line in zip(references, ax.lines, strict=True)
            if reference.role in ("GOE", "GUE")
            for value in _path_values_at_time(
                np.asarray(line.get_path().vertices, dtype=float), midpoint
            )
        )
        if midpoint_values:
            # Include the standard midpoint even if a custom xlim crops it out.
            late_start = midpoint
        else:
            # Preserve the existing bounds for GSE and unusable midpoint data.
            heisenberg_time = self.data.scale * (
                self.data.dimension if self.data.unfolding == "raw" else 1
            )
            late_start = max(self.xlim[0], heisenberg_time)
        late_xlim = late_start, self.xlim[1]
        if late_xlim[0] >= late_xlim[1]:
            return None
        late_times = np.zeros(self.data.num_times, dtype=bool)
        for line in ax.lines:
            vertices = np.asarray(line.get_path().vertices, dtype=float)
            late_times |= (
                np.isfinite(vertices).all(axis=1)
                & (vertices[:, 0] >= late_xlim[0])
                & (vertices[:, 0] <= late_xlim[1])
            )
        num_late_times = np.count_nonzero(late_times)
        if midpoint_values and not np.any(self.data.times[late_times] == midpoint):
            num_late_times += 1
        if num_late_times < 2:
            return None
        full = _finite_extents(ax, xlim=self.xlim)
        late = _finite_extents(ax, xlim=late_xlim, interpolate=bool(midpoint_values))
        if full is None or late is None:
            return None
        span = late[1] - late[0]
        if not math.isfinite(span) or span <= 0:
            return None
        if self.scaled_excess_view == "auto" and full[1] - full[0] < 10 * span:
            return None
        lower = late[0] - 0.1 * span
        upper = 1.1 * max(midpoint_values) if midpoint_values else late[1] + 0.1 * span
        return (lower, upper) if math.isfinite(upper) and lower < upper else None

    def _draw_scaled_excess_inset(
        self,
        ax: Axes,
        axes: PlotAxes,
        references: CDOReferences,
        curves: list[CDOCurve],
    ) -> None:
        inset = ax.inset_axes((0.15, 0.48, 0.34, 0.33), zorder=5)
        self.scaled_excess_inset_ax = inset
        configure_scales(inset, dimension=self.data.dimension)
        for (_, reference), (values, errors) in zip(references, curves, strict=True):
            color, style = REFERENCE_APPEARANCES[reference.role]
            self.draw_curve(
                self.data.times,
                np.where(np.isfinite(values), values, np.nan),
                color=color,
                alpha=self._curve_opacity(reference.role, "scaled_excess"),
                width=self.line_width,
                zorder=3,
                label=reference.label,
                style=style,
                axis=inset,
            )
            if errors is not None:
                self.draw_uncertainty_band(
                    self.data.times, values, errors, color=color, zorder=2, axis=inset
                )
        inset_axes = dataclasses.replace(
            axes,
            title="",
            xlabel="",
            ylabel="",
            tick_fontsize=max(7, axes.tick_fontsize - 2),
            yticks=(),
            ytick_labels=(),
            yticks_minor=(),
            xtick_labels=(),
        )
        configure_linear_y_axis(
            inset,
            inset_axes,
            dimension=self.data.dimension,
            quantity=self.quantity,
            scaled_excess=True,
            xlim=self.xlim,
            max_major_ticks=4,
            integer_ticks=True,
        )
        inset_axes.configure(cast(ConfigurableAxes, cast(object, inset)))
        _pad_ylim(inset, nonnegative=True)
        _ = inset.set_xlim(self.xlim[0], self.xlim[1])
        inset.tick_params(axis="x", which="both", labelbottom=False, labeltop=False)
        _ = inset.set_title(
            "All times",
            fontsize=inset_axes.tick_fontsize,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1},
        )
