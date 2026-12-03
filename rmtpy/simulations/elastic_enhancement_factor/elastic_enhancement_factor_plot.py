import dataclasses
from pathlib import Path
from typing import Literal, override

import numpy as np

from ..._plotting import _nonnegative_curves
from ..base_plot import MONTE_CARLO_MARKER_SIZE, Plot
from ..plot_legend import LegendHandle, PlotLegend
from .elastic_enhancement_factor_data import ElasticEnhancementFactorData
from .plot_references import VIEWS, EnhancementPlotReferences

REFERENCE_LABELS: dict[int, str] = {
    1: "GOE (Ericson approx.)",
    2: "GUE (Ericson approx.)",
    4: "GSE (Ericson, provisional substitution)",
}
REFERENCE_COLORS: dict[int, str] = {1: "tab:blue", 2: "tab:orange", 4: "tab:purple"}


@dataclasses.dataclass(kw_only=True, eq=False)
class ElasticEnhancementFactorPlot(Plot[ElasticEnhancementFactorData]):
    pair_index: int = 0
    coordinate: Literal["coupling", "transmission"] = "coupling"
    comparison: Literal["correlation", "ericson"] = "correlation"
    plot_references: EnhancementPlotReferences | None = None
    _resolved_xlim: tuple[float, ...] = dataclasses.field(default=(), init=False)

    def _theory_curves(self) -> tuple[np.ndarray, np.ndarray]:
        data, references = self.data, self.plot_references
        if self.comparison == "ericson":
            source = data if references is None else references
            return source.ericson_t / data.num_open_channels, source.ericson_enhancement
        if references is None:
            x = (
                data.theory_coupling_multipliers
                if self.coordinate == "coupling"
                else data.theory_total_transmission / data.num_open_channels
            )
            return x, data.theory_enhancement[:, :, self.pair_index]
        x = (
            references.coupling_multipliers
            if self.coordinate == "coupling"
            else references.total_transmission / data.num_open_channels
        )
        y = references.enhancement[:, :, self.pair_index]
        if self.coordinate == "coupling" and self.xlim:
            # The transmission view may require much weaker/stronger couplings.
            # Retain the neighboring knots for custom limits inside saved support.
            start = max(0, np.searchsorted(x, min(self.xlim), side="left") - 1)
            stop = min(len(x), np.searchsorted(x, max(self.xlim), side="right") + 1)
            return x[start:stop], y[:, start:stop]
        return x, y

    def _configure_reference_limits(self) -> None:
        references = self.plot_references
        if references is None or not self.data.theory_computed:
            return
        if (
            references.channel_pairs != self.data.channel_pairs
            or references.num_open_channels != self.data.num_open_channels
            or references.realizs != self.data.realizs
        ):
            raise ValueError("Plot references do not match the enhancement data.")
        if not self.xlim or self.xlim == self._resolved_xlim:
            view = VIEWS.index((self.coordinate, self.comparison))
            self.xlim = tuple(
                float(x)
                for x in references.axis_limits[
                    self.pair_index, view, int(self.show_uncertainty)
                ]
            )
            self._resolved_xlim = self.xlim
        else:
            x, _ = self._theory_curves()
            if (
                len(self.xlim) != 2
                or not np.isfinite(self.xlim).all()
                or min(self.xlim) < np.min(x) - 1e-12
                or max(self.xlim) > np.max(x) + 1e-12
            ):
                raise ValueError(
                    "Horizontal plot limits require wider saved theory support; rerun with a wider theory grid."
                )
        self.ax.set_xlim(self.xlim)

    @property
    @override
    def _nonnegative_ordinate(self) -> bool:
        data = self.data
        selected = (
            data.coupling_alphas <= 0 if self.comparison == "ericson" else slice(None)
        )
        coordinates = (
            data.coupling_multipliers
            if self.coordinate == "coupling"
            else data.total_transmission / data.num_open_channels
        )
        curves = [
            (coordinates[selected], data.enhancement_factor[selected, self.pair_index])
        ]
        if data.theory_computed:
            curves.append(self._theory_curves())
        return _nonnegative_curves(*curves, xlim=self.xlim)

    @property
    @override
    def file_name(self) -> str:
        a, b = self.data.channel_pairs[self.pair_index]
        comparison = "_ericson" if self.comparison == "ericson" else ""
        return f"elastic_enhancement_factor_{a}_{b}_vs_{self.coordinate}{comparison}_plot"

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        if self.coordinate not in ("coupling", "transmission"):
            raise ValueError("Enhancement coordinates must be coupling or transmission.")
        if self.comparison not in ("correlation", "ericson") or (
            self.comparison == "ericson" and self.coordinate != "transmission"
        ):
            raise ValueError("Ericson comparison requires transmission coordinates.")
        if not 0 <= self.pair_index < len(self.data.channel_pairs):
            raise ValueError("Pair index is outside the selected channel pairs.")
        data = self.data
        order = np.argsort(data.coupling_multipliers)
        if self.comparison == "ericson":
            order = order[data.coupling_alphas[order] <= 0.0]
        a, b = data.channel_pairs[self.pair_index]
        self.axes.xlabel = (
            r"$\lambda$"
            if self.coordinate == "coupling"
            else r"$\Lambda^{-1}\sum_c T_c(0;\lambda)$"
        )
        self.axes.ylabel = rf"$W_{{{a}{b}}}$"
        title = rf"Elastic Enhancement Factor $W_{{{a}{b}}}$"
        if self.comparison == "ericson":
            title += " (Ericson approx.)"
        self.axes.title = self.simulation_title(title, coupling_sweep=True)
        self.build_figure()
        if self.coordinate == "coupling":
            self.ax.set_xscale("log")
        self._configure_reference_limits()
        handles: list[LegendHandle] = []
        labels: list[str] = []
        if len(order):
            x = (
                data.coupling_multipliers
                if self.coordinate == "coupling"
                else data.total_transmission / data.num_open_channels
            )[order]
            label = self.monte_carlo_label()
            measured = self.ax.errorbar(
                x,
                data.enhancement_factor[order, self.pair_index],
                xerr=self._errors(
                    data.total_transmission_standard_error[order] / data.num_open_channels
                )
                if self.coordinate == "transmission"
                else None,
                yerr=self._errors(
                    data.enhancement_standard_error[order, self.pair_index]
                ),
                fmt="o",
                linestyle="none",
                color="black",
                markersize=MONTE_CARLO_MARKER_SIZE,
                markerfacecolor="black",
                capsize=3,
                elinewidth=1,
                label=label,
                zorder=3,
            )
            handles.append(measured)
            labels.append(label)
        if data.theory_computed and self.comparison == "ericson":
            x, values = self._theory_curves()
            for row, beta in enumerate(data.ericson_dyson_indices):
                label = REFERENCE_LABELS[beta]
                handles.append(
                    self.ax.plot(
                        x,
                        values[row],
                        color=REFERENCE_COLORS[beta],
                        linestyle="--" if beta == 4 else "-",
                        label=label,
                    )[0]
                )
                labels.append(label)
        elif data.theory_computed:
            x, values = self._theory_curves()
            for theory, beta in enumerate((1, 2)):
                label = "GOE" if beta == 1 else "GUE"
                handles.append(
                    self.ax.plot(
                        x,
                        values[theory],
                        color=REFERENCE_COLORS[beta],
                        linestyle="-",
                        label=label,
                    )[0]
                )
                labels.append(label)
        self.legend = PlotLegend(
            handles=tuple(handles), labels=tuple(labels), loc="best", bbox=(0, 0, 1, 1)
        )
        self._rendered_legend = dataclasses.replace(self.legend)
        self.finish_plot(path)

    def _errors(self, values: np.ndarray) -> np.ndarray | None:
        if not self.show_uncertainty or not np.any(np.isfinite(values) & (values >= 0)):
            return None
        return np.where(np.isfinite(values) & (values >= 0), values, np.nan)
