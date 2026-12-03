import dataclasses
from pathlib import Path
from typing import Literal, override

import numpy as np

from ....naming import format_fixed_decimal
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH, Plot
from ...plot_legend import PlotLegend
from ...scattering_correlations._plotting import _configure_axes
from .wigner_time_delay_correlations_data import WignerTimeDelayCorrelationsData


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class WignerTimeDelayCorrelationsPlot(Plot[WignerTimeDelayCorrelationsData]):
    comparison: Literal["universal", "ericson"] = "universal"

    @property
    @override
    def file_name(self) -> str:
        suffix = "_ericson" if self.comparison == "ericson" else ""
        return f"{self.data.file_name}{suffix}_plot"

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        if self.comparison not in ("universal", "ericson"):
            raise ValueError("Unknown Wigner delay comparison.")
        data = self.data
        references = (
            data.ericson_correlation
            if self.comparison == "ericson"
            else data.theory_correlation
        )
        self.axes.xlabel = r"$\varepsilon/d$"
        self.axes.ylabel = r"$C_Q(\varepsilon/d)$"
        title = "Wigner Time-delay Correlations"
        if self.comparison == "ericson":
            title += " (many weak channels)"
        title += f" $E = {format_fixed_decimal(data.center_energy)}$"
        self.axes.title = self.simulation_title(title)
        labels = (
            ("GOE Ericson", "GUE Ericson")
            if self.comparison == "ericson"
            else ("GOE", "GUE")
        )
        self.legend = PlotLegend(
            labels=(self.monte_carlo_label(), *(labels if data.theory_computed else ())),
            loc="upper right",
            bbox=(0.98, 0.98),
        )
        errors = data.standard_error
        displayed = (
            np.where(np.isfinite(errors) & (errors >= 0), errors, np.nan)
            if self.show_uncertainty and np.any(np.isfinite(errors))
            else None
        )
        if not self.xlim:
            self.xlim = (float(data.epsilon_over_d[0]), float(data.epsilon_over_d[-1]))
        visible = (data.epsilon_over_d >= self.xlim[0]) & (
            data.epsilon_over_d <= self.xlim[1]
        )
        theory_visible = (data.theory_epsilon_over_d >= self.xlim[0]) & (
            data.theory_epsilon_over_d <= self.xlim[1]
        )
        extents = [data.connected_correlation[visible]]
        if displayed is not None:
            extents.extend(
                (
                    (data.connected_correlation - displayed)[visible],
                    (data.connected_correlation + displayed)[visible],
                )
            )
        if data.theory_computed:
            extents.append(references[:, theory_visible])
        _configure_axes(
            self,
            extents=extents,
            references=references[:, theory_visible] if data.theory_computed else None,
        )
        self.build_figure()
        handles = []
        if data.theory_computed:
            for index, color, style in ((0, "#0072B2", "--"), (1, "#D54300", "-.")):
                self.draw_curve(
                    data.theory_epsilon_over_d,
                    references[index],
                    color=color,
                    alpha=1.0,
                    width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
                    zorder=2,
                    label=labels[index],
                    style=style,
                )
                handles.append(self.ax.lines[-1])
        measured = self.draw_measurement(
            data.epsilon_over_d,
            data.connected_correlation,
            displayed,
            label=self.legend.labels[0],
        )
        self.legend.handles = (measured, *handles)
        self._rendered_legend.handles = self.legend.handles
        self.ax.minorticks_off()
        self.finish_plot(path)
