import dataclasses
from pathlib import Path
from typing import Literal, override

import numpy as np

from ....naming import format_number
from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH
from ...coupling_sweep_plot import CouplingPlot
from ...plot_legend import PlotLegend
from .._weisskopf_plotting import (
    REFERENCE_NAMES,
    _configure_axes,
    _format_center_energy,
)
from .scattering_correlations_data import ScatteringCorrelationsData


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ScatteringCorrelationsPlot(CouplingPlot[ScatteringCorrelationsData]):
    component_index: int = 0
    part: Literal["real", "imag"] = "real"

    @property
    @override
    def _needs_ylim_padding(self) -> bool:
        return False

    @property
    @override
    def file_name(self) -> str:
        suffix = "_".join(
            str(i) for i in self.data.correlation_indices[self.component_index]
        )
        return f"{self.data.file_name}_{suffix}_{self.part}_plot"

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        data, i = self.data, self.component_index
        if self.part not in ("real", "imag"):
            raise ValueError("`part` must be 'real' or 'imag'.")
        if not 0 <= i < len(data.correlation_indices):
            raise ValueError("`component_index` is outside the requested correlations.")
        if self.part == "real":
            values = data.connected_correlation[i].real
            references = data.theory_correlation[:, i].real
            errors = data.real_standard_error[i]
            symbol = r"\Lambda\,\operatorname{Re}"
        else:
            values = -data.connected_correlation[i].imag
            references = -data.theory_correlation[:, i].imag
            errors = data.imag_standard_error[i]
            symbol = r"-\Lambda\,\operatorname{Im}"
        scale = data.num_open_channels
        values, references, errors = scale * values, scale * references, scale * errors
        shown_errors = (
            np.where(np.isfinite(errors) & (errors >= 0), errors, np.nan)
            if self.show_uncertainty and np.any(np.isfinite(errors) & (errors >= 0))
            else None
        )
        a, b, c, d = data.correlation_indices[i]
        label = rf"C_{{{a}{b};{c}{d}}}"
        self.axes.xlabel = r"$\varepsilon/\Gamma_{\mathrm{W}}$"
        self.axes.ylabel = rf"${symbol}\,{label}(\varepsilon)$"
        title = (
            f"Scattering Correlations $E = {_format_center_energy(data.center_energy)}$"
        )
        if data.absorption:
            title += rf", $\gamma={format_number(data.absorption)}$"
        self.axes.title = self.simulation_title(title)
        extents = [values]
        if data.theory_computed:
            extents.append(references)
        if shown_errors is not None:
            extents += [values - shown_errors, values + shown_errors]
        _configure_axes(
            self,
            extents=extents,
            references=references if data.theory_computed else None,
        )
        self.build_figure()
        self.ax.minorticks_off()
        handles = []
        if data.theory_computed:
            for theory, color, style in ((0, "#0072B2", "--"), (1, "#D54300", "-.")):
                handles.append(
                    self.ax.plot(
                        data.theory_epsilon_over_gamma_w,
                        references[theory],
                        color=color,
                        linestyle=style,
                        linewidth=ENSEMBLE_AVERAGED_CURVE_WIDTH,
                        zorder=2,
                        label=REFERENCE_NAMES[theory],
                    )[0]
                )
        point_label = self.monte_carlo_label()
        points = self.draw_measurement(
            data.epsilon_over_gamma_w, values, shown_errors, label=point_label, zorder=3
        )
        self.legend = PlotLegend(
            labels=(point_label, *(REFERENCE_NAMES if data.theory_computed else ())),
            handles=(points, *handles),
            loc="upper right",
            bbox=(0.98, 0.98),
        )
        self._rendered_legend = dataclasses.replace(self.legend)
        self.finish_plot(path)
