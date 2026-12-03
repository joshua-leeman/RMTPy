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
from ..scattering_correlations import ScatteringCorrelationsData


@dataclasses.dataclass(kw_only=True, eq=False)
class ScatteringFluctuationsPlot(CouplingPlot[ScatteringCorrelationsData]):
    observable: Literal["cross_section", "non_gaussian"]
    component_index: int = 0

    @property
    @override
    def _needs_ylim_padding(self) -> bool:
        return False

    @property
    @override
    def file_name(self) -> str:
        suffix = "_".join(
            str(i) for i in self.data.inelastic_indices[self.component_index]
        )
        return f"{self.data.file_name}_{suffix}_{self.observable}_plot"

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        data, i = self.data, self.component_index
        if not 0 <= i < len(data.inelastic_indices):
            raise ValueError("Component index is outside the selected observables.")
        a, b = data.inelastic_indices[i]
        curves = []
        scale = data.num_open_channels**2
        if self.observable == "cross_section":
            values = scale * data.cross_section_correlation[i]
            errors = scale * data.cross_section_standard_error[i]
            if data.theory_computed:
                curves = [
                    (
                        scale * data.theory_cross_section_correlation[t, i],
                        color,
                        style,
                        name + " Gaussian approx.",
                    )
                    for t, name, color, style in (
                        (0, REFERENCE_NAMES[0], "#0072B2", "--"),
                        (1, REFERENCE_NAMES[1], "#D54300", "-."),
                    )
                ]
            title, symbol = "Cross-section Autocorrelation", r"C_\sigma(\varepsilon)"
        elif self.observable == "non_gaussian":
            values = scale * data.non_gaussian_residual[i]
            errors = scale * data.non_gaussian_standard_error[i]
            curves = [
                (
                    np.zeros(len(data.theory_epsilon_over_gamma_w)),
                    "#0072B2",
                    "--",
                    "Gaussian reference",
                )
            ]
            title, symbol = "Non-Gaussian Residual", r"\delta_4(\varepsilon)"
        else:
            raise ValueError("Unknown scattering observable.")
        self.axes.xlabel = r"$\varepsilon/\Gamma_{\mathrm{W}}$"
        self.axes.ylabel = rf"$\Lambda^2\,{symbol}$"
        title += rf" $(a,b)=({a},{b})$ $E = {_format_center_energy(data.center_energy)}$"
        if data.absorption:
            title += rf", $\gamma={format_number(data.absorption)}$"
        self.axes.title = self.simulation_title(title)
        shown_errors = (
            np.where(np.isfinite(errors) & (errors >= 0), errors, np.nan)
            if self.show_uncertainty and np.any(np.isfinite(errors) & (errors >= 0))
            else None
        )
        extents = [values, *(curve for curve, *_ in curves)]
        if shown_errors is not None:
            extents += [values - shown_errors, values + shown_errors]
        _configure_axes(
            self,
            extents=extents,
            references=np.array([curve for curve, *_ in curves])
            if self.observable == "cross_section" and data.theory_computed
            else None,
            residual=self.observable == "non_gaussian",
        )
        self.build_figure()
        self.ax.minorticks_off()
        handles = [
            self.ax.plot(
                data.theory_epsilon_over_gamma_w,
                curve,
                color=color,
                linestyle=style,
                linewidth=ENSEMBLE_AVERAGED_CURVE_WIDTH,
                zorder=2,
                label=label,
            )[0]
            for curve, color, style, label in curves
        ]
        available = np.isfinite(values)
        point_label = self.monte_carlo_label()
        points = self.draw_measurement(
            data.epsilon_over_gamma_w[available],
            values[available],
            shown_errors[available] if shown_errors is not None else None,
            label=point_label,
            zorder=3,
        )
        self.legend = PlotLegend(
            labels=(point_label, *(label for *_, label in curves)),
            handles=(points, *handles),
            loc="upper right",
            bbox=(0.98, 0.98),
        )
        self._rendered_legend = dataclasses.replace(self.legend)
        self.finish_plot(path)
