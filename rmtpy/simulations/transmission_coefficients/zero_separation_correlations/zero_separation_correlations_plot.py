import dataclasses
from pathlib import Path
from typing import Literal, override

import numpy as np

from ...base_plot import ENSEMBLE_AVERAGED_CURVE_WIDTH
from ...correlation_plotting import configure_correlation_y_axis
from ...coupling_sweep_plot import CouplingPlot
from ...plot_axes import PlotAxes
from ...plot_legend import PlotLegend
from ..transmission_coefficients.transmission_coefficients_plot import (
    TransmissionCoefficientsAxes,
)
from .zero_separation_correlations_data import ZeroSeparationCorrelationsData


def _create_axes() -> PlotAxes:
    return dataclasses.replace(
        TransmissionCoefficientsAxes(), yticks=(), ytick_labels=(), yticks_minor=()
    )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ZeroSeparationCorrelationsPlot(CouplingPlot[ZeroSeparationCorrelationsData]):
    component_index: int = 0
    part: Literal["real", "imag"] = "real"
    axes: PlotAxes = dataclasses.field(default_factory=_create_axes)

    @property
    @override
    def file_name(self) -> str:
        suffix = "_".join(
            str(index) for index in self.data.correlation_indices[self.component_index]
        )
        return f"{self.data.file_name}_{suffix}_{self.part}_plot"

    def set_derived_attributes(self) -> None:
        if self._derived_attributes_are_set:
            return
        ensemble = self.compound.ensemble
        radius = ensemble.spectral_radius
        center = sum(ensemble.spectral_support) / 2
        self.scale_limits_and_ticks(
            x=lambda value: value * radius + center, x_label_scale=radius
        )
        if not self.xlim:
            self.xlim: tuple[float, ...] = ensemble.spectral_density.plot_range
        self.axes.xticks_minor = tuple(
            tick
            for tick in self.axes.xticks_minor
            if self.xlim[0] <= tick <= self.xlim[1]
        )
        a, b, c, d = self.data.correlation_indices[self.component_index]
        symbol = r"\operatorname{Re}" if self.part == "real" else r"\operatorname{Im}"
        self.axes.ylabel = rf"$\Lambda\,{symbol}\,C_{{{a}{b};{c}{d}}}(0;E)$"
        self.axes.title = self.simulation_title("Scattering Correlations")
        self._derived_attributes_are_set: bool = True

    @override
    def plot(self, path: str | Path) -> None:
        _ = self._custom_ylim
        if self.part not in ("real", "imag"):
            raise ValueError("`part` must be 'real' or 'imag'.")
        if not 0 <= self.component_index < len(self.data.correlation_indices):
            raise ValueError("`component_index` is outside the requested correlations.")
        self.set_derived_attributes()
        data = self.data
        if self.part == "real":
            values = data.connected_correlation[self.component_index, :].real
            references = data.theory_correlation[:, self.component_index, :].real
            errors = data.real_standard_error[self.component_index, :]
        else:
            values = data.connected_correlation[self.component_index, :].imag
            references = data.theory_correlation[:, self.component_index, :].imag
            errors = data.imag_standard_error[self.component_index, :]
        axis_references = references if data.theory_computed else None
        scale = data.num_open_channels
        values = scale * values
        references = scale * references
        errors = scale * errors
        displayed_errors = None
        if self.show_uncertainty and np.any(np.isfinite(errors) & (errors >= 0)):
            displayed_errors = np.where(
                np.isfinite(errors) & (errors >= 0), errors, np.nan
            )
        measured_label = self.monte_carlo_label()
        self.legend: PlotLegend = PlotLegend(
            labels=(
                measured_label,
                "GOE",
                "GUE",
            )
            if data.theory_computed
            else (measured_label,),
            loc="upper right",
            bbox=(0.98, 0.98),
        )
        extents = [values]
        if data.theory_computed:
            extents.append(references.ravel())
        if displayed_errors is not None:
            extents.extend((values - displayed_errors, values + displayed_errors))
        self.ylim = configure_correlation_y_axis(
            self.axes,
            extents=extents,
            references=axis_references,
            ylim=self.ylim if self._custom_ylim else (),
        )
        self.build_figure()
        measured = self.draw_measurement(
            data.energies, values, displayed_errors, label=measured_label
        )
        if data.theory_computed:
            for index, color, style, label in (
                (0, "#0072B2", "--", "GOE"),
                (1, "#D54300", "-.", "GUE"),
            ):
                self.draw_curve(
                    data.theory_energies,
                    references[index],
                    color=color,
                    alpha=1.0,
                    width=ENSEMBLE_AVERAGED_CURVE_WIDTH,
                    zorder=2,
                    label=label,
                    style=style,
                )
        self.legend.handles = (
            (measured, self.ax.lines[-2], self.ax.lines[-1])
            if data.theory_computed
            else (measured,)
        )
        self._rendered_legend: PlotLegend = dataclasses.replace(self.legend)
        self.finish_plot(path)
