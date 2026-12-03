import dataclasses
from typing import override

import numpy as np

from ..base_plot import MONTE_CARLO_MARKER_SIZE
from ..resonance_statistics.complex_energy_histogram import ComplexEnergyHistogramPlot
from .weisskopf_estimate import WeisskopfEstimateData


@dataclasses.dataclass(kw_only=True, eq=False)
class ResonanceWeisskopfPlot(ComplexEnergyHistogramPlot):
    weisskopf_data: WeisskopfEstimateData

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.data.unfolding != "raw" or self.weisskopf_data.unfolding != "raw":
            raise ValueError("Resonance/Weisskopf overlays require raw data.")

    @override
    def draw_overlays(self) -> None:
        super().draw_overlays()
        data = self.weisskopf_data
        label = "Weisskopf estimate (Monte Carlo)"
        valid = np.isfinite(data.weisskopf_estimate) & (data.weisskopf_estimate > 0)
        errors = data.weisskopf_estimate_standard_error[valid]
        displayed_errors = None
        if self.show_uncertainty and np.any(np.isfinite(errors) & (errors >= 0)):
            displayed_errors = np.where(
                np.isfinite(errors) & (errors >= 0), errors, np.nan
            )
        points = self.ax.errorbar(
            data.energies[valid] / self.compound.ensemble.spectral_radius,
            data.weisskopf_estimate[valid],
            yerr=displayed_errors,
            fmt="o",
            linestyle="none",
            color="White",
            markeredgecolor="Black",
            markeredgewidth=0.5,
            markersize=MONTE_CARLO_MARKER_SIZE,
            capsize=3,
            elinewidth=1,
            zorder=4,
            label=label,
        )
        self._rendered_legend.handles = (*self._rendered_legend.handles, points)
        self._rendered_legend.labels = (*self._rendered_legend.labels, label)
