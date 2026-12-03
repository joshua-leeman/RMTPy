import dataclasses
from typing import override

from ...base_plot import CoefficientsHistogramPlot
from .resonance_coefficients_histogram_data import ResonanceCoefficientsHistogram


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceCoefficientsHistogramPlot(
    CoefficientsHistogramPlot[ResonanceCoefficientsHistogram]
):
    histogram_color: str = "OrangeRed"

    @property
    @override
    def _histogram_title(self) -> str:
        return "Resonance Coefficient PDF"
