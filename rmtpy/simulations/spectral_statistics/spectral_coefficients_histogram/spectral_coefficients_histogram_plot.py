import dataclasses
from typing import override

from ...base_plot import CoefficientsHistogramPlot
from .spectral_coefficients_histogram_data import SpectralCoefficientsHistogram


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class SpectralCoefficientsHistogramPlot(
    CoefficientsHistogramPlot[SpectralCoefficientsHistogram]
):
    histogram_color: str = "RoyalBlue"

    @property
    @override
    def _histogram_title(self) -> str:
        return "Spectral Coefficient PDF"
