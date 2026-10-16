import dataclasses
from typing import ClassVar

from ...form_factors import FormFactorsPlot, UnfoldedFormFactorsPlot


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class SpectralFormFactorsPlot(FormFactorsPlot):
    _title_prefix: ClassVar[str] = "Spectral Form Factors"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpectralFormFactorsPlot(UnfoldedFormFactorsPlot):
    _title_prefix: ClassVar[str] = "Spectral Form Factors"
