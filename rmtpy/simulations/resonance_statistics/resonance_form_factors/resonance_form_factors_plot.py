import dataclasses
from typing import ClassVar

from ...form_factors import FormFactorsPlot, UnfoldedFormFactorsPlot


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceFormFactorsPlot(FormFactorsPlot):
    _title_prefix: ClassVar[str] = "RFFs"


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceFormFactorsPlot(UnfoldedFormFactorsPlot):
    _title_prefix: ClassVar[str] = "RFFs"
