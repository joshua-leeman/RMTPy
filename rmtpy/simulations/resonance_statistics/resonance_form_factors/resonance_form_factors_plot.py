import dataclasses
from typing import override

from ...base_plot import format_coupling_label
from ...form_factors.form_factors_plot import (
    FormFactorsPlot,
    UnfoldedFormFactorsPlot,
)


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class ResonanceFormFactorsPlot(FormFactorsPlot):
    @property
    @override
    def _title(self) -> str:
        return (
            "RFFs: "
            + self.ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{format_coupling_label(self.compound)}}}"
        )


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceFormFactorsPlot(UnfoldedFormFactorsPlot):
    @property
    @override
    def _title(self) -> str:
        return (
            f"{self.unfolding_label} RFFs: "
            + self.ensemble.to_latex
            + f", $N_\\text{{f}} = {{{self.compound.num_free_complex_fermions}}}$"
            + f", {{{format_coupling_label(self.compound)}}}"
        )
