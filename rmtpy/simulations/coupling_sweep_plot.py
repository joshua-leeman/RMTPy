import dataclasses
from abc import ABC
from functools import cached_property
from typing import cast

import attrs

from ..compounds import CompoundEnsemble
from .base_data import Data
from .base_plot import Plot
from .coupling_sweep import CouplingResult


@dataclasses.dataclass(kw_only=True, eq=False)
class CouplingPlot[PlotData: Data](Plot[PlotData], ABC):
    @cached_property
    def compound(self) -> CompoundEnsemble:
        baseline = self.store_manifest_arg("compound", CompoundEnsemble)
        return attrs.evolve(
            baseline, couplings=self.coupling_multiplier * baseline.couplings
        )

    @property
    def coupling_multiplier(self) -> float:
        return cast(CouplingResult, cast(object, self.data)).coupling_multiplier
