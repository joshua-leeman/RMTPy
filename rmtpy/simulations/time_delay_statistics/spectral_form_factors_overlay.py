from functools import cached_property
from pathlib import Path
from typing import cast

import attrs

from ...ensembles import ManyBodyEnsemble
from ...serialization import json_value
from ..enums import ExecutionState
from ..form_factors import FormFactorsData, FormFactorsPlot
from ..histograms import Histogram
from ..spectral_statistics import (
    SpectralStatisticsSimulation,
    load_spectral_statistics_simulation,
)
from ..spectral_statistics.spectral_form_factors import (
    SpectralFormFactorsPlot,
    UnfoldedSpectralFormFactorsPlot,
)

type UnfoldingKey = tuple[str, int | None]


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SpectralFormFactorsOverlay:
    simulation: SpectralStatisticsSimulation = attrs.field(repr=False)

    def __attrs_post_init__(self) -> None:
        if self.simulation.execution_state is not ExecutionState.COMPLETE:
            raise ValueError("Spectral-statistics simulation output is not complete.")

    @classmethod
    def from_directory(
        cls,
        *,
        directory: str | Path,
        ensemble: ManyBodyEnsemble,
    ) -> SpectralFormFactorsOverlay:
        simulation = load_spectral_statistics_simulation(directory=directory)
        expected_configuration = cls._configuration_without_seed(ensemble)
        saved_configuration = cls._configuration_without_seed(simulation.ensemble)
        if saved_configuration != expected_configuration:
            raise ValueError(
                "Spectral-statistics ensemble configuration does not match the "
                + "time-delay ensemble configuration.",
            )

        return cls(simulation=simulation)

    @cached_property
    def form_factors(self) -> dict[UnfoldingKey, FormFactorsData]:
        data = (
            self.simulation.raw_buffers.form_factors,
            self.simulation.wgt_unfolded_buffers.form_factors,
            *(buffers.form_factors for buffers in self.simulation.var_unfolded_buffers),
        )
        indexed = {(item.unfolding, item.polynomial_degree): item for item in data}
        if len(indexed) != len(data):
            raise ValueError("Spectral form-factor variants are duplicated.")

        return indexed

    def plot_for(self, data: Histogram) -> FormFactorsPlot:
        form_factors = self.validate(data)
        key = (data.unfolding, data.polynomial_degree)
        plot_cls = (
            SpectralFormFactorsPlot
            if key[0] == "raw"
            else UnfoldedSpectralFormFactorsPlot
        )

        return plot_cls(data=form_factors, context=self.simulation.manifest)

    def validate(self, data: Histogram) -> FormFactorsData:
        key = (data.unfolding, data.polynomial_degree)
        try:
            form_factors = self.form_factors[key]
        except KeyError as exc:
            raise ValueError(f"Spectral form-factor variant {key!r} is missing.") from exc

        time_support = (data.bins[0], data.bins[-1])
        form_factor_support = (form_factors.times[0], form_factors.times[-1])
        if max(time_support[0], form_factor_support[0]) >= min(
            time_support[1], form_factor_support[1]
        ):
            raise ValueError(
                "Spectral form-factor and time-delay ranges do not overlap.",
            )

        return form_factors

    @staticmethod
    def _configuration_without_seed(ensemble: ManyBodyEnsemble) -> dict[str, object]:
        configuration = json_value(ensemble)
        if not isinstance(configuration, dict):
            raise TypeError("Ensemble configuration is malformed.")

        configuration = cast(dict[str, object], configuration)
        parameters = configuration.get("parameters")
        if not isinstance(parameters, dict):
            raise TypeError("Ensemble configuration parameters are malformed.")
        if "seed" not in parameters:
            raise ValueError("Ensemble configuration is missing `seed`.")

        comparable_parameters = dict(cast(dict[str, object], parameters))
        del comparable_parameters["seed"], comparable_parameters["stream"]

        return {**configuration, "parameters": comparable_parameters}
