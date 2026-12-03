from pathlib import Path
from typing import Literal, cast

import attrs
import numpy as np

from rmtpy.ensembles import SYK, ManyBodyEnsemble
from rmtpy.simulations import SpectralStatisticsSimulation
from rmtpy.simulations.cdo_estimate import CDOEstimateData
from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data import (
    CDOFormFactor,
    RealSeries,
)
from rmtpy.simulations.cdo_estimate.spectral_form_factors_references import (
    SpectralReference,
    _physical_configuration,
)
from rmtpy.simulations.form_factors import FormFactorsData


def state_moments(
    *,
    dimension: int,
    survival_probability: RealSeries,
    survival_cross_products: RealSeries,
    realizs: int,
) -> CDOEstimateData:
    probabilities = survival_probability
    populations = np.broadcast_to(
        (1 - probabilities) / (dimension - 1), (dimension, len(probabilities))
    ).copy()
    populations[0] = probabilities
    data = CDOEstimateData(
        dimension=dimension,
        num_times=len(probabilities),
        populations=populations,
        survival_cross_products=survival_cross_products,
        realizs=realizs,
    )
    data.compute_statistics()
    return data


def reference_curve(beta: int, values: RealSeries, errors: RealSeries) -> CDOFormFactor:
    return CDOFormFactor(
        role="ensemble",
        label="input",
        dyson_index=beta,
        form_factor=values,
        standard_error=errors,
    )


def prepared_data(state: CDOEstimateData) -> CDOEstimateData:
    state.bind_form_factors(
        tuple(
            CDOFormFactor(
                role=cast(Literal["ensemble", "GOE", "GUE", "GSE"], role),
                label=role,
                dyson_index=beta,
                form_factor=np.full(state.num_times, 0.5),
                standard_error=np.zeros(state.num_times),
            )
            for role, beta in (("ensemble", 2), ("GOE", 1), ("GUE", 2), ("GSE", 4))
        )
    )
    return state


def reference_for(ensemble: ManyBodyEnsemble) -> SpectralReference:
    spectral = SpectralStatisticsSimulation(
        ensemble=attrs.evolve(ensemble, seed=7451), realizs=2
    )
    spectral.execute()
    factors = {
        (data.unfolding, data.polynomial_degree): data
        for data in spectral
        if isinstance(data, FormFactorsData) and data.gaussian_window_width is None
    }
    reference = SpectralReference(
        label=type(ensemble).initialism,
        dyson_index=ensemble.dyson_index,
        directory=Path("/private/tmp/cdo-test-reference"),
        configuration=_physical_configuration(ensemble),
        unfoldings=tuple(factors),
    )
    object.__setattr__(reference, "form_factors", factors)
    return reference


def chosen_ensemble(*, degree: int = 2) -> SYK:
    return SYK(num_majoranas=8, q=4, seed=23, max_spectral_polynomial_degree=degree)


def save_spectral(
    root: Path,
    ensemble: ManyBodyEnsemble,
    *,
    realizs: int = 3,
    completion_time: str | None = None,
) -> Path:
    simulation = SpectralStatisticsSimulation(ensemble=ensemble, realizs=realizs)
    simulation.execute()
    if completion_time is not None:
        simulation.manifest.execution["execution_time"] = completion_time
    return simulation.save(root)
