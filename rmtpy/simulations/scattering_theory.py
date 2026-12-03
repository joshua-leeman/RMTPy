from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, cast

import attrs
import numpy as np

from ..compounds import CompoundEnsemble
from ..scattering import (
    VWZ,
    ChannelIndices,
    ComplexSeries,
    CorrelationGridResult,
    GUECorrelation,
    RealSeries,
)
from .base_data import Data
from .coupling_sweep import normalize_coupling_multipliers
from .transmission_coefficients.transmission_coefficients_theory import (
    predict_transmission,
)
from .transmission_coefficients.transmission_prediction import TransmissionPrediction


@dataclass(frozen=True)
class ScatteringTheoryInputs:
    prediction: TransmissionPrediction
    energy: float

    @property
    def mean_s(self) -> ComplexSeries:
        return cast(ComplexSeries, self.prediction.mean_scattering_amplitudes[:, 0])

    @property
    def transmissions(self) -> RealSeries:
        return cast(RealSeries, self.prediction.transmission_coefficients[:, 0])


class _StoredScatteringInputs(Protocol):
    theory_mean_s: np.ndarray
    theory_transmission_coefficients: np.ndarray
    theory_transmission_diagnostics: np.ndarray
    theory_backend: str
    theory_model_identifier: str


def stored_scattering_inputs(
    data: Data, index: int | None = None
) -> ScatteringTheoryInputs:
    if not getattr(data, "transmission_theory_computed", False):
        raise ValueError(
            "Scattering correlations require completed transmission references."
        )
    reference = cast(_StoredScatteringInputs, cast(object, data))
    means = reference.theory_mean_s
    transmissions = reference.theory_transmission_coefficients
    diagnostics = reference.theory_transmission_diagnostics
    if index is not None:
        means, transmissions, diagnostics = (
            means[index],
            transmissions[index],
            diagnostics[index],
        )
    return ScatteringTheoryInputs(
        prediction=TransmissionPrediction(
            mean_scattering_amplitudes=means[:, None],
            transmission_coefficients=transmissions[:, None],
            diagnostics=diagnostics[None, :],
            backend=reference.theory_backend,
            model_identifier=reference.theory_model_identifier,
        ),
        energy=float(getattr(data, "theory_reference_energy", 0.0)),
    )


def predict_scattering_inputs(
    *,
    compound: CompoundEnsemble,
    coupling_multiplier: float = 1.0,
    center_energy: float = 0.0,
) -> ScatteringTheoryInputs:
    multiplier = normalize_coupling_multipliers(coupling_multiplier)[0]
    energy = float(center_energy)
    if not np.isfinite(energy):
        raise ValueError("The theoretical midpoint must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        couplings = multiplier * compound.couplings
    if not np.all(np.isfinite(couplings)):
        raise ValueError("Effective theoretical couplings must be finite.")
    effective = attrs.evolve(compound, couplings=couplings)
    prediction = predict_transmission(
        energies=np.array([energy]),
        compound=effective,
    )
    return ScatteringTheoryInputs(prediction=prediction, energy=energy)


def evaluate_scattering_correlations(
    *,
    inputs: ScatteringTheoryInputs,
    epsilon_over_d: Iterable[float],
    correlation_indices: Iterable[ChannelIndices],
    absorption: float = 0.0,
    inner_order: int = 64,
    inner_mode: str = "auto",
    max_inner_order: int | None = None,
    on_nonconvergence: str = "warn",
    atol: float = 1e-7,
    rtol: float = 1e-6,
) -> tuple[CorrelationGridResult, CorrelationGridResult]:
    grid, components = tuple(epsilon_over_d), tuple(correlation_indices)
    results: list[CorrelationGridResult] = []
    for model_cls in (VWZ, GUECorrelation):
        model = model_cls(
            transmissions=inputs.transmissions,
            mean_s=inputs.mean_s,
            absorption=absorption,
            inner_order=inner_order,
            inner_mode=inner_mode,
            max_inner_order=max_inner_order,
            on_nonconvergence=on_nonconvergence,
        )
        try:
            results.append(model.correlations(grid, components, atol=atol, rtol=rtol))
        finally:
            model.clear_cache()
    return results[0], results[1]
