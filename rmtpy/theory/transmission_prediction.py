from dataclasses import dataclass

import numpy as np

MODEL_IDENTIFIER: str = "ensemble-transmission-v5"
DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "residual",
    "imaginary_energy_over_radius",
    "cf_depth",
    "regularization_change",
    "cf_change",
    "nonlinear_iterations",
    "generator_variance_over_radius_squared",
    "weight_second_moment_over_radius_squared",
)
THEORY_BACKENDS: tuple[str, ...] = (
    "pending",
    "semicircle-optical",
    "gaussian-finite-opening",
    "poisson-groups",
    "fock-diagonal",
    "fermion-number",
    "clifford-blocks",
    "diagonal",
)


@dataclass(frozen=True)
class TransmissionPrediction:
    mean_scattering_amplitudes: np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]
    transmission_coefficients: np.ndarray[tuple[int, ...], np.dtype[np.floating]]
    diagnostics: np.ndarray[tuple[int, ...], np.dtype[np.floating]]
    backend: str
    model_identifier: str = MODEL_IDENTIFIER


def transmission_theory_label(backend: str) -> str:
    if backend == "gaussian-finite-opening":
        return "Finite-opening Gaussian approx."
    return (
        "Semicircle optical theory"
        if backend == "semicircle-optical"
        else "Self-consistent approx."
    )
