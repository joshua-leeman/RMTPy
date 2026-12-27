from dataclasses import replace

import numpy as np

from ..families.resonances import coordinates
from ..plans import ensemble_for
from ..records import TransmissionResult, digest
from ..simulations.scattering_theory import (
    ScatteringTheoryInputs,
    evaluate_scattering_correlations,
)
from .transmission import predict_contacts
from .transmission_prediction import DIAGNOSTIC_COLUMNS


def _equal_energy(prediction, energies, pairs, settings, values, details):
    if not pairs:
        raise ValueError("Specify measured pairs for a zero-gap comparison")
    unique = tuple(dict.fromkeys(pairs))
    order = [unique.index(pair) for pair in pairs]
    branches = []
    for i, energy in enumerate(energies):
        column = slice(i, i + 1)
        inputs = ScatteringTheoryInputs(
            prediction=replace(
                prediction,
                mean_scattering_amplitudes=prediction.mean_scattering_amplitudes[
                    :, column
                ],
                transmission_coefficients=prediction.transmission_coefficients[:, column],
                diagnostics=prediction.diagnostics[column],
            ),
            energy=energy,
        )
        branches.append(
            evaluate_scattering_correlations(
                inputs=inputs,
                epsilon_over_d=[0.0],
                correlation_indices=unique,
                **settings,
            )
        )
    details.update(
        branches=["VWZ", "GUE"],
        accuracy=settings,
        messages=[
            [[results[b].messages[p][0] for p in order] for results in branches]
            for b in range(2)
        ],
        evaluations=[
            [int(results[b].inner_evaluations) for results in branches] for b in range(2)
        ],
        orders=[[int(results[b].inner_order) for results in branches] for b in range(2)],
    )
    for field in (
        "value",
        "outer_error",
        "inner_error_estimate",
        "accuracy_status",
        "inner_order_used",
    ):
        name = "cov" if field == "value" else field
        values[name] = np.array(
            [
                [getattr(results[b], field)[order, 0] for results in branches]
                for b in range(2)
            ]
        )
        details["axes"][name] = ["branch", "energy", "pair"]


def calculate(
    plan, *, law, opening, energies=None, zero_gap=False, pairs=None, **accuracy
):
    pairs = plan.pairs if pairs is None else tuple(map(tuple, pairs))
    if type(opening) is not int or not 0 <= opening < len(plan.multipliers):
        raise ValueError("Select a physical opening by position")
    if type(zero_gap) is not bool or (accuracy and not zero_gap):
        raise ValueError("Specify accuracy options only for a zero-gap comparison")
    defaults = dict(
        inner_order=64,
        inner_mode="auto",
        max_inner_order=None,
        on_nonconvergence="warn",
        atol=1e-7,
        rtol=1e-6,
    )
    if accuracy.keys() - defaults.keys():
        raise ValueError("Only integration controls apply to lossless zero-gap theory")
    multiplier = plan.multipliers[opening]
    probes = coordinates(plan.energies if energies is None else energies).astype(float)
    theory = predict_contacts(
        ensemble=plan.generation,
        contacts=plan.contacts,
        multiplier=multiplier,
        energies=probes,
        reference_model=law,
    )
    t = theory.transmission_coefficients.T
    mean = theory.mean_scattering_amplitudes.T
    if not np.isfinite(mean).all() or not np.all((t >= 0) & (t <= 1)):
        raise ValueError("Transmission comparison outside the model domain")
    escape = t.sum(axis=1) / (2 * np.pi)
    density = ensemble_for(plan.generation).spectral_density.weight_pdf(probes)
    with np.errstate(all="ignore"):
        spacing = (1 / plan.dimension) / density
        spacing = np.where((spacing > 0) & np.isfinite(spacing), spacing, np.nan)
        width = escape * spacing
        moldauer = -np.log1p(-t).sum(axis=1) / (2 * np.pi)
    values = dict(
        T=t,
        mean=mean,
        escape=escape,
        spacing=spacing,
        width=width,
        moldauer=moldauer,
        diagnostics=theory.diagnostics,
    )
    details = dict(
        opening=opening,
        multiplier=multiplier,
        backend=theory.backend,
        model=theory.model_identifier,
        reference_model=law,
        contact_digest=digest(plan.contacts.record),
        labels=plan.contacts.labels,
        pairs=pairs,
        level_count=plan.dimension,
        multiplicity=plan.generation.multiplicity,
        spacing_reference="ensemble weight pdf at each probe",
        diagnostics=DIAGNOSTIC_COLUMNS,
        axes=dict(
            T=["energy", "channel"],
            mean=["energy", "channel"],
            escape=["energy"],
            spacing=["energy"],
            width=["energy"],
            moldauer=["energy"],
            diagnostics=["energy", "diagnostic"],
        ),
        units=dict(
            escape="spacings",
            moldauer="spacings",
            spacing="E",
            width="E",
            diagnostics="per-field",
        ),
        reasons=dict(
            spacing="no_local_density", width="no_local_density", moldauer="divergent"
        ),
    )
    if zero_gap:
        _equal_energy(theory, probes, pairs, defaults | accuracy, values, details)
    return values, details, probes


def predict(run, *, law, opening, energies=None, zero_gap=False, **accuracy):
    plan = run.plan
    if "pairs" in accuracy:
        raise ValueError("Use measured channel pairs")
    values, details, probes = calculate(
        plan, law=law, opening=opening, energies=energies, zero_gap=zero_gap, **accuracy
    )
    return TransmissionResult(
        parent_id=run.id,
        membership=run.membership,
        generation=plan.generation,
        retained=int(run.valid.sum()),
        times=probes,
        kind="transmission_prediction",
        method=law,
        details=details,
        values=values,
        time_unit="E",
    )
