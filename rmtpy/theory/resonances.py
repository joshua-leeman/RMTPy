import numpy as np

from ..families.pole_statistics import endpoints, grid, result, select
from ..records import Run, TransmissionResult
from ..scattering import VWZ, EricsonCorrelation, GUECorrelation
from ..simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from ..simulations.resonance_statistics.width_references import (
    perfect_coupling_width_pdf,
    porter_thomas_width_pdf,
    width_reference_parameters,
)
from ..simulations.scattering_theory import predict_scattering_inputs
from ..store import attach, load
from .transmission_prediction import (
    DIAGNOSTIC_COLUMNS,
)


def physical_compound(plan, index):
    from .transmission import contact_compound

    multiplier = plan.multipliers[index]
    if not multiplier or not np.any(plan.contacts.norms):
        raise ValueError("Zero Weisskopf scale for a closed opening")
    return contact_compound(
        ensemble=plan.generation, contacts=plan.contacts, multiplier=multiplier
    )


def escape_scale(values):
    return values.sum(axis=0) / (2 * np.pi)


def weisskopf(compound, *, nodes=None, rtol=1e-3, max_evaluations=12801):
    if not 0 < rtol < np.inf or type(max_evaluations) is not int or max_evaluations < 3:
        raise ValueError("Specify positive interpolation tolerance and evaluation budget")
    if nodes is not None:
        nodes = grid(nodes, edges=True)
        low, high = compound.ensemble.spectral_support
        if nodes[0] > low or nodes[-1] < high:
            raise ValueError("The prediction grid must cover the physical support")
    ref = WeisskopfReference.compute(
        compound, initial_energies=nodes, rtol=rtol, max_evaluations=max_evaluations
    )
    t = ref.theory_transmission_coefficients
    if (t > 1).any() or not np.allclose(
        escape_scale(t), ref.theory_weisskopf_estimate, rtol=0, atol=0
    ):
        raise ValueError("Invalid transmission scale")
    with np.errstate(divide="ignore", invalid="ignore"):
        moldauer = -np.log1p(-t).sum(axis=0) / (2 * np.pi)
    data = dict(
        transmissions=t,
        mean_s=ref.theory_mean_scattering_amplitudes,
        diagnostics=ref.theory_diagnostics,
        weisskopf=ref.theory_weisskopf_estimate,
        moldauer=moldauer,
    )
    info = dict(
        model=ref.theory_model_identifier,
        backend=ref.theory_backend,
        source=ref.normalization_digest,
        interpolation=ref.normalization_method,
        tolerance=float(rtol),
        floor=ref.interpolation_floor,
        max_evaluations=max_evaluations,
        error_ratio=float(ref.theory_interpolation_error),
        rounds=int(ref.theory_refinement_rounds),
        intervals=int(ref.theory_checked_intervals),
        diagnostics=list(DIAGNOSTIC_COLUMNS),
        support=list(map(float, compound.ensemble.spectral_support)),
        axes=dict(
            transmissions=["channel", "energy"],
            mean_s=["channel", "energy"],
            diagnostics=["energy", "diagnostic"],
            weisskopf=["energy"],
            moldauer=["energy"],
        ),
    )
    return ref.theory_energies, data, info


def benchmarks(compound, *, widths):
    x = grid(widths)
    if np.any(x < 0):
        raise ValueError("Specify nonnegative widths")
    beta, channels, reason = width_reference_parameters(compound)
    if reason:
        raise ValueError(reason)
    strengths = compound.couplings[compound.couplings > 0]
    options = dict(beta=beta, channels=channels)
    if not np.all(strengths == strengths[0]):
        raise ValueError("The simple width benchmarks require equal active strengths")
    return (
        x,
        dict(
            weak=porter_thomas_width_pdf(x, **options),
            ideal=perfect_coupling_width_pdf(x, **options),
        ),
        dict(
            **options,
            interpretation="Invariant Gaussian weak and ideal coupling benchmarks only",
            ensemble=compound.ensemble.initialism,
        ),
    )


def delay_predictions(
    compound,
    *,
    separations,
    center=None,
    inner_order=64,
    atol=1e-7,
    rtol=1e-6,
    **accuracy,
):
    x = grid(separations)
    center, d, _ = endpoints(compound.ensemble, center, x)
    optical = predict_scattering_inputs(compound=compound, center_energy=center)
    data = dict(
        transmissions=optical.transmissions,
        mean_s=optical.mean_s,
        diagnostics=optical.prediction.diagnostics,
    )
    info = dict(
        center=center,
        spacing=d,
        model=optical.prediction.model_identifier,
        backend=optical.prediction.backend,
        inner_order=inner_order,
        atol=atol,
        rtol=rtol,
        accuracy=accuracy,
        messages={},
        evaluations={},
        reasons={},
    )
    for beta, cls in ((1, VWZ), (2, GUECorrelation)):
        for label, model in (
            (
                f"universal_{beta}",
                cls(
                    transmissions=optical.transmissions,
                    inner_order=inner_order,
                    **accuracy,
                ),
            ),
            (
                f"ericson_{beta}",
                EricsonCorrelation(transmissions=optical.transmissions, dyson_index=beta),
            ),
        ):
            curve = model.wigner_delay_correlations(x, atol=atol, rtol=rtol)
            data[label] = curve.value[0].real
            for field in (
                "outer_error",
                "inner_error_estimate",
                "accuracy_status",
                "inner_order_used",
            ):
                data[label + "_" + field] = getattr(curve, field)[0]
            info["messages"][label] = curve.messages[0]
            info["evaluations"][label] = int(curve.inner_evaluations)
            if any("diverges" in msg for group in curve.messages[0] for msg in group):
                info["reasons"][label] = "divergent_zero_gap"
    return x, data, info


def predict(run, *, law, opening, **options):
    rows = select(run, opening)
    compound = physical_compound(run.plan, opening)
    routine = {
        "weisskopf": weisskopf,
        "pole_width_benchmarks": benchmarks,
        "delay_references": delay_predictions,
    }[law]
    axis, values, info = routine(compound, **options)
    return result(
        run,
        opening,
        law,
        axis,
        values,
        details=info,
        retained=sum(int(p.valid) for p in rows),
        prediction=True,
        axis_unit="E" if law == "weisskopf" else "1",
    )


def compare_transmission(
    *,
    store,
    resonance_id,
    opening,
    transmission_id,
    estimate_id,
    prediction_id,
    transmission_opening,
):
    run = load(resonance_id, store=store)
    source = load(transmission_id, store=store)
    if not isinstance(run, Run) or run.plan.experiment != "resonances":
        raise ValueError("Specify the numerical resonance ID")
    if not isinstance(source, Run) or source.plan.experiment != "transmission":
        raise ValueError("Specify the numerical transmission ID")
    rows = select(run, opening)
    estimate = load(estimate_id, store=store)
    theory = load(prediction_id, store=store)
    for item, kind in ((estimate, "transmission"), (theory, "transmission_prediction")):
        if (
            not isinstance(item, TransmissionResult)
            or item.kind != kind
            or item.parent_id != source.id
        ):
            raise ValueError("Stale or incompatible transmission attachment")
    plan = source.plan
    i = transmission_opening
    if (
        theory.times.min() > estimate.times.min()
        or theory.times.max() < estimate.times.max()
    ):
        raise ValueError("Transmission theory must cover the measured energy range")
    if (
        type(i) is not int
        or i != theory.details["opening"]
        or plan.generation != run.plan.generation
    ):
        raise ValueError("Incompatible generation or physical opening")
    target = run.plan.contacts
    measured = plan.contacts
    if (
        measured.labels != target.labels
        or measured.channels != target.channels
        or any(
            measured.record.get(k) != target.record.get(k)
            for k in ("partners", "occupations")
        )
        or any(
            not np.array_equal(
                measured.column(a) * plan.multipliers[i],
                target.column(a) * run.plan.multipliers[opening],
            )
            for a in range(target.channels)
        )
    ):
        raise ValueError("Require matching physical contacts and signed strengths")
    data = dict(
        measured=estimate.values["escape"][0, i],
        measured_se=estimate.values["escape_se"][0, i],
        plugin=estimate.values["escape"][1, i],
        plugin_se=estimate.values["escape_se"][1, i],
        retained=estimate.values["retained"][i],
        theory_energies=theory.times,
        weisskopf=theory.values["escape"],
    )
    info = dict(
        reasons=dict(
            measured="insufficient_draws",
            measured_se="transmission_se_unresolved",
            plugin="insufficient_draws",
            plugin_se="transmission_se_unresolved",
        ),
        transmission_id=source.id,
        estimate_id=estimate.id,
        prediction_id=theory.id,
        resonance_id=run.id,
        transmission_opening=i,
        transmission_multiplier=plan.multipliers[i],
        model=theory.details["model"],
        backend=theory.details["backend"],
        realizations=len(source.rows),
        units=dict(theory_energies="E", retained="draws"),
        direction="transmission over resonance widths",
        uncertainty="separate measured series, no independent-difference assumption",
    )
    comparison = result(
        run,
        opening,
        "transmission_overlay",
        estimate.times,
        data,
        details=info,
        retained=sum(int(p.valid) for p in rows),
        prediction=True,
        axis_unit="E",
        unit="spacings",
    )
    return attach(run, comparison)
