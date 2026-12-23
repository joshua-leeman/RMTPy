from hashlib import sha256
from pathlib import Path

import numpy as np

from ..compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from ..families.pole_statistics import endpoints, grid, result, select
from ..plans import ensemble_for, generation_for
from ..records import Run, digest
from ..scattering import VWZ, EricsonCorrelation, GUECorrelation
from ..simulations import TransmissionCoefficientsSimulation
from ..simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from ..simulations.resonance_statistics.width_references import (
    perfect_coupling_width_pdf,
    porter_thomas_width_pdf,
    width_reference_parameters,
)
from ..simulations.scattering_theory import predict_scattering_inputs
from ..simulations.transmission_coefficients.transmission_prediction import (
    DIAGNOSTIC_COLUMNS,
)
from ..store import attach, load


def physical_compound(plan, index):
    g = plan.generation
    c = plan.contacts
    record = c.record
    if not c.orthogonal:
        raise ValueError("Ensemble closure requires orthogonal physical contacts")
    if g.multiplicity == 2 and (
        not c.preserves_antiunitary or not record.get("partners")
    ):
        raise ValueError("Asymmetric or unverified paired normalization is unavailable")
    if (g.frame or g.law) == "GOE" and not c.real:
        raise ValueError("Real orthogonal contact frame required")
    strength = abs(plan.multipliers[index])
    if not strength or not np.any(c.norms):
        raise ValueError("Zero Weisskopf scale for a closed opening")
    source = ensemble_for(g)
    cls = {"SYK": SYKCompoundEnsemble, "Poisson": PoissonCompoundEnsemble}.get(
        g.law, CompoundEnsemble
    )
    if "strengths" not in record and (g.frame or g.law) not in ("GOE", "GUE"):
        raise ValueError("Unsupported orientation for the ensemble closure")
    options = dict(symmetry_preserving_contacts=record.get("symmetry_preserving", False))
    if record.get("fermions") is not None:
        options["num_free_complex_fermions"] = record["fermions"]
    else:
        options["num_open_channels"] = c.channels
    return cls(ensemble=source, couplings=c.norms * strength, **options)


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


def transmission_id(directory):
    root = Path(directory)
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Supply the exact saved transmission directory")
    files = [manifest, *sorted(root.rglob("*.npz"))]
    hashes = {}
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("Transmission source must be self-contained")
        h = sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                h.update(block)
        hashes[p.relative_to(root).as_posix()] = h.hexdigest()
    return digest(dict(family="transmission", files=hashes))


def compare_transmission(
    *, store, resonance_id, opening, transmission_directory, source_id
):
    run = load(resonance_id, store=store)
    if not isinstance(run, Run) or run.plan.experiment != "resonances":
        raise ValueError("Specify the numerical resonance ID")
    rows = select(run, opening)
    if transmission_id(transmission_directory) != source_id:
        raise ValueError("Stale transmission source")
    transmission = TransmissionCoefficientsSimulation.load(transmission_directory)
    plan = run.plan
    contacts = plan.contacts
    if generation_for(transmission.compound.ensemble) != plan.generation:
        raise ValueError("Incompatible generation")
    target = plan.multipliers[opening]
    matches = []
    for m in transmission.coupling_multipliers:
        candidate = transmission.effective_compound(m).contacts
        if candidate.labels == contacts.labels and all(
            np.array_equal(candidate.column(i), target * contacts.column(i))
            for i in range(contacts.channels)
        ):
            matches.append(m)
    if len(matches) != 1:
        raise ValueError("Require exactly one matching physical opening")
    measured = transmission.results[matches[0]].weisskopf_data
    energies = grid(measured.energies, edges=True)
    ensemble = transmission.compound.ensemble
    theory_grid = grid(measured.theory_energies, edges=True)
    if (
        theory_grid[-1] < ensemble.spectral_support[0]
        or theory_grid[0] > ensemble.spectral_support[1]
        or energies[0] < measured.theory_energies[0]
        or energies[-1] > measured.theory_energies[-1]
        or not measured.statistics_computed
        or measured.realizs != transmission.realizs
        or not measured.theory_computed
    ):
        raise ValueError("Invalid transmission support or status")
    if transmission_id(transmission_directory) != source_id:
        raise ValueError("Transmission changed while reading")
    data = dict(
        measured=measured.weisskopf_estimate,
        measured_se=measured.weisskopf_estimate_standard_error,
        plugin=measured.weisskopf_estimate_plugin,
        theory_energies=measured.theory_energies,
        weisskopf=measured.theory_weisskopf_estimate,
    )
    for name, y in data.items():
        expected = theory_grid if name in {"theory_energies", "weisskopf"} else energies
        if (
            y.shape != expected.shape
            or (
                name != "measured_se"
                and not (measured.realizs == 1 and name == "measured")
                and not np.isfinite(y).all()
            )
            or np.isinf(y).any()
            or (name == "measured_se" and np.any(y < 0))
        ):
            raise ValueError("Invalid transmission comparison data")
    info = dict(
        reasons=dict(
            measured="insufficient_draws",
            measured_se="insufficient_draws"
            if measured.realizs == 1
            else "transmission_se_unresolved",
        ),
        transmission_id=source_id,
        resonance_id=run.id,
        transmission_multiplier=matches[0],
        model=measured.theory_model_identifier,
        backend=measured.theory_backend,
        support=list(map(float, ensemble.spectral_support)),
        realizations=measured.realizs,
        units=dict(theory_energies="E"),
        direction="transmission over resonance widths",
        uncertainty="separate measured series, no independent-difference assumption",
    )
    comparison = result(
        run,
        opening,
        "transmission_overlay",
        energies,
        data,
        details=info,
        retained=sum(int(p.valid) for p in rows),
        prediction=True,
        axis_unit="E",
    )
    return attach(run, comparison)
