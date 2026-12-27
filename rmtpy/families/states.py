import numpy as np
import psutil

from ..draws import Draw, check_input, component_digest
from ..evolution import _precision, amplitudes, phase_diagnostics
from ..power import complete_power
from ..records import Observation, Plan, Run, StateResult, withhold
from ..solves import eigensystem
from ..theory import spectra, states
from .state_statistics import joint_statistics, resolved_power


def _partner(plan):
    if plan.generation.multiplicity != 2:
        return None
    if plan.generation.law == "SYK":
        flip = sum(
            1 << bit for bit in range(0, plan.generation.num_majoranas // 2 - 1, 2)
        )
        return plan.initial ^ flip
    return (plan.initial + plan.dimension // 2) % plan.dimension


def _population_tiles(levels, vectors, *, owner, **settings):
    for interval, state in amplitudes(levels, vectors, **settings):
        yield owner, interval, abs(state.astype(np.complex128, copy=False)) ** 2


def populations(
    levels, vectors, *, initial_index, times, tile=128, evolution="native", owner=None
):
    """Return basis populations for the evolution of one pure basis state.

    Use the complete raw eigensystem and a zero-based initial_index. For each
    physical time t, the corresponding column contains |⟨i|exp(−iHt)|initial⟩|² in
    basis order. The result has shape (D, number of times). Keep both members of a
    pair on the same physical clock. tile limits the time block.
    """
    dimension, count = len(levels), len(times)
    result = np.empty((dimension, count))
    completed = np.zeros(count, dtype=bool)
    for source, interval, block in _population_tiles(
        levels,
        vectors,
        owner=owner,
        initial_index=initial_index,
        times=times,
        tile=tile,
        evolution=evolution,
    ):
        if (
            source != owner
            or not isinstance(interval, slice)
            or type(interval.start) is not int
            or type(interval.stop) is not int
            or interval.step is not None
            or not 0 <= interval.start < count
            or interval.start % tile
            or interval.stop != min(interval.start + tile, count)
            or block.shape != (dimension, interval.stop - interval.start)
            or block.dtype != np.float64
            or completed[interval].any()
        ):
            raise ValueError("Foreign, invalid or duplicate state tile")
        result[:, interval] = block
        completed[interval] = True
    if not completed.all():
        result = result[:, completed]
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite_population")
    precision = _precision(vectors.real.dtype, evolution)
    roundoff = max(np.finfo(vectors.real.dtype).eps, np.finfo(precision).eps)
    if np.any(abs(result.sum(axis=0) - 1) > 64 * dimension * roundoff):
        raise FloatingPointError("evolution")
    if result.shape[1] != count:
        raise ValueError("Incomplete state time grid")
    return result


def measure(draw: Draw, *, plan: Plan, workspace=None) -> Observation:
    if plan.experiment != "states" or workspace is not None:
        raise ValueError("Require a local state plan with owned evolution buffers")
    check_input(draw, plan)
    matrix = draw.matrix
    original = matrix.copy(order="F")
    scale = float(np.abs(matrix).max())
    solved = eigensystem(matrix, vectors=True)
    reason = solved.reason
    residual = None
    if reason == "ok":
        V = solved.vectors
        residual = float(abs(original @ V - V * solved.energies).max())
        del original
        energies = (solved.energies if draw.levels is None else draw.levels).astype(float)
        try:
            p = populations(
                energies,
                V,
                owner=(draw.key, plan),
                initial_index=plan.initial,
                times=plan.times,
                tile=plan.tile,
                evolution=plan.evolution,
            )
        except FloatingPointError as error:
            reason = str(error)
        else:
            partner = _partner(plan)
            leakage = np.zeros(len(plan.times)) if partner is None else p[partner].copy()
            norm_error = p.sum(axis=0) - 1
            origin = np.asarray(plan.times) == 0
            if energies[0] == energies[-1]:
                origin[:] = True
            p[:, origin] = 0
            p[plan.initial, origin] = 1
    if reason != "ok":
        energies = np.full(plan.dimension, np.nan)
        p = np.full((plan.dimension, len(plan.times)), np.nan)
        leakage = norm_error = np.full(len(plan.times), np.nan)
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=energies,
        key_digest=component_digest(draw.key),
        status=solved.status,
        reason=reason,
        scale=scale,
        residual=residual,
        populations=p,
        leakage=leakage,
        norm_error=norm_error,
        coefficient_fingerprint=draw.coefficient_fingerprint,
        frame_digest=component_digest(draw.frame_key)
        if draw.frame_key is not None
        else None,
        frame_fingerprint=draw.frame_fingerprint,
    )


def _powers(rows, times, generation):
    powers = np.empty((len(rows), 2, len(times)))
    for i, row in enumerate(rows):
        _, ordinary, deficit = complete_power(
            row.energies, times=times, multiplicity=generation.multiplicity
        )
        powers[i] = ordinary, deficit
    return powers


def _frame(generation):
    if generation.law == "SYK":
        return {0: "GUE", 1: "GOE", 2: "GUE", 4: "GSE"}[generation.model.dyson_index]
    return generation.frame or generation.law


def _reference_power(generation, frame, times):
    if generation.dimension == generation.multiplicity:
        return np.ones_like(times), np.zeros_like(times)
    if generation.law == "Poisson":
        return spectra.poisson_calibration(
            times,
            dimension=generation.dimension,
            multiplicity=generation.multiplicity,
            radius=generation.radius,
        )
    return spectra.bulk_calibration(
        times,
        symmetry=frame,
        dimension=generation.dimension,
        coordinate="raw",
        radius=generation.radius,
    )


def _cohorts(run, reference):
    if reference is not None and (
        reference.plan.generation != run.plan.generation
        or reference.plan.experiment == "states"
        and reference.plan.measurement_id != run.plan.measurement_id
    ):
        raise ValueError(
            "Incompatible reference generation, preparation, precision or grid"
        )
    environments = {}
    for cohort in (run, reference):
        if cohort is None:
            continue
        sequences = {a.attempt: a.plan.sequence for a in cohort.allocations}
        for receipt in cohort.receipts:
            sequence = sequences[receipt.attempt]
            if (
                environments.setdefault(sequence, receipt.environment)
                != receipt.environment
            ):
                raise ValueError(
                    "Inconsistent numerical environment on a shared sequence"
                )
    state = dict(run.indexed_rows())
    ref = {} if reference is None else dict(reference.indexed_rows())
    for key in state.keys() & ref.keys():
        a, b = state[key], ref[key]
        if (
            a.fingerprint != b.fingerprint
            or a.frame_fingerprint != b.frame_fingerprint
            or a.coefficient_fingerprint != b.coefficient_fingerprint
            or a.valid != b.valid
            or reference.plan.experiment != "states"
            or not np.array_equal(a.energies, b.energies, equal_nan=True)
            or not np.array_equal(a.populations, b.populations, equal_nan=True)
        ):
            raise ValueError(
                "Shared keys require identical state rows from the same vector solve"
            )
    return [
        {key: row for key, row in cohort.items() if row.valid} for cohort in (state, ref)
    ]


def _phase_screen(rows, times, generation):
    evidence = phase_diagnostics(rows, times=times, generation=generation)
    phase = evidence.pop("phase_unresolved")
    if all(row.energies[0] == row.energies[-1] for row in rows):
        phase.fill(False)
    return evidence, phase


def _qualify(values, details, state, ref, plan, times, same_parent):
    generation = plan.generation
    evidence, phase = _phase_screen(state.values(), times, generation)
    reference_phase = phase
    if ref and not same_parent:
        external, reference_phase = _phase_screen(ref.values(), times, generation)
        evidence.update({"reference_" + name: array for name, array in external.items()})

    maximum = np.zeros_like(times)
    trace = values.pop("trace_unresolved").astype(bool)
    for row in state.values():
        np.maximum(maximum, abs(row.norm_error), out=maximum)
    evidence["max_norm_error"] = maximum
    details["phase_screen"] = (
        "Sensitivity, physical solve residual or split phase reaches sqrt(input epsilon). No forward error bound."
    )
    details["trace_screen"] = (
        "Any probability above one or norm defect beyond binary64 reduction allowance plus sqrt(working epsilon) times mass away from the largest population."
    )
    details["diagnostics"] = sorted(
        set(evidence) | ({"leakage", "raw_kl"} & values.keys())
    )
    names = {k for k in values if not k.endswith(("_se", "_spread"))}
    physical = names.difference(details["diagnostics"])
    calibrated = {"power", "deficit", "prediction", "predicted_survival"}
    empirical = {
        "populations",
        "survival",
        "purity",
        "entropy",
        "redistribution",
        "allowed_redistribution",
        "hs_baseline",
        "kl_baseline",
    }
    withhold(details, values, physical - calibrated, trace, "trace_unresolved")
    withhold(details, values, physical - calibrated, phase, "phase_unresolved")
    if ref:
        reason = "phase_unresolved" if same_parent else "reference_phase_unresolved"
        affected = calibrated if same_parent else physical - empirical
        withhold(details, values, affected, reference_phase, reason)
    values.update(evidence)


def _evaluate(run, *, law=None, reference=None, scalar=False, compare=None):
    plan = run.plan
    generation = plan.generation
    frame = _frame(generation)
    partner = _partner(plan)
    if plan.experiment != "states":
        raise ValueError("A measured population run is required")
    if law and frame not in ("GOE", "GUE", "GSE"):
        raise ValueError("No invariant prediction verified for this frame")
    state, ref = _cohorts(run, reference)
    n, m = len(state), len(ref)
    if not n or (reference is not None and not m):
        raise ValueError("No successful rows in a required cohort")
    intersection = sorted(state.keys() & ref.keys())
    treatment = None
    if reference is not None:
        treatment = (
            "paired"
            if len(intersection) == n == m
            else "partial"
            if intersection
            else "independent"
        )
    times = np.asarray(plan.times)
    dimension = plan.dimension
    precision = _precision(generation.precision, plan.evolution)
    details = dict(
        initial=plan.initial,
        partner=partner,
        evolution=plan.evolution,
        multiplication=precision.name,
        phases="complex128",
        accumulation="float64",
        tile=plan.tile,
        frame=frame,
        law=law,
        overlap=treatment,
        intersection=[list(k) for k in intersection],
        reference_retained=m,
        failed_rows=[
            [list(key), row.reason] for key, row in run.indexed_rows() if not row.valid
        ],
        calibration="ordinary complete raw power at physical time",
        uncertainty="stratified delete-one with fixed stratum sizes; descriptive at boundaries and cusps",
        missing="SE needs two draws per contributing stratum and finite deletions; ratios need positive baselines",
        norm_error="signed norm squared minus one before exact origin or common phase",
        energy_error="max component residual of matrix solve, auxiliary frame for Poisson",
        leakage="raw partner mass retained before exact origin; unresolved partner leakage masks KL",
        distance="diagonal ensemble mean under basis symmetry, estimated from populations",
        assumptions="invariant frame independent of energies, real basis seed for GOE",
    )
    if generation.law == "SYK":
        details["assumptions"] = (
            "scalar random-matrix benchmark"
            if scalar
            else "partner-aware random-matrix benchmark"
        )
        details["distance"] = (
            "diagonal ensemble mean from Majorana monomial sign symmetry"
        )
        if generation.q == 2:
            details["assumptions"] += " using GUE as a comparison only for quadratic SYK"
    if not law:
        details["assumptions"] = "fixed basis population measurement"
    if compare:
        details["compare"] = compare
    if law == "analytical" or compare:
        details["spectral_model"] = (
            "independent uniform blocks"
            if generation.law == "Poisson"
            else "semicircle plus bulk approximation"
        )
    if generation.dimension == generation.multiplicity and (
        law == "analytical" or compare
    ):
        details["spectral_model"] = "sole doublet common phase"
    if partner is not None:
        split = max(
            float(np.max(row.energies[1::2] - row.energies[::2]))
            for row in state.values()
        )
        details["max_doublet_splitting"] = split
        details["unresolved_blocks"] = [
            list(key)
            for key, row in state.items()
            if np.any(np.diff(row.energies)[1::2] <= 2 * (row.residual or 0))
        ]

    def prediction(power, deficit):
        return states.populations(
            power,
            deficit=deficit,
            dimension=dimension,
            initial_index=plan.initial,
            frame=frame,
            partner=partner,
            scalar=scalar,
        )

    scratch = 128 * (n * dimension + m + 80 * dimension)
    available = psutil.virtual_memory().available - 3 * 8 * (20 * dimension + 100) * len(
        times
    )
    tile = min(plan.tile, available // scratch)
    if tile < 1:
        raise MemoryError("State inference exceeds available local memory")
    values = {}
    for start in range(0, len(times), tile):
        interval = slice(start, start + tile)
        t = times[interval]
        rows = np.stack([row.populations[:, interval] for row in state.values()])
        powers = _powers(ref.values(), t, generation) if ref else None
        fixed = None
        if law == "analytical":
            fixed = _reference_power(generation, frame, t)
        elif law == "fixed":
            fixed, powers = resolved_power(powers.mean(axis=0)), None
        batch = joint_statistics(
            rows,
            epsilon=max(np.finfo(generation.precision).eps, np.finfo(precision).eps),
            initial=plan.initial,
            partner=partner,
            state_ids=list(state),
            powers=powers,
            reference_ids=list(ref) if powers is not None else (),
            fixed=fixed,
            predict=prediction if law else None,
            survival_slope=dimension / (dimension + 1)
            if frame == "GSE" and dimension > 2
            else None,
            compare=prediction(*_reference_power(generation, frame, t))
            if compare
            else None,
        )
        for key, batch_values in batch.items():
            if key not in values:
                values[key] = np.empty((*batch_values.shape[:-1], len(times)))
            values[key][..., interval] = batch_values
    details["observations_above_one"] = [
        [list(k), np.flatnonzero((r.populations > 1).any(axis=0)).tolist()]
        for k, r in state.items()
        if (r.populations > 1).any()
    ]
    if law:
        details["invalid_prediction"] = np.flatnonzero(
            ~np.isfinite(values["predicted_survival"])
        ).tolist()
        details["invalid_reason"] = "nonphysical or singular power, or split sole doublet"
        details["divergent_kl"] = np.flatnonzero(np.isinf(values["kl"])).tolist()
        details["unresolved_kl"] = np.flatnonzero(
            np.isnan(values["kl"])
            & np.isfinite(values["predicted_survival"])
            & (values["trace_unresolved"] == 0)
        ).tolist()
    _qualify(
        values,
        details,
        state,
        ref,
        plan,
        times,
        reference is not None and reference.id == run.id,
    )
    return StateResult(
        parent_id=run.id,
        membership=run.membership,
        generation=generation,
        retained=n,
        times=times,
        method="states-" + (law or "populations") + "-v3b",
        kind="prediction" if law else "estimate",
        details=details,
        values=values,
        reference_ids=()
        if reference is None or reference.id == run.id
        else (reference.id,),
    )


def estimate(run: Run, *, statistic, uncertainty: str) -> StateResult:
    if statistic != {"kind": "populations"} or uncertainty != "delete_draw":
        raise ValueError("Request populations with whole-draw deletion")
    return _evaluate(run)


def predict(run: Run, *, model, reference: Run | None) -> StateResult:
    law = model.get("law")
    if law not in ("measured", "fixed", "analytical"):
        raise ValueError("Choose measured, fixed or analytical calibration")
    keys = {"law"}
    scalar = False
    if run.plan.generation.law == "SYK":
        scalar = model.get("benchmark", "scalar") == "scalar"
        if "benchmark" in model:
            keys.add("benchmark")
            if not scalar and (
                model["benchmark"] != "partner" or run.plan.generation.multiplicity != 2
            ):
                raise ValueError("Specify scalar or a paired-sector partner benchmark")
    if reference is not None:
        keys.add("reference_id")
        if (
            law == "analytical"
            or not isinstance(reference, Run)
            or reference.id != model.get("reference_id")
        ):
            raise ValueError("Identify the exact measured reference run")
    if "compare" in model:
        if model["compare"] != "analytical" or law == "analytical":
            raise ValueError(
                "Compare a measured calibration with its analytical benchmark"
            )
        keys.add("compare")
    if set(model) != keys:
        raise ValueError(
            "Use the measured physical times, raw energies and complete trace"
        )
    if reference is None and law != "analytical":
        reference = run
    return _evaluate(
        run, law=law, reference=reference, scalar=scalar, compare=model.get("compare")
    )
