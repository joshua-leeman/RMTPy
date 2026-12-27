import numpy as np
from scipy.special import roots_legendre

from .. import probes
from ..families.enhancement import ratio
from ..plans import ensemble_for
from ..records import SweepResult, digest
from ..scattering import VWZ, AccuracyStatus, GUECorrelation
from . import placement
from .bulk import elastic_enhancement_reference, positive_tolerance
from .transmission_prediction import DIAGNOSTIC_COLUMNS


def dense_multipliers(sampled, *, baseline_alpha, grid=None):
    sampled = probes._real(sampled, 1)
    lower, upper = min(sampled), max(sampled)
    if lower <= 0:
        raise ValueError("Logarithmic interpolation requires positive couplings")
    if grid is None:
        grid = np.geomspace(lower, upper, 121) if lower < upper else np.array([lower])
    else:
        grid = probes._real(grid, 1)
        if (
            grid[0] <= 0
            or grid[0] > lower
            or grid[-1] < upper
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError(
                "Expected increasing positive grid spanning the measured strengths"
            )
    boundary = 10.0 ** (-float(probes._real(baseline_alpha, 0)) / 2)
    return np.unique(
        np.r_[grid, sampled, [boundary] if grid[0] <= boundary <= grid[-1] else []]
    )


def _variances(directions):
    rows = {}
    route = []
    for a, b in directions:
        route.append(
            [
                rows.setdefault(pair, len(rows))
                for pair in ((a, a, a, a), (b, b, b, b), (a, b, a, b))
            ]
        )
    return tuple(rows), np.array(route)


def _integrate(model, components, frequency, supported, *, atol, rtol):
    fields = dict(
        quadrature=(complex, complex(np.nan, np.nan)),
        outer_error=(float, np.nan),
        inner_error_estimate=(float, np.nan),
        accuracy_status=(np.int8, AccuracyStatus.UNDEFINED),
        inner_order_used=(int, 0),
    )
    shape = (len(frequency), len(components))
    result = {key: np.full(shape, empty, dtype) for key, (dtype, empty) in fields.items()}
    messages = [[("outside local support",)] * len(components) for _ in frequency]
    routes = {}
    for i, s in enumerate(frequency):
        if supported[i]:
            routes.setdefault(abs(s), []).append(i)
    work = 0
    try:
        for magnitude, indices in routes.items():
            rows = {}
            order = {}
            for i in indices:
                pairs = (
                    components
                    if frequency[i] >= 0
                    else [p[2:] + p[:2] for p in components]
                )
                order[i] = [rows.setdefault(pair, len(rows)) for pair in pairs]
            grid = model.correlations(
                epsilon_over_d=(magnitude,),
                correlation_indices=tuple(rows),
                atol=atol,
                rtol=rtol,
            )
            work += grid.inner_evaluations
            for i in indices:
                for key in fields:
                    data = grid.value if key == "quadrature" else getattr(grid, key)
                    result[key][i] = data[order[i], 0]
                if frequency[i] < 0:
                    result["quadrature"][i] = result["quadrature"][i].conj()
                messages[i] = [grid.messages[j][0] for j in order[i]]
    finally:
        model.clear_cache()
    return result, messages, work


def _local_grid(plan, strengths, requested):
    binding = plan.binding
    scale = binding["width"]
    if scale is None:
        scale = np.full(
            len(strengths), binding["spacing"] if plan.units == "spacing" else 1.0
        )
    gaps, energies = probes.endpoints(plan.center, requested, scale)
    frequency = gaps / binding["spacing"]
    if plan.units == "spacing":
        frequency = np.broadcast_to(requested, gaps.shape)
    if not np.isfinite(frequency).all() or np.any((gaps != 0) & (frequency == 0)):
        raise ValueError("Unrepresentable comparison frequency")
    density = ensemble_for(plan.generation).spectral_density
    low, high = density.support
    supported = np.all((low < energies) & (energies < high), axis=-1)
    count = np.full(gaps.shape, np.nan)
    nodes, weights = roots_legendre(32)
    for idx in zip(*np.nonzero(supported), strict=True):
        half = gaps[idx] / 2
        count[idx] = (
            half
            * plan.dimension
            * (weights @ density.weight_pdf(plan.center + half * nodes))
        )
    return dict(
        gaps=gaps,
        energies=energies,
        frequency=frequency,
        integrated_count=count,
        supported=supported,
    )


def _finite(values, details, *, branch, enhancement, accuracy):
    components = details["pairs"]
    if enhancement:
        components, route = _variances(details["directions"])
        details["variance_indices"] = route.tolist()
    details.update(components=components, messages=[], accuracy=accuracy)
    model_cls = VWZ if branch == "GOE" else GUECorrelation
    options = accuracy.copy()
    atol, rtol = options.pop("atol"), options.pop("rtol")
    grids, evaluations = [], []
    for i, t in enumerate(values["T"]):
        model = model_cls(
            transmissions=t,
            mean_s=values["mean_s"][i],
            absorption=details["loss"],
            **options,
        )
        data, messages, work = _integrate(
            model,
            components,
            [0.0] if enhancement else values["frequency"][i],
            [True] if enhancement else values["supported"][i],
            atol=atol,
            rtol=rtol,
        )
        grids.append(data)
        details["messages"].append(messages[0] if enhancement else messages)
        evaluations.append(work)
    for key in grids[0]:
        values[key] = np.array([g[key][0] if enhancement else g[key] for g in grids])
        details["axes"][key] = (
            ["multiplier", "component"] if enhancement else ["multiplier", "gap", "pair"]
        )
    values["inner_evaluations"] = np.array(evaluations)
    details["axes"]["inner_evaluations"] = ["multiplier"]
    ok = values["accuracy_status"] == AccuracyStatus.CONVERGED
    raw = values["quadrature"]
    if enhancement:
        values["variance"] = np.where(ok & (raw.imag == 0), raw.real, np.nan)
        values["F"] = ratio(*(values["variance"][:, j] for j in route.T))
        details["axes"]["variance"] = ["multiplier", "component"]
    else:
        values["normal"] = np.where(ok, raw, complex(np.nan, np.nan))


def _bulk(values, details, *, dyson_index, accuracy):
    reference = elastic_enhancement_reference(
        values["total"], dyson_index=dyson_index, **accuracy
    )
    details.update(
        dyson_index=dyson_index,
        accuracy=accuracy,
        messages=reference.messages,
        approximation="many weak channels, provisional for beta=4",
    )
    values["outer_error"] = reference.absolute_error
    details["axes"]["outer_error"] = ["multiplier"]
    ok = ~np.array([bool(note) for note in reference.messages]) & (values["total"] > 0)
    estimates = np.where(ok, reference.value, np.nan)
    values["F"] = np.repeat(estimates[:, None], len(details["directions"]), axis=1)


def calculate(
    plan,
    *,
    law,
    branch,
    kind=None,
    gaps=None,
    multipliers=None,
    pairs=None,
    directions=None,
    dyson_index=None,
    **accuracy,
):
    from ..plans import require_slots

    kind = plan.experiment if kind is None else kind
    enhancement = kind == "enhancement"
    if kind not in ("correlations", "enhancement") or branch not in (
        "GOE",
        "GUE",
        "bulk",
    ):
        raise ValueError("Specify a supported sweep and comparison")
    if enhancement and (gaps is not None or pairs is not None or 0 not in plan.gaps):
        raise ValueError("Enhancement requires the measured center")
    if not enhancement and (
        multipliers is not None or directions is not None or branch == "bulk"
    ):
        raise ValueError("Specify comparison gaps at the measured strengths")
    if branch == "bulk" and (dyson_index is None or plan.loss):
        raise ValueError("Lossless bulk comparison requires a Dyson index")
    if branch != "bulk" and dyson_index is not None:
        raise ValueError("Only bulk comparisons use dyson_index")
    if (branch == "GOE" or dyson_index == 1) and not plan.contacts.real:
        raise ValueError("GOE comparisons require a real channel basis")
    pairs = plan.pairs if pairs is None else tuple(map(tuple, pairs))
    directions = plan.directions if directions is None else tuple(map(tuple, directions))
    if not (directions if enhancement else pairs):
        raise ValueError("Specify directed channels for comparison")
    require_slots(plan, directions if enhancement else pairs, enhancement)
    d = plan.binding["spacing"]
    if d is None:
        raise ValueError("Local theory requires a positive spacing")
    settings = dict(
        atol=1e-9 if enhancement else 1e-7, rtol=1e-8 if enhancement else 1e-6
    )
    if branch != "bulk":
        settings.update(
            inner_order=64,
            inner_mode="auto",
            max_inner_order=None,
            on_nonconvergence="warn",
        )
    if accuracy.keys() - settings.keys():
        raise ValueError("Unexpected integration controls")
    settings.update(accuracy)
    for key in ("atol", "rtol"):
        settings[key] = positive_tolerance(settings[key])

    strengths = probes._real(plan.multipliers if multipliers is None else multipliers, 1)
    requested = probes._real(plan.gaps if gaps is None else gaps, 1)
    solutions = [
        placement.solve(plan.generation, plan.contacts, float(m), plan.center, law)
        for m in strengths
    ]
    mean, t, diagnostics, solvers = zip(*solutions, strict=True)
    total = np.sum(t, axis=1)
    values = dict(
        mean_s=np.array(mean),
        T=np.array(t),
        total=total,
        width=total / (2 * np.pi) * d,
        diagnostics=np.array(diagnostics),
    )
    axes = dict(
        mean_s=["multiplier", "channel"],
        T=["multiplier", "channel"],
        total=["multiplier"],
        width=["multiplier"],
        diagnostics=["multiplier", "diagnostic"],
    )
    units = dict(width="E", diagnostics="per-field")
    profile = plan.contacts.record
    details = dict(
        measurement_id=plan.measurement_id,
        law=law,
        branch=branch,
        loss=plan.loss,
        center=plan.center,
        labels=plan.contacts.labels,
        channels=plan.contacts.channels,
        pairs=pairs,
        directions=directions,
        multipliers=strengths.tolist(),
        gaps=requested.tolist(),
        gap_unit=plan.units,
        spacing=d,
        shift=plan.binding["shift"],
        placement_law=plan.binding["law"],
        solvers=solvers,
        diagnostics=DIAGNOSTIC_COLUMNS,
        contact_digest=digest(profile),
        supplied=profile.get("normalized_from")
        or profile.get("strengths", plan.contacts.norms.tolist()),
        effective=plan.contacts.norms.tolist(),
        axes=axes,
        units=units,
        approximation="local finite-channel benchmark with diagonal optics",
    )
    if not enhancement:
        values.update(_local_grid(plan, strengths, requested))
        for key in ("gaps", "frequency", "integrated_count", "supported"):
            axes[key] = ["multiplier", "gap"]
        axes["energies"] = ["multiplier", "gap", "endpoint"]
        units.update(
            gaps="E", frequency="spacings", energies="E", integrated_count="levels"
        )
    if branch == "bulk":
        _bulk(values, details, dyson_index=dyson_index, accuracy=settings)
    else:
        _finite(
            values, details, branch=branch, enhancement=enhancement, accuracy=settings
        )
    target = "F" if enhancement else "normal"
    axes[target] = (
        ["multiplier", "direction"] if enhancement else ["multiplier", "gap", "pair"]
    )
    values["valid"] = np.isfinite(values[target])
    axes["valid"] = axes[target]
    details["reason"] = (
        "invalid_variance_or_unverified"
        if enhancement
        else "outside_support_or_unverified"
    )
    details["reasons"] = {
        target: details["reason"],
        "variance": "unverified",
        "integrated_count": "outside_support",
    }
    for key in values:
        units.setdefault(key, "1")
    return values, details, strengths if enhancement else requested


def predict(
    run,
    *,
    law,
    branch,
    kind=None,
    gaps=None,
    multipliers=None,
    pairs=None,
    directions=None,
    dyson_index=None,
    **accuracy,
):
    plan = run.plan
    kind = plan.experiment if kind is None else kind
    values, details, times = calculate(
        plan,
        law=law,
        branch=branch,
        kind=kind,
        gaps=gaps,
        multipliers=multipliers,
        pairs=pairs,
        directions=directions,
        dyson_index=dyson_index,
        **accuracy,
    )
    return SweepResult(
        parent_id=run.id,
        membership=run.membership,
        generation=plan.generation,
        retained=int(run.valid.sum()),
        times=times,
        kind=kind + "_prediction",
        method=branch,
        details=details,
        values=values,
        time_unit="multiplier" if kind == "enhancement" else plan.units,
    )
