import re
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np

from . import survival
from .ensemble_grid import finite, restore_plan, series
from .ensemble_store import identity
from .families import state_statistics, states
from .survival_change import ChangeMoments
from .survival_moments import SurvivalMoments
from .theory.states import populations

_EMPIRICAL = (
    "survival",
    "populations",
    "redistribution",
    "purity",
    "entropy",
    "hs_baseline",
    "kl_baseline",
    "populations_spread",
    "survival_spread",
    "max_norm_error",
    "phase_per_relative_epsilon",
    "residual_times_time",
)
_REFERENCE = ("prediction", "predicted_survival", "power", "deficit")
_DIFFERENCES = (
    "contrast",
    "distance",
    "hs",
    "hs_excess",
    "hs_ratio",
    "kl",
    "kl_excess",
    "kl_ratio",
    "hs_normalized",
    "kl_normalized",
    "hs_scaled_excess",
    "kl_scaled_excess",
)
_COMPONENTS = (
    "prediction",
    "populations",
    "redistribution",
    "allowed_redistribution",
    "populations_spread",
)
_PURITY = ("mean_row_purity", "distinct_purity", "mean_row_entropy")


def _selection(data, count):
    if data is None:
        return None
    if (
        type(data) not in (list, tuple)
        or not data
        or any(type(i) is not int or not 1 <= i <= count for i in data)
        or len(set(data)) != len(data)
    ):
        raise ValueError("Specify unique original Hamiltonian indices in range")
    return sorted(data) if len(data) < count else None


def request(plan, count, statistic):
    """Validate a population statistic and return its normalized selections.

    Use kind='populations'. Each pair [i, j] in contrasts requests survival at
    time position i minus survival at position j. Both positions are zero-based
    and distinct. The output delta_survival follows pair order. With a law, the
    separate contrast curve compares observed and predicted survival.

    states and reference select one-based Hamiltonian indices for measured or
    fixed calibration. Their union must cover the request. An unsupported frame,
    benchmark or incomplete design is rejected.
    """
    d = statistic.copy()
    kind = d.pop("kind", None)
    law = d.pop("law", None)
    benchmark = d.pop("benchmark", None)
    compare = d.pop("compare", None)
    state = _selection(d.pop("states", None), count)
    reference = _selection(d.pop("reference", None), count)
    pairs = d.pop("contrasts", [])
    calibrated = law in ("measured", "fixed")
    if (
        kind != "populations"
        or d
        or law not in (None, "measured", "fixed", "analytical")
        or compare not in (None, "analytical")
        or compare
        and not calibrated
        or (statistic.get("states") is not None or statistic.get("reference") is not None)
        and not calibrated
        or state
        and reference
        and len(set(state) | set(reference)) != count
    ):
        raise ValueError(
            "Declare a population grid with complete state and reference ownership"
        )
    if law and states._frame(plan.generation) not in ("GOE", "GUE", "GSE"):
        raise ValueError("No invariant benchmark for this frame")
    if benchmark is not None and (
        not law
        or plan.generation.law != "SYK"
        or benchmark not in ("scalar", "partner")
        or benchmark == "partner"
        and plan.generation.multiplicity != 2
    ):
        raise ValueError("Specify an applicable SYK benchmark")
    if type(pairs) not in (list, tuple) or any(
        type(pair) not in (list, tuple)
        or len(pair) != 2
        or any(type(k) is not int or not 0 <= k < len(plan.times) for k in pair)
        or pair[0] == pair[1]
        for pair in pairs
    ):
        raise ValueError("Order two distinct survival positions for each contrast")
    return dict(
        kind=kind,
        law=law,
        benchmark=benchmark,
        compare=compare,
        states=state,
        reference=reference,
        contrasts=list(map(list, pairs)),
    )


def capacity(plan, count, stat):
    t, d = len(plan.times), plan.dimension
    width = 96 + 6 * d
    inference = 512 * (count * d * min(t, plan.tile) + width * t) + 512 * count
    return inference, 32768 + 4096 * (width * t + len(stat["contrasts"])) + 512 * count


def _subset(run, indices):
    if indices is None:
        return run
    (allocation,) = run.allocations
    return replace(
        run,
        id=identity([run.id, indices]),
        allocations=(replace(allocation, indices=tuple(indices)),),
        receipts=tuple(run.receipts[i - 1] for i in indices),
    )


def _support(stat, count, failures):
    omitted = {i for i, _ in failures}
    all_indices = set(range(1, count + 1))
    state = set(stat["states"] or all_indices)
    reference = (
        set(stat["reference"] or all_indices)
        if stat["law"] in ("fixed", "measured")
        else set()
    )
    common = state & reference
    return dict(
        state_attempted=len(state),
        reference_attempted=len(reference),
        shared_attempted=len(common),
        state_retained=len(state - omitted),
        reference_retained=len(reference - omitted),
        shared_retained=len(common - omitted),
    )


def _names(plan, stat):
    paired = states._partner(plan) is not None
    empirical = list(_EMPIRICAL) + list(_PURITY)
    if paired:
        empirical.extend(["leakage", "max_split_phase"])
        if plan.dimension > 2:
            empirical.append("allowed_redistribution")
    for key in empirical:
        yield key, "state"
    if stat["contrasts"]:
        yield "delta_survival", "state"
    if not stat["law"]:
        return
    for key in _REFERENCE:
        yield key, "reference" if stat["law"] != "analytical" else "state"
    if stat["law"] == "measured":
        yield "power_spread", "reference"
    if stat["states"] != stat["reference"]:
        yield "reference_phase_per_relative_epsilon", "reference"
        yield "reference_residual_times_time", "reference"
        if paired:
            yield "reference_max_split_phase", "reference"
    for key in _DIFFERENCES:
        yield key, "joint"
    if paired:
        yield "raw_kl", "joint"
    if stat["compare"]:
        for metric in ("hs", "kl"):
            yield metric + "_difference", "joint"
            yield metric + "_comparison_ratio", "joint"


def _labels(plan, stat):
    for name, cohort in _names(plan, stat):
        if name in _COMPONENTS:
            for j in range(plan.dimension):
                yield f"{name}_{j}", name, j, cohort
        else:
            yield name, name, None, cohort


def _design(plan, stat, support):
    precision = survival.specification(plan)
    del precision["time"], precision["observable"]
    return dict(
        **support,
        **precision,
        accumulation="float64",
        calibration="complete raw power at physical time",
        benchmark=stat["benchmark"]
        or ("scalar" if plan.generation.law == "SYK" else "invariant")
        if stat["law"]
        else None,
    )


def _evaluate(run, stat, support):
    if not support["state_retained"]:
        return None
    if (
        not stat["law"]
        or stat["law"] != "analytical"
        and not support["reference_retained"]
    ):
        return states.estimate(
            _subset(run, stat["states"]),
            statistic={"kind": "populations"},
            uncertainty="delete_draw",
        )
    model = {k: stat[k] for k in ("law", "benchmark", "compare") if stat[k]}
    reference = None
    if stat["law"] != "analytical":
        reference = _subset(run, stat["reference"])
        model["reference_id"] = reference.id
    return states.predict(_subset(run, stat["states"]), model=model, reference=reference)


def _row_statistics(p):
    n = len(p)
    purity = (p**2).sum(axis=1)
    entropy = np.array([state_statistics._cross_entropy(row, row) for row in p])
    missing = np.full(p.shape[-1], np.nan)
    spread = state_statistics._spread
    impurity = 2 * (p[:, 1:] * np.cumsum(p[:, :-1], axis=1)).sum(axis=1)
    score = np.where(purity.mean(axis=0) > 0.5, impurity, purity)
    close = state_statistics._close_components(p).all(axis=0)
    centered = {}
    entropy_point = entropy.mean(axis=0)
    for j in np.flatnonzero(close & np.any(p != p[:1], axis=(0, 1))):
        offsets = state_statistics._centered_metrics(
            p[:, :, j], list(range(n)), individual=True
        )
        direct, complement, entropy[:, j], mixed, different = zip(*offsets, strict=True)
        score[:, j] = complement if purity[:, j].mean() > 0.5 else direct
        centered[j] = mixed, different
    yield (
        "mean_row_purity",
        purity.mean(axis=0),
        spread(score) / np.sqrt(n) if n > 1 else missing,
    )
    yield (
        "mean_row_entropy",
        entropy_point,
        spread(entropy) / np.sqrt(n) if n > 1 else missing,
    )
    if n < 2:
        yield "distinct_purity", missing, missing
        return
    prefix = np.zeros_like(p)
    prefix[1:] = np.cumsum(p[:-1], axis=0)
    prefix[:-1] += np.cumsum(p[:0:-1], axis=0)[::-1]
    mixed = (p * prefix).sum(axis=1)
    off_diagonal = np.zeros_like(prefix)
    off_diagonal[:, 1:] = np.cumsum(prefix[:, :-1], axis=1)
    off_diagonal[:, :-1] += np.cumsum(prefix[:, :0:-1], axis=1)[:, ::-1]
    point = mixed.mean(axis=0) / (n - 1)
    score = np.where(point > 0.5, (p * off_diagonal).sum(axis=1), mixed)
    score[:, close] = 0
    for j, (mixed, different) in centered.items():
        score[:, j] = different if point[j] > 0.5 else mixed
    error = 2 * spread(score) / ((n - 2) * np.sqrt(n)) if n > 2 else missing
    yield "distinct_purity", point, error


def _statistics(rows, plan):
    if not rows:
        return {}
    size = len(plan.times)
    results = {name: (np.empty(size), np.empty(size)) for name in _PURITY}
    for start in range(0, size, plan.tile):
        sl = slice(start, start + plan.tile)
        batch = np.stack([r.populations[:, sl] for r in rows])
        for name, point, se in _row_statistics(batch):
            results[name][0][sl] = point
            results[name][1][sl] = se
    return results


def _observed(plan, rows):
    screen = [survival.Evidence() for _ in plan.times]
    sums = [SurvivalMoments() for _ in plan.times]
    for row in rows:
        for j, evidence in enumerate(survival.Evidence.observe(row, plan)):
            screen[j] = screen[j].merge(evidence)
            sums[j] = sums[j].merge(
                SurvivalMoments.observation(row.populations[:, j], plan.initial)
            )
    return [e.diagnostics(plan, len(rows), j) for j, e in enumerate(screen)], sums


def _changes(plan, pairs, screen, sums, rows):
    shifts = []
    values = []
    errors = []
    status = []
    se_status = []
    for a, b in pairs:
        totals = ChangeMoments()
        for row in rows:
            totals = totals.merge(
                ChangeMoments.observation(
                    row.populations[:, a], row.populations[:, b], plan.initial
                )
            )
        measurement, _ = totals.estimates([0, 1])
        point, _, _ = totals.exact([0, 1])
        shifts.append(
            None
            if point is None
            else float(point - sums[a].exact()[0] + sums[b].exact()[0])
        )
        veto = survival.reasons(screen[a]) + survival.reasons(screen[b])
        values.append(None if veto else measurement["estimate"])
        errors.append(None if veto else measurement["se"])
        status.append(
            veto[0]
            if veto
            else "no_support"
            if not rows
            else "range"
            if values[-1] is None
            else "ok"
        )
        se_status.append(
            veto[0]
            if veto
            else "no_support"
            if not rows
            else "unsupported_deletion"
            if len(rows) == 1
            else "range"
            if errors[-1] is None
            else "ok"
        )
    return series(
        range(len(pairs)),
        values,
        errors,
        len(rows),
        axis="ordered pair",
        units="1",
        status=status,
        se_status=se_status,
    ), shifts


def _empty(plan, reason, n):
    missing = [None] * len(plan.times)
    return series(
        plan.times,
        missing,
        missing,
        n,
        axis="1/E",
        units="1",
        status=[reason] * len(plan.times),
        se_status=[reason] * len(plan.times),
    )


def _curve(result, name, index, n, plan, sums, statuses):
    def read(key):
        data = result.values[key]
        return data if index is None else data[index]

    point = read(name).copy()
    se = read(name + "_se") if name + "_se" in result.values else None
    if name == "survival" or name == "populations" and index == plan.initial:
        for j, total in enumerate(sums):
            if np.isfinite(point[j]):
                point[j] = float(total.exact()[0])
    with np.errstate(invalid="ignore"):
        if name not in statuses:
            statuses[name] = result.point_status(name)
        status = statuses[name]
        if index is not None:
            status = status[index]
    curve = series(plan.times, point, se, n, axis="1/E", units="1", status=status)
    for i, reason in enumerate(status):
        if (
            reason not in ("ok", "diagnostic_only")
            and curve["se"][i] is None
            and se is not None
        ):
            curve["se_status"][i] = reason
        if (
            name in ("hs_excess", "hs_scaled_excess", "hs", "hs_normalized")
            and np.isnan(point[i])
            and result.values["distance"][i] > 0
        ):
            curve["estimate"][i] = curve["se"][i] = None
            curve["status"][i] = curve["se_status"][i] = "range"
    return curve


def _size(support, cohort, field):
    if cohort != "joint":
        return support[cohort + "_" + field]
    return (
        support["state_" + field]
        + support["reference_" + field]
        - support["shared_" + field]
    )


def attempted(m):
    plan = restore_plan(m)
    return {
        label: _size(m["diagnostics"], cohort, "attempted")
        for label, _, _, cohort in _labels(plan, m["statistic"])
    }


def calculate(run, stat):
    plan = run.plan
    failures = [(r.index, r.reason) for r in run.rows if not r.valid]
    support = _support(stat, len(run.rows), failures)
    details = _design(plan, stat, support)
    observed = sha256()
    for row in run.rows:
        for field in (row.energies, row.populations, row.leakage, row.norm_error):
            observed.update(field.tobytes())
    details["observation_digest"] = observed.hexdigest()
    rows = [r for r in _subset(run, stat["states"]).rows if r.valid]
    screen, sums = _observed(plan, rows)
    details["screen"] = screen
    if stat["states"] != stat["reference"]:
        reference = [r for r in _subset(run, stat["reference"]).rows if r.valid]
        ref = [survival.Evidence() for _ in plan.times]
        for r in reference:
            ref = [
                a.merge(b)
                for a, b in zip(ref, survival.Evidence.observe(r, plan), strict=True)
            ]
        details["reference_screen"] = [
            item.diagnostics(plan, len(reference), j) for j, item in enumerate(ref)
        ]
    details["coordinates"] = [x.exact()[2] for x in sums]
    statistics = _statistics(rows, plan)
    result = _evaluate(run, stat, support)
    if not rows and support["reference_retained"]:
        ref = _subset(run, stat["reference"])
        result = states.predict(
            ref,
            model={k: stat[k] for k in ("law", "benchmark") if stat[k]},
            reference=None,
        )
    values = {}
    statuses = {}
    for label, name, index, cohort in _labels(plan, stat):
        n = _size(support, cohort, "retained")
        if name == "delta_survival":
            values[label], details["trace_shift"] = _changes(
                plan, stat["contrasts"], screen, sums, rows
            )
        elif not rows and cohort != "reference":
            values[label] = _empty(plan, "no_support", n)
        elif not rows and name.startswith("reference_") and result is not None:
            values[label] = _curve(
                result, name.removeprefix("reference_"), index, n, plan, sums, statuses
            )
        elif name in statistics:
            point, se = statistics[name]
            curve = series(plan.times, point, se, n, axis="1/E", units="1")
            for j, evidence in enumerate(screen):
                veto = survival.reasons(evidence)
                if veto:
                    curve["estimate"][j] = curve["se"][j] = None
                    curve["status"][j] = curve["se_status"][j] = veto[0]
            values[label] = curve
        elif result is None or name not in result.values:
            values[label] = _empty(
                plan,
                "no_reference" if not support["reference_retained"] else "no_support",
                n,
            )
        else:
            values[label] = _curve(result, name, index, n, plan, sums, statuses)
    return values, details


def _check_pairs(stat, details, curve):
    seen = {}
    for i, (a, b) in enumerate(stat["contrasts"]):
        point = curve["estimate"][i]
        se = curve["se"][i]
        shift = details["trace_shift"][i]
        veto = survival.reasons(details["screen"][a]) + survival.reasons(
            details["screen"][b]
        )
        if veto and (
            point is not None or se is not None or curve["status"][i] != veto[0]
        ):
            raise ValueError("Unresolved survival contrast")
        direction = 1 if a > b else -1
        canonical = (
            None if point is None else direction * point,
            se,
            None if shift is None else direction * shift,
        )
        key = min(a, b), max(a, b)
        if seen.setdefault(key, canonical) != canonical:
            raise ValueError("Inconsistent repeated or reversed survival contrast")


def _uncertainty_possible(name, cohort, stat, details):
    n = details["state_retained"]
    m = details["reference_retained"]
    overlap = details["shared_retained"]
    if name.endswith("_spread") or name.endswith(
        (
            "phase_per_relative_epsilon",
            "residual_times_time",
            "max_split_phase",
            "max_norm_error",
        )
    ):
        return False
    if name == "distinct_purity":
        return n > 2
    if name in _PURITY or name == "delta_survival":
        return n > 1
    if stat["law"] != "measured" or not m:
        if name in _REFERENCE:
            return stat["law"] == "analytical" or m > 0
        return n > 1
    strata = [overlap]
    if cohort != "reference":
        strata.append(n - overlap)
    if cohort != "state":
        strata.append(m - overlap)
    return any(strata) and 1 not in strata


def _check_curve(curve, name, cohort, stat, details):
    diagnostic = name in ("raw_kl", "leakage", "max_norm_error") or name.endswith(
        ("phase_per_relative_epsilon", "residual_times_time", "max_split_phase")
    )
    calibration = name in _REFERENCE or name == "power_spread"
    for j, point in enumerate(curve["estimate"]):
        se = curve["se"][j]
        reason = curve["status"][j]
        if (
            (point is not None)
            != (reason in ("ok", "diagnostic_only", "outside_unit_interval"))
            or (se is not None) != (curve["se_status"][j] == "ok")
            or se is not None
            and point is None
            and reason != "range"
            or se is not None
            and not _uncertainty_possible(name, cohort, stat, details)
            or reason == "diagnostic_only"
            and not diagnostic
            or reason == "outside_unit_interval"
            and name not in ("power", "deficit")
        ):
            raise ValueError("Inconsistent state availability")
        if name == "delta_survival":
            continue
        screen = details["screen"][j]
        if (
            not diagnostic
            and not calibration
            and survival.reasons(screen)
            and point is not None
        ):
            raise ValueError("A state veto excludes this estimate")
        if (
            not diagnostic
            and cohort in ("reference", "joint")
            and not details["reference_retained"]
            and stat["law"] != "analytical"
            and point is not None
        ):
            raise ValueError("No reference support")
        if (
            stat["law"] in ("fixed", "measured")
            and not diagnostic
            and (calibration or cohort == "joint")
            and details.get("reference_screen", details["screen"])[j].get(
                "phase_unresolved"
            )
            and (point is not None or se is not None)
        ):
            raise ValueError("A reference phase veto excludes this estimate")
        if name == "survival" and point is not None:
            coordinate = details["coordinates"][j]
            if (
                point > 0.5
                and coordinate != "complement"
                or point < 0.5
                and coordinate != "direct"
                or (not curve["x"][j] or screen["all_common_phase"])
                and point != 1
            ):
                raise ValueError("Inconsistent survival coordinate or common phase")
    if name == "delta_survival":
        _check_pairs(stat, details, curve)


def validate(plan, m, values):
    stat = m["statistic"]
    support = _support(stat, m["count"], m["failures"])
    if any(
        len(reasons) != 1 or reasons[0] not in survival.REASONS
        for _, reasons in m["failures"]
    ):
        raise ValueError("Invalid state exclusion")
    design = _design(plan, stat, support)
    details = m["diagnostics"]
    extra = {"coordinates", "screen", "observation_digest"}
    if not re.fullmatch("[0-9a-f]{64}", details["observation_digest"]):
        raise ValueError("Invalid state observation digest")
    if stat["states"] != stat["reference"]:
        extra.add("reference_screen")
        external = details["reference_screen"]
        if type(external) is not list or len(external) != len(plan.times):
            raise ValueError("Missing reference diagnostics")
        for j, screen in enumerate(external):
            item = survival.Evidence(
                **{k: screen[k] for k in asdict(survival.Evidence()) if k in screen}
            )
            if item.diagnostics(plan, support["reference_retained"], j) != screen:
                raise ValueError("Invalid reference evidence")
    if stat["contrasts"]:
        extra.add("trace_shift")
        shift = details["trace_shift"]
        if len(shift) != len(stat["contrasts"]) or any(
            (x is None) != (not support["state_retained"])
            or x is not None
            and (type(x) is not float or not np.isfinite(x))
            for x in shift
        ):
            raise ValueError("Invalid survival trace discrepancy")
    if set(details) != design.keys() | extra or any(
        details[k] != v for k, v in design.items()
    ):
        raise ValueError("Invalid state support or design")
    n = support["state_retained"]
    if any(
        type(details[k]) is not list or len(details[k]) != len(plan.times)
        for k in ("screen", "coordinates")
    ):
        raise ValueError("Missing state diagnostics")
    for j, (screen, coordinate) in enumerate(
        zip(details["screen"], details["coordinates"], strict=True)
    ):
        evidence = survival.Evidence(
            **{k: screen[k] for k in asdict(survival.Evidence()) if k in screen}
        )
        if evidence.diagnostics(plan, n, j) != screen or coordinate not in (
            ("direct", "complement") if n else ("unavailable",)
        ):
            raise ValueError("Invalid state diagnostics")
    names = set()
    for label, name, _, cohort in _labels(plan, stat):
        names.add(label)
        pair = name == "delta_survival"
        x = list(map(float, range(len(stat["contrasts"])))) if pair else list(plan.times)
        if label not in values:
            raise ValueError("Missing state quantity")
        c = values[label]
        _check_curve(c, name, cohort, stat, details)
        if (
            c["x"] != x
            or c["axis"] != ("ordered pair" if pair else "1/E")
            or c["units"] != "1"
            or c["retained"] != [_size(support, cohort, "retained")] * len(x)
        ):
            raise ValueError("Invalid state curve or support")
        if (
            not n
            and cohort != "reference"
            and any(v is not None for v in c["estimate"] + c["se"])
        ):
            raise ValueError("No state support")
    if (
        names != values.keys()
        or values["survival"] != values["populations_" + str(plan.initial)]
    ):
        raise ValueError("Inconsistent basis labels or seed survival")


def prediction(parent, plan, law, key):
    if law != "analytical" or key not in parent.values:
        raise ValueError("Specify an independent analytical population comparison")
    g = plan.generation
    frame = states._frame(g)
    power, deficit = states._reference_power(g, frame, np.asarray(plan.times))
    stat = parent.metadata["statistic"]
    scalar = g.law == "SYK" and stat["benchmark"] != "partner"
    p = populations(
        power,
        deficit=deficit,
        dimension=plan.dimension,
        initial_index=plan.initial,
        frame=frame,
        partner=states._partner(plan),
        scalar=scalar,
    )
    if key == "survival":
        y = p[plan.initial]
    elif key.startswith("populations_") and key.removeprefix("populations_").isdigit():
        y = p[int(key.removeprefix("populations_"))]
    elif key == "delta_survival":
        y = [
            p[plan.initial, i] - p[plan.initial, j]
            if p[plan.initial, i] <= 0.5 or p[plan.initial, j] <= 0.5
            else state_statistics._complement(p, plan.initial)[j]
            - state_statistics._complement(p, plan.initial)[i]
            for i, j in stat["contrasts"]
        ]
    else:
        raise ValueError("Use survival or a basis population for this comparison")
    return dict(
        parent_id=parent.id,
        law=law,
        quantity=key,
        units="1",
        source=(
            "uniform blocks"
            if g.law == "Poisson"
            else "semicircle and bulk approximation"
        )
        + " "
        + frame
        + (" benchmark" if g.law == "SYK" else ""),
        value=list(map(finite, y)),
        status=["ok" if np.isfinite(x) else "unsupported" for x in y],
    )
