import json
import math
from dataclasses import dataclass

import numpy as np

from . import calibration, ensemble, precision
from . import ensemble_resources as resources
from . import ensemble_timing as timing
from .draws import draw_index, unsigned
from .ensemble_store import directory, encode, identity
from .records import environment

MAX_COUNT = (1 << 64) - 1


@dataclass(frozen=True)
class EnsembleSchedule:
    request: dict
    limits: dict
    forecast: dict
    candidates: tuple
    selected: dict | None
    comparison_seconds: float
    checksum: str

    @property
    def count(self):
        return self.selected["count"] if self.selected else 0

    @property
    def shortfall(self):
        target = self.request["count"] or self.forecast.get("required_count")
        return None if target is None else max(0, target - self.count)

    @property
    def precision_shortfall(self):
        needed = self.forecast.get("required_count")
        return None if needed is None else max(0, needed - self.count)

    def verify(self):
        if self.checksum != identity(
            [
                self.request,
                self.limits,
                self.forecast,
                self.candidates,
                self.selected,
                self.comparison_seconds,
            ]
        ):
            raise ValueError("Modified ensemble schedule")
        if not self.selected:
            raise ValueError("No feasible ensemble calculation")


def _budget(options):
    if options is None:
        return {}
    if type(options) is not dict:
        raise ValueError("Specify resource bounds by name")
    for k, v in options.items():
        if k in ("max_attempts", "max_bytes", "max_memory", "max_inodes", "cores"):
            if type(v) is not int or v < 0:
                raise ValueError("Use nonnegative integer budgets")
        elif k in ("seconds", "core_seconds"):
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("Use finite nonnegative time budgets")
        else:
            raise ValueError("Unknown resource budget")
    return options.copy()


def _indices(stat, count):
    if stat is None:
        return 1, None
    if type(stat) is not dict:
        raise ValueError("Specify a grid statistic")
    cohorts = [stat.get(k) for k in ("states", "indices", "reference")]
    strata = stat.get("strata") or []
    highest = max((i for part in strata for i in part), default=1)
    pinned = (count or highest) if strata else None
    if any(x is not None for x in cohorts):
        pinned = count or max(i for part in cohorts if part is not None for i in part)
    if stat.get("spacing") is not None:
        spacing = np.asarray(stat["spacing"])
        if spacing.ndim == 2:
            pinned = len(spacing)
        if type(stat["spacing"]) is dict:
            raise ValueError("Provide the actual indexed spacings")
    return highest, pinned


def _state_support(plan, stat, key, count):
    from . import state_grid

    name, cohort = next(
        (name, cohort)
        for label, name, _, cohort in state_grid._labels(plan, stat)
        if label == key
    )
    n = len(stat["states"]) if stat["states"] else count
    m = len(stat["reference"]) if stat["reference"] else count
    if stat["law"] not in ("fixed", "measured"):
        m = 0
    support = dict(
        state_retained=n, reference_retained=m, shared_retained=n + m - count if m else 0
    )
    return state_grid._uncertainty_possible(name, cohort, stat, support)


def _minimum(plan, spec):
    stat = spec.get("statistic", {})
    exp = spec["plan"]["experiment"]
    r = spec.get("precision", {})
    se = bool(r and r["method"] != "hoeffding")
    key = r.get("quantity", "estimate")
    groups = stat.get("groups") or spec.get("groups")
    if groups:
        if stat.get("indices"):
            for k in ("indices", "reference"):
                if len({(i - 1) % groups for i in stat[k]}) < 3:
                    return 3, "fewer than three occupied groups"
        return 3, None
    if exp == "transmission":
        plug = key == "plugin" or "_plugin" in key or "_mean_" in key
        point = 1 if plug else 2
        needed = point + int(se)
        if stat.get("indices") and (
            len(stat["indices"]) < needed
            or (not r or key.startswith("delta_"))
            and len(stat["reference"]) < (point if stat["conditional"] else needed)
        ):
            return needed, "insufficient distinct transmission support"
        return needed, None
    needed = (
        1
        + int(se)
        + int(
            "connected" in key
            or key.endswith("_spread")
            or key in ("correlation", "distinct_purity")
        )
    )
    if r and stat.get("strata"):
        j = int(key.split("_")[0].removeprefix("stratum"))
        if len(stat["strata"][j]) < needed:
            return needed, "insufficient selected stratum support"
    if exp == "delays" and stat.get("estimator"):
        needed = (2 if stat["estimator"] == "distinct" else 1) + int(se)
        if stat.get("indices") and (
            len(stat["indices"]) < 1 + int(se and "_T_" not in key)
            or len(stat["reference"]) < needed
        ):
            return needed, "insufficient independent delay or transmission support"
        return needed, None
    if se and exp == "states" and stat:
        n = spec["count"] if stat["states"] or stat["reference"] else needed
        if not _state_support(plan, stat, key, n):
            return needed, "insufficient selected state support for deletions"
    return needed, None


def _forecast(spec):
    r = spec.get("precision")
    if not r:
        return {}
    targets = [precision._target(r, j) for j in range(len(r["positions"]))]
    proof = r.get("evidence")
    reason = (
        calibration.mismatch(proof, spec, precision.signature(spec, r)) if proof else None
    )
    if proof and not reason:
        reason = next(
            (x["status"] for x in proof["results"] if x["status"] != "supported"), None
        )
    width = precision.span(spec, r)
    if not reason:
        if r["stopping"] != "fixed":
            reason = "stopping_rule"
        elif r["method"] != "hoeffding":
            reason = (
                "width_unknown_from_coverage" if proof else "no_applicable_calibration"
            )
        elif width is None:
            reason = "unjustified_range"
        elif not r.get("assume_complete") or "numerical_error" not in r:
            reason = "missing_assumptions"
        elif spec["plan"]["experiment"] == "states" and not r["numerical_error"]:
            reason = "missing_numerical_allowance"
        elif any(x is None for x in targets):
            reason = "no_width_target"
        elif min(targets) <= r["numerical_error"]:
            reason = "target_at_or_below_numerical_allowance"
    required = None
    if not reason:
        _, required = precision.bounded(r, width, 1, min(targets))
    return dict(
        targets=targets,
        required_count=required,
        reason=reason,
        span=width,
        basis="fixed count, complete iid support, specified error allowance, before endpoint rounding"
        if required
        else None,
    )


def _selection(spec, original):
    if spec["version"] == 1:
        return {k: v for k, v in original.items() if v is not None}
    stat = spec["statistic"].copy()
    if isinstance(stat.get("spacing"), dict):
        stat["spacing"] = np.asarray(
            original["statistic"]["spacing"], dtype=float
        ).tolist()
    return dict(statistic=stat)


def _runtime(samples, workers, threads, n, exact_only):
    matched = [
        (count, rows)
        for (w, t, count), rows in samples.items()
        if (w, t) == (workers, threads)
    ]
    if not matched:
        return None
    exact = [x for x in matched if x[0] == n and exact_only]
    return max(
        row["seconds"] * max(1, n / count)
        for count, rows in (exact or matched)
        for row in rows
    )


def _candidate(
    plan,
    spec,
    workers,
    threads,
    limits,
    samples,
    controls,
    minimum,
    upper,
    pinned,
    reason,
):
    cores = workers * threads
    wall = resources.ceiling(limits, cores)
    row = dict(
        workers=workers,
        threads=threads,
        cores=cores,
        count=0,
        reasons=[],
        timing=None,
        seconds_limit=wall,
    )
    if reason:
        row["reasons"].append(reason)
    if limits["cores"] is None or cores > limits["cores"]:
        row["reasons"].append(
            "unknown cores" if limits["cores"] is None else "insufficient cores"
        )
    low = max(minimum, workers, pinned or 1)
    high = min(
        upper, pinned or MAX_COUNT, limits["budget"].get("max_attempts", MAX_COUNT)
    )
    if high < low:
        row["reasons"].append("no admissible count within attempt and index limits")
    if row["reasons"]:
        return row
    measured = max(
        (
            m["peak_memory"]
            for (w, t, _), group in samples.items()
            if (w, t) == (workers, threads)
            for m in group
        ),
        default=0,
    )

    def check(n, *, exact=True):
        cost = resources.estimate(
            plan,
            dict(spec, count=n),
            workers,
            threads,
            limits,
            controls["retries"],
            measured,
        )
        issues = resources.insufficient(limits, cost)
        estimate = _runtime(samples, workers, threads, n, exact)
        if wall is not None:
            if estimate is None:
                issues.append("missing time evidence")
            elif estimate > wall * 0.95:
                issues.append("insufficient elapsed or core time")
        return issues, cost, estimate

    observed = [
        n
        for w, t, n in samples
        if (w, t) == (workers, threads) and low <= n <= high and not check(n)[0]
    ]
    bottom = low
    if check(low, exact=False)[0]:
        low = 0
    else:
        while low < high:
            mid = (low + high + 1) // 2
            if check(mid, exact=False)[0]:
                high = mid - 1
            else:
                low = mid
    low = max(low, *observed) if observed else low
    issues, cost, estimated = check(low or bottom)
    row.update(
        reasons=issues,
        count=low,
        cost=cost,
        forecast_seconds=estimated,
        timing=timing.timing(samples, workers, threads, low),
    )
    return row


def plan_ensemble(
    plan,
    *,
    store,
    scratch,
    count=None,
    precision=None,
    budget=None,
    workers=None,
    threads=None,
    objective="efficient",
    efficiency=0.7,
    reserve=0.5,
    measurements=(),
    regime="fresh",
    retries=1,
    checkpoint_every=None,
    checkpoint_seconds=None,
    adaptive=False,
    retention="automatic",
    **selection,
):
    """Evaluate feasible compact calculations without sampling.

    Specify a count, a precision request or resource bounds. Supply existing
    separate store and scratch directories and pass the scientific selection as
    for ensemble. measurements here contains matching timing evidence. budget can
    restrict cores, max_memory, max_bytes, max_inodes, max_attempts, seconds and
    core_seconds.

    Return an EnsembleSchedule. Check selected, count, shortfall, forecast and
    candidate reasons before execution. If the planner selects no configuration,
    the schedule reports count zero. Explicit limits cannot enlarge detected
    capacity.

    Invalid settings raise before execution. Timing comparisons depend on the
    workload and regime. A cost forecast describes allocated work under the stated
    model.
    """
    if scratch is None:
        raise ValueError("Specify explicit scratch for the planned run")
    store, scratch = directory(store), directory(scratch)
    if (
        scratch.is_relative_to(store)
        or store.is_relative_to(scratch)
        or scratch == scratch.cwd()
    ):
        raise ValueError("Keep store and scratch separate")
    if (
        objective not in ("efficient", "time", "cost")
        or type(efficiency) not in (int, float)
        or not 0 < efficiency <= 1
    ):
        raise ValueError(
            "Specify a timing objective and positive efficiency threshold through one"
        )
    if type(reserve) not in (int, float) or not 0 <= reserve < 1:
        raise ValueError("Specify a memory reserve fraction")
    if retention not in ("automatic", "manual", "receipt") or regime not in (
        "cold",
        "warm",
        "fresh",
    ):
        raise ValueError("Unknown retention or measurement regime")
    if count is not None and (type(count) is not int or count != draw_index(count)):
        raise ValueError("Specify a fixed count of Hamiltonians")
    for x in (workers, threads):
        if x is not None and (type(x) is not int or not 1 <= x < 2**32):
            raise ValueError("Use positive worker and numerical thread counts")
    retries = unsigned(retries, bits=32, name="retries")
    policy = ensemble.checkpoint_policy(
        checkpoint_every, checkpoint_seconds, adaptive, True
    )
    controls = dict(
        checkpoint_every=policy[0],
        checkpoint_seconds=policy[1],
        adaptive=policy[2],
        retries=retries,
        retention=retention,
    )
    budget = _budget(budget)
    if not count and precision is None and not budget:
        raise ValueError("Specify a count, precision or budget")
    limits = resources.limits(store, scratch, budget, reserve)
    minimum, pinned = _indices(selection.get("statistic"), count)
    probe = pinned or (minimum if budget else count or minimum)
    system = dict(environment()) | timing.settings(threads or 1)
    try:
        spec, _ = ensemble.prepare(
            plan,
            count=probe,
            scratch=scratch,
            system=system,
            precision=precision,
            memory=limits["memory"] or 0,
            **selection,
        )
    except MemoryError:
        issue = (
            "unknown memory"
            if limits["memory"] is None
            else "insufficient memory for precision setup"
        )
        data = (
            dict(count=count, precision=precision),
            limits,
            dict(reason=issue),
            (dict(count=0, reasons=[issue]),),
            None,
            0.0,
        )
        return EnsembleSchedule(*data, identity(data))
    options = _selection(spec, selection)
    key = timing.workload(spec, controls)
    samples = timing.validate(measurements, key, regime)
    terms = _forecast(spec)
    floor, reason = _minimum(plan, spec)
    minimum = max(minimum, floor)
    required = terms.get("required_count")
    if (
        count is None
        and not required
        and not (
            budget.keys()
            & {"max_attempts", "max_bytes", "max_memory", "seconds", "core_seconds"}
        )
    ):
        reason = "no supported count forecast or bounding budget"
    if pinned and count and pinned != count:
        raise ValueError("Indexed request does not match the fixed count")
    if count is None and required and required > MAX_COUNT and not budget:
        reason = "required count exceeds the index space"
    upper = min(count or required or MAX_COUNT, MAX_COUNT)
    if not budget:
        pinned = pinned or upper
    override = workers is not None or threads is not None
    layouts = {(workers or 1, threads or 1)}
    if not override:
        layouts.update((w, t) for w, t, _ in samples)
    candidates = []
    for w, t in sorted(layouts):
        primary = _candidate(
            plan, spec, w, t, limits, samples, controls, minimum, upper, pinned, reason
        )
        candidates.append(primary)
        if w * t > 1 and not override and not pinned:
            for workers_at_n, threads_at_n, n in samples:
                if (
                    (w, t) == (workers_at_n, threads_at_n)
                    and minimum <= n <= upper
                    and n != primary["count"]
                ):
                    candidates.append(
                        _candidate(
                            plan,
                            spec,
                            w,
                            t,
                            limits,
                            samples,
                            controls,
                            minimum,
                            upper,
                            n,
                            reason,
                        )
                    )
    candidates = tuple(candidates)
    chosen = timing.choose(candidates, objective, efficiency, override)
    n = chosen["count"] if chosen else 0
    if n:
        spec["count"] = n
        spec["environment"].update(timing.settings(chosen["threads"]))
        if n != probe and "evidence" in spec.get("precision", {}):
            from .precision import prepare

            spec["precision"] = prepare(plan, spec, precision, memory=limits["memory"])
        terms = _forecast(spec)
        if terms.get("required_count"):
            from .precision import bounded

            terms["half_width"] = bounded(spec["precision"], terms["span"], n, None)[0]
    request = dict(
        count=count,
        precision=spec.get("precision"),
        plan=spec["plan"],
        selection=options,
        controls=controls,
        store=str(store),
        scratch=str(scratch),
        workload=key,
        regime=regime,
        objective=objective,
        efficiency=efficiency,
        override=override,
        environment=spec["environment"],
    )
    request = json.loads(encode(request))
    cost = sum(m["seconds"] for group in samples.values() for m in group)
    data = (request, limits, terms, candidates, chosen, cost)
    return EnsembleSchedule(*data, identity(data))
