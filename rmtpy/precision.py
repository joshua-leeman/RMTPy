import csv
import math
from decimal import ROUND_CEILING, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache

import psutil
from scipy.special import ndtri, stdtrit

from . import ensemble_grid, intervals
from .ensemble_store import EnsembleResult, encode, identity, verify


def _grid_axis(plan, spec, key, values, memory=None):
    stat = spec["statistic"]
    family = ensemble_grid.family(plan)
    if values is None:
        if plan.experiment == "spectra":
            strata = stat.get("strata")
            prefixes = (
                [""] if strata is None else [f"stratum{j}_" for j in range(len(strata))]
            )
            axes = family._axes(stat)
            for prefix in prefixes:
                if key.startswith(prefix) and key[len(prefix) :] in axes:
                    return axes[key[len(prefix) :]]
            raise ValueError("Unknown spectral quantity or stratum")
        if plan.experiment == "states":
            for label, name, _, _ in family._labels(plan, stat):
                if label == key:
                    if name == "delta_survival":
                        return list(range(len(stat["contrasts"]))), "ordered pair", "1"
                    return plan.times, "1/E", "1"
            raise ValueError("Unknown population statistic")
        if plan.experiment == "delays":
            values = family.DelaySummary(plan, stat).estimates()[0]
            if stat.get("transmission") in family.MEASURED:
                for i in range(len(plan.multipliers)):
                    for a in range(plan.contacts.channels):
                        values[f"m{i}_T_{a}"] = values[f"m{i}_mean"] | dict(units="1")
        else:
            values = ensemble_grid.GridReduction(
                spec, plan, memory=memory
            ).summary.estimates()[0]
    if key not in values:
        raise ValueError("Unknown grid quantity")
    curve = values[key]
    return curve["x"], curve["axis"], curve["units"]


def _axis(plan, spec, key, values, memory=None):
    if spec["version"] == 2:
        return _grid_axis(plan, spec, key, values, memory)
    if not (
        key == "estimate"
        or key == "deficit"
        and spec.get("observable") == "ordinary"
        or key == "plugin"
        and (spec["groups"] or spec.get("observable") in ("T", "delta_T", "sum_T"))
    ):
        raise ValueError("Unknown scalar quantity")
    return [0.0], "scalar", spec["units"]


def _targets(options, request, n):
    for k in (
        "difference",
        "discrepancy",
        "half_width",
        "relative",
        "near_zero",
        "scale",
    ):
        if k in options:
            request[k] = list(
                map(
                    intervals.number if k == "scale" else intervals.positive,
                    intervals.vector(options[k], n),
                )
            )
    if "relative" in request:
        if "half_width" in request or not {"near_zero", "scale"} <= request.keys():
            raise ValueError(
                "Relative precision requires an ex ante scale and a positive near-zero scale floor"
            )
    elif "near_zero" in request or "scale" in request:
        raise ValueError("Only relative targets use a scale or scale floor")
    if "discrepancy" in request and "reference" not in options:
        raise ValueError("Specify the benchmark for a theory discrepancy")
    for j in range(n):
        _target(request, j)


def _target(r, j):
    if "half_width" in r:
        return r["half_width"][j]
    if "relative" in r:
        scale = max(abs(r["scale"][j]), r["near_zero"][j])
        exact = Fraction(r["relative"][j]) * Fraction(scale)
    elif "difference" in r:
        exact = Fraction(r["difference"][j]) / 4
    else:
        return None
    try:
        return intervals.positive(-_up(-exact))
    except OverflowError:
        raise ValueError("Unrepresentable precision target") from None


def prepare(plan, spec, options, values=None, *, memory=None):
    if type(options) is not dict or set(options) - {
        "units",
        "quantity",
        "positions",
        "level",
        "shortfall",
        "confidence",
        "scope",
        "conditional",
        "difference",
        "discrepancy",
        "half_width",
        "relative",
        "scale",
        "near_zero",
        "reference",
        "method",
        "assume_complete",
        "numerical_error",
        "stopping",
        "evidence",
        "population",
    }:
        raise ValueError("Specify a precision request with known fields")
    key = intervals.label(options.get("quantity", "estimate"))
    x, _, units = _axis(plan, spec, key, values, memory)
    if options.get("units") != units:
        raise ValueError("Specify the physical units of the selected quantity")
    positions = options.get("positions", list(range(len(x))))
    if (
        type(positions) not in (list, tuple)
        or not positions
        or any(type(i) is not int or not 0 <= i < len(x) for i in positions)
        or len(set(positions)) != len(positions)
    ):
        raise ValueError("Select distinct ordered positions from the requested grid")
    n = len(positions)
    method = intervals.label(options.get("method", "normal"))
    if method not in ("normal", "student", "hoeffding"):
        raise ValueError("Unknown interval method")
    request = dict(
        units=units,
        quantity=key,
        positions=list(positions),
        method=method,
        population=intervals.label(options.get("population", "indexed Hamiltonians")),
        stopping=intervals.label(options.get("stopping", "fixed")),
        **intervals.policy(
            options.get("level", 0.95),
            options.get("shortfall", 0.01),
            options.get("confidence", 0.95),
            options.get("scope", "pointwise"),
            options.get("conditional"),
        ),
    )
    _targets(options, request, n)
    if "reference" in options:
        request["reference"] = intervals.reference(options["reference"], units, n)
    if "assume_complete" in options:
        if type(options["assume_complete"]) is not bool or method != "hoeffding":
            raise ValueError(
                "Use a complete iid observation assumption only for the bounded method"
            )
        request["assume_complete"] = options["assume_complete"]
    if "numerical_error" in options:
        error = intervals.number(options["numerical_error"])
        if error < 0:
            raise ValueError("Require an absolute numerical error allowance")
        request["numerical_error"] = error
    if "evidence" in options:
        from . import calibration

        proof = calibration.validate(options["evidence"])
        if proof["signature"] == signature(spec, request) and (
            any(encode(request[k]) != encode(v) for k, v in proof["criteria"].items())
            or proof["target"]["units"] != units
            or len(proof["target"]["value"]) != n
        ):
            raise ValueError("Inconsistent calibration procedure or target dimensions")
        request["evidence"] = proof
    return request


def publication_bytes(request):
    return len(encode(request)) + 4096 + 2048 * len(request["positions"])


def check_memory(request):
    if 20 * publication_bytes(request) > psutil.virtual_memory().available // 2:
        raise MemoryError("Insufficient memory for the requested precision report")


def signature(m, r):
    plan = dict(m["plan"])
    plan["sequence"] = dict(generation=plan["sequence"]["generation"])
    statistic = {
        k: m.get(k)
        for k in (
            "version",
            "measurement_id",
            "count",
            "direction",
            "groups",
            "method",
            "grouping",
            "units",
            "observable",
            "time",
            "contrast",
            "channel",
            "statistic",
            "environment",
            "uncertainty",
        )
    }
    procedure = {k: v for k, v in r.items() if k != "evidence"}
    return identity(
        dict(edition="fixed-H-v1", plan=plan, statistic=statistic, procedure=procedure)
    )


def span(m, r):
    key = r["quantity"]
    stat = m.get("statistic", {})
    if (
        m["plan"]["sequence"]["generation"]["law"] == "fixed"
        or r["conditional"]
        or r["population"] != "indexed Hamiltonians"
    ):
        return None
    if m["version"] == 1:
        if m.get("observable") in ("survival", "ordinary"):
            return 1
        if m.get("observable") == "delta_survival":
            return 2
    elif m["plan"]["experiment"] == "states" and stat.get("states") is None:
        if key in ("survival", "delta_survival", f"populations_{m['plan']['initial']}"):
            return 2 if key == "delta_survival" else 1
    elif (
        stat.get("kind") == "power"
        and stat.get("coordinate") == "raw"
        and stat.get("window") is None
        and stat.get("strata") is None
        and stat.get("against") is None
    ):
        if key in ("ordinary", "deficit", "delta_ordinary"):
            return 2 if key == "delta_ordinary" else 1
    return None


def _comparisons(r):
    return len(r["positions"]) if r["scope"] == "simultaneous" else 1


@lru_cache(maxsize=64)
def _constant(level, width, k):
    with localcontext() as ctx:
        ctx.prec = 768
        alpha = 1 - Decimal(level)
        return Decimal(width) ** 2 * (2 * k / alpha).ln() / 2


def _up(x):
    f = float(x)
    return math.nextafter(f, math.inf) if f < x else f


def bounded(r, width, n, target):
    with localcontext() as ctx:
        ctx.prec = 768
        term = _constant(r["level"], width, _comparisons(r))
        error = Decimal(r["numerical_error"])
        radius = _up((term / n).sqrt() + error)
        needed = None
        if target is not None and Decimal(target) > error:
            limit = term / (Decimal(target) - error) ** 2
            needed = int(limit.to_integral_value(rounding=ROUND_CEILING))
        return radius, needed


def _empirical(r, se, df):
    tail = (1 - r["level"]) / (2 * _comparisons(r))
    if se is None or df < 1:
        return None
    factor = float(-ndtri(tail) if r["method"] == "normal" else -stdtrit(df, tail))
    half = se * factor + r.get("numerical_error", 0)
    if not math.isfinite(half) or half < 0 or (se and not half):
        return None
    return half


def _observation(m, v, key, i):
    if m["version"] == 2:
        c = v[key]
        return {
            k: c[k][i] for k in ("x", "retained", "estimate", "se", "status", "se_status")
        } | dict(axis=c["axis"])
    se = v.get("plugin_se" if key == "plugin" and not m["groups"] else "se")
    return dict(
        axis="scalar",
        x=0.0,
        retained=m["retained"],
        estimate=v[key],
        se=se,
        status=m["status"],
        se_status="ok" if se is not None else "unavailable",
    )


def _comparison(r, j, point):
    if "reference" not in r:
        return {}
    benchmark = r["reference"]["value"][j]
    residual = None if point is None else point - benchmark
    valid = residual is not None and math.isfinite(residual)
    return dict(
        reference=benchmark,
        reference_radius=r["reference"]["radius"][j],
        residual=residual if valid else None,
        absolute_residual=abs(residual) if valid else None,
        comparison_status="ok" if valid else "unavailable" if point is None else "range",
    )


def _limits(point, radius):
    if (
        radius is None
        or not math.isfinite(2 * radius)
        or not math.isfinite(abs(point) + radius)
    ):
        return None
    x, h = Fraction(point), Fraction(radius)
    lo, hi = -_up(h - x), _up(x + h)
    if math.isfinite(lo) and math.isfinite(hi) and math.isfinite(hi - lo):
        return lo, hi
    return None


def _occupied(m):
    if m.get("groups"):
        return sum(bool(n) for n in m["sizes"])
    if m.get("statistic", {}).get("groups"):
        counts = (sum(bool(n) for n in sizes) for sizes in m["diagnostics"]["support"])
        return min((n for n in counts if n >= 3), default=0)
    return None


def _candidate(m, r, o, target):
    if o["estimate"] is None:
        return "unavailable", None, None
    if o["status"] in ("diagnostic_only", "outside_unit_interval"):
        return o["status"], None, None
    if r["stopping"] != "fixed":
        return "stopping_rule", None, None
    if r["method"] == "hoeffding":
        width = span(m, r)
        if width is None:
            return "unjustified_range", None, None
        if not r.get("assume_complete") or "numerical_error" not in r:
            return "missing_assumptions", None, None
        if o["retained"] != m["count"] or m["failures"]:
            return "incomplete_support", None, None
        if m["plan"]["experiment"] == "states":
            times = m["plan"]["times"]
            if r["numerical_error"] == 0:
                return "missing_numerical_allowance", None, None
            if (
                r["quantity"] == "delta_survival"
                and abs(m["diagnostics"]["trace_shift"][o["position"]])
                > r["numerical_error"]
            ):
                return "trace_shift_exceeds_allowance", None, None
            if (
                m.get("observable") == "delta_survival"
                or r["quantity"] == "delta_survival"
            ):
                a, b = (
                    m["contrast"]
                    if m["version"] == 1
                    else m["statistic"]["contrasts"][o["position"]]
                )
                if (
                    abs(times[a]) == abs(times[b])
                    and abs(o["estimate"]) > r["numerical_error"]
                ):
                    return "evenness_error_exceeds_allowance", None, None
        half, needed = bounded(r, width, m["count"], target)
    else:
        df = o["df"] if o["df"] is not None else o["retained"] - 1
        if o["se"] is None or df < 1:
            return "unavailable_error", None, None
        half = _empirical(r, o["se"], df)
        needed = None
    limits = _limits(o["estimate"], half)
    if limits is None:
        return "range", None, None
    return None, (half, *limits), needed


def report(m, v, r, *, trial=False):
    from . import calibration

    key = r["quantity"]
    sig = signature(m, r)
    proof = r.get("evidence")
    reason = calibration.mismatch(proof, m, sig) if proof else None
    simultaneous = r["scope"] == "simultaneous"
    groups = _occupied(m) if r["method"] == "student" else None
    points = []
    for j, i in enumerate(r["positions"]):
        o = _observation(m, v, key, i)
        o["position"] = i
        units = o["retained"] if groups is None else min(o["retained"], groups)
        o["df"] = max(0, units - 1) if r["method"] == "student" else None
        target = _target(r, j)
        why, bounds, needed = _candidate(m, r, o, target)
        if not why and not trial:
            if reason:
                why = reason
            elif proof:
                status = proof["results"][0 if simultaneous else j]["status"]
                if status != "supported":
                    why = status
            elif r["method"] != "hoeffding":
                why = "no_applicable_calibration"
        points.append(
            dict(
                **o,
                **_comparison(r, j, o["estimate"]),
                target=target,
                required_count=needed,
                reason=why,
                bounds=bounds,
            )
        )
    complete = all(p["reason"] is None for p in points)
    for p in points:
        if simultaneous and not complete and not p["reason"]:
            p["reason"] = "incomplete_grid"
        bounds = p.pop("bounds")
        target = p["target"]
        if p["reason"]:
            p.update(
                lower=None,
                upper=None,
                construction_half_width=None,
                half_width=None,
                full_width=None,
                required_count=None,
                shortfall=None,
                precision="unsupported",
            )
        else:
            constructed, lo, hi = bounds
            full = _up(Fraction(hi) - Fraction(lo))
            half = _up((Fraction(hi) - Fraction(lo)) / 2)
            gap = None if target is None else max(0.0, half - target)
            p.update(
                lower=lo,
                upper=hi,
                half_width=half,
                full_width=full,
                construction_half_width=constructed,
                shortfall=gap,
                precision="unspecified"
                if target is None
                else "shortfall"
                if gap
                else "met",
            )
    return dict(
        request=r,
        signature=sig,
        points=points,
        basis="Hoeffding for complete iid bounded observations with absolute error allowance"
        if r["method"] == "hoeffding"
        else "Prespecified deletion-SE procedure requiring matched independent calibration",
        comparisons=_comparisons(r),
        scope=r["scope"],
        nominal=r["level"],
        supported=complete,
    )


def assess(result, *, precision):
    """Evaluate a precision request against a verified compact parent.

    Match quantity, zero-based positions and units to stored values. Return the
    report without updating the parent. Missing support and unsupported interval
    claims remain explicit. Unavailable fields or incompatible units are rejected.
    """
    if not isinstance(result, EnsembleResult):
        raise ValueError("Select a compact numerical parent")
    verify(result)
    m = result.metadata
    request = prepare(ensemble_grid.restore_plan(m), m, precision, result.values)
    check_memory(request)
    return report(m, result.values, request)


def export(result, destination):
    details = result.metadata.get("precision")
    if not details:
        raise ValueError("No saved precision request")
    request = details["request"]
    common = dict(
        id=result.id,
        quantity=request["quantity"],
        units=request["units"],
        method=request["method"],
        scope=request["scope"],
        level=request["level"],
        signature=details["signature"],
    )
    with destination.open("x", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=[*common, *details["points"][0]])
        output.writeheader()
        for point in details["points"]:
            output.writerow(common | point)
    return destination
