from types import SimpleNamespace

import numpy as np

from .ensemble_grid import finite, numbers, series
from .families import spectra
from .power import deletion_error, window_spec
from .reduction import Moment
from .survival_moments import _root


def _mapping(data):
    coordinate = data.get("coordinate", "raw")
    degree = data.get("degree")
    if (
        coordinate not in ("raw", "ensemble", "fit")
        or (coordinate == "fit") != (degree is not None)
        or degree is not None
        and (type(degree) is not int or degree < 1)
    ):
        raise ValueError("Use raw, ensemble, or fit with a positive degree")
    return dict(coordinate=coordinate, degree=degree)


def _power(data):
    if (
        type(data) is not dict
        or set(data) - {"times", "window", "coordinate", "degree"}
        or "times" not in data
    ):
        raise ValueError("Specify a spectral power grid")
    window = data.get("window")
    if window is not None and (
        type(window) is not dict
        or any(
            type(v) not in (float, int)
            for k, v in window.items()
            if k not in ("kind", "closed")
        )
    ):
        raise ValueError("Specify numeric window parameters")
    return dict(
        times=numbers(data["times"]), window=window_spec(window), **_mapping(data)
    )


def _strata(strata, count):
    if strata is None:
        return None
    if type(strata) not in (list, tuple) or not strata:
        raise ValueError("Specify independent index strata")
    seen = set()
    selected = []
    for indices in strata:
        if type(indices) not in (list, tuple) or not indices:
            raise ValueError("Specify original draw indices")
        for i in indices:
            if type(i) is not int or not 1 <= i <= count or i in seen:
                raise ValueError(
                    "Require unique original indices in the requested sample"
                )
            seen.add(i)
        selected.append(sorted(indices))
    return selected


def request(plan, count, statistic):
    data = statistic.copy()
    kind = data.pop("kind", None)
    if kind == "power":
        tile = data.pop("tile", 128)
        if type(tile) is not int or not 1 <= tile <= 128:
            raise ValueError("Specify a time tile from 1 through 128")
        against = data.pop("against", None)
        contrasts = data.pop("contrasts", [])
        strata = _strata(data.pop("strata", None), count)
        settings = _power(data)
        size = len(settings["times"])
        if against is not None:
            against = _power(against)
            if len(against["times"]) != size:
                raise ValueError("Align paired coordinates explicitly")
        if type(contrasts) not in (list, tuple) or any(
            type(pair) not in (list, tuple)
            or len(pair) != 2
            or any(type(i) is not int or not 0 <= i < size for i in pair)
            for pair in contrasts
        ):
            raise ValueError("Specify ordered pairs of grid positions")
        return dict(
            kind=kind,
            **settings,
            tile=tile,
            against=against,
            contrasts=list(map(list, contrasts)),
            strata=strata,
        )
    if kind == "histogram":
        edges = numbers(data.pop("edges", None))
        quantity = data.pop("quantity", "levels")
        coefficient = data.pop("coefficient", None)
        conditional = data.pop("conditional", False)
        mapping = _mapping(data)
        if (
            set(data) - mapping.keys()
            or len(edges) < 2
            or np.any(np.diff(edges) <= 0)
            or quantity
            not in ("levels", "state_spacings", "distinct_gaps", "coefficient")
            or type(conditional) is not bool
            or (quantity == "coefficient") != (coefficient is not None)
            or coefficient is not None
            and (
                type(coefficient) is not int
                or coefficient < 0
                or mapping["coordinate"] != "raw"
            )
        ):
            raise ValueError(
                "Specify spectral histogram quantity, normalization and increasing edges"
            )
        return dict(
            kind=kind,
            edges=edges,
            quantity=quantity,
            coefficient=coefficient,
            conditional=conditional,
            **mapping,
        )
    if kind == "coefficients":
        degree = data.get("degree")
        if set(data) != {"degree", "grid"} or type(degree) is not int or degree < 0:
            raise ValueError("Specify a nonnegative degree and a physical energy grid")
        return dict(kind=kind, degree=degree, grid=numbers(data["grid"]))
    raise ValueError("Select power, histogram or coefficients")


def capacity(plan, count, stat):
    degree = max(
        stat.get("degree") or 0,
        stat.get("coefficient") or 0,
        (stat.get("against") or {}).get("degree") or 0,
    )
    width = len(stat.get("times", stat.get("edges", stat.get("grid"))))
    strata = len(stat.get("strata") or [None])
    pairs = len(stat.get("contrasts", []))
    outputs = strata * (width + pairs + degree + 1)
    transient = count * (
        2048 * stat.get("tile", 1) + 128 * (plan.dimension + width + degree + pairs)
    )
    return transient + 256 * (degree + 1) * (
        degree + 1 + plan.dimension + 65536
    ), 16384 + 4096 * outputs + count * 256


def _selection(stat):
    return {key: stat[key] for key in ("times", "coordinate", "degree", "window")}


def _evidence(run, details, positions=None):
    rows = run.rows
    selected = set(range(len(rows)) if positions is None else positions)
    omit = [
        [rows[i].index, reason]
        for i, reason in enumerate(details["excluded"])
        if i in selected and reason and reason != "outside selection"
    ]
    return dict(
        exclusions=omit,
        unresolved_multiplets=[
            rows[i].index for i in details["unresolved_multiplets"] if i in selected
        ],
    )


def _power_values(result):
    entries = {}
    for key in ("ordinary", "connected", "plugin", "ordinary_spread", "deficit"):
        if key not in result.payload:
            continue
        error = key + "_se"
        entries[key] = series(
            result.times,
            result.payload[key],
            result.payload.get(error),
            result.retained,
            axis=result.time_unit,
            units="1",
            status=result.point_status(key),
            se_status=result.point_status(error) if error in result.payload else None,
        )
    return entries


def _difference(left, right, a, b, name, first, second):
    point = left.payload[name][a] - right.payload[name][b]
    if (
        name == "ordinary"
        and "deficit" in left.payload
        and "deficit" in right.payload
        and min(left.ordinary[a], right.ordinary[b]) > 0.5
    ):
        point = right.payload["deficit"][b] - left.payload["deficit"][a]
    if not np.isfinite(point) or not first[a] or not second[b]:
        return point, None
    if (
        name == "ordinary"
        and "dephasing" in first[a]
        and "dephasing" in second[b]
        and left.details["window"] == right.details["window"]
        and left.coordinate == right.coordinate
        and left.details["degree"] == right.details["degree"]
        and max(first[a]["dephasing"], second[b]["dephasing"])
        < min(left.ordinary[a], right.ordinary[b])
    ):
        point = second[b]["dephasing"] - first[a]["dephasing"]
        return point, deletion_error(
            second[b]["phase_changes"] - first[a]["phase_changes"]
        )
    if (
        name == "ordinary"
        and "plateau" in first[a]
        and first[a]["plateau"] == second[b].get("plateau")
    ):
        point = first[a]["offset"] - second[b]["offset"]
    return point, deletion_error(first[a][name] - second[b][name])


def _contrasts(entries, key, left, right, pairs, first, second):
    for name in ("ordinary", "connected"):
        values, errors = zip(
            *(_difference(left, right, a, b, name, first, second) for a, b in pairs),
            strict=True,
        )
        reasons = []
        for a, b in pairs:
            sa, sb = left.point_status(name)[a], right.point_status(name)[b]
            reasons.append(sa if sa != "ok" else sb)
        entries[key + name] = series(
            range(len(pairs)),
            values,
            errors,
            left.retained,
            status=reasons,
            axis="ordered pair",
            units="1",
        )


def _powers(run, stat, positions):
    settings = _selection(stat)
    against = stat["against"]
    pairs = stat["contrasts"]
    tile = stat["tile"]
    evidence = dict(attempted=len(positions))
    if against:
        common = set(positions)
        for side, option in (("left", settings), ("right", against)):
            mapped, details = spectra._mapped(
                run, option["coordinate"], option["degree"], positions
            )
            evidence[side] = _evidence(run, details, positions)
            common.intersection_update(mapped)
        positions = sorted(common)

    def measure(selection, changes):
        return spectra.estimate(
            run,
            statistic=dict(kind="power", eligible=positions, **selection),
            uncertainty="delete_draw",
            changes=changes,
            tile_limit=tile,
        )

    changes = dict.fromkeys(
        range(len(settings["times"])) if against else (i for pair in pairs for i in pair)
    )
    result = measure(settings, changes)
    details = result.details
    evidence.update(_evidence(run, details, positions))
    evidence.update(
        {
            key: details[key]
            for key in (
                "normalization",
                "argument_divisor",
                "support",
                "nonempty",
                "scaled_normalization",
                "window_reason",
                "log_weight_scale",
                "effective_rows",
                "largest_share",
                "min_remaining_scaled_weight",
                "basis",
                "calibration",
            )
            if key in details and (key != "support" or settings["window"] is not None)
        }
    )
    evidence["retained"] = result.retained
    entries = _power_values(result)
    if pairs:
        _contrasts(entries, "delta_", result, result, pairs, changes, changes)
    if against:
        other = dict.fromkeys(changes)
        right = measure(against, other)
        if result.retained != right.retained:
            raise ValueError("Inconsistent paired membership")
        evidence["right"].update(
            {
                key: right.details[key]
                for key in ("window_reason", "nonempty", "support", "argument_divisor")
                if key in right.details
                and (key != "support" or against["window"] is not None)
            }
        )
        entries.update({"reference_" + k: v for k, v in _power_values(right).items()})
        _contrasts(
            entries, "paired_", result, right, [(i, i) for i in changes], changes, other
        )
    return entries, evidence


class SpectrumSummary:
    def __init__(self, plan, stat):
        self.plan = plan
        self.stat = stat
        self.histogram = stat["kind"] == "histogram"
        self.groups = {}
        self.evidence = dict(retained=0)
        if self.histogram:
            self.width = len(stat["edges"]) - 1
            self.evidence.update(
                exclusions=[],
                unresolved_multiplets=[],
                underflow=0,
                overflow=0,
                endpoints="[left,right)",
            )
        else:
            self.width = stat["degree"] + 1 + len(stat["grid"])

    def accept(self, row):
        if not row.valid:
            if self.histogram:
                self.evidence["exclusions"].append([row.index, row.reason])
            return
        run = SimpleNamespace(
            plan=self.plan,
            rows=(row,),
            membership=(
                (self.plan.sequence.master_seed, self.plan.sequence.stream, row.index),
            ),
            id="projection",
            valid=np.array([True]),
        )
        if self.histogram:
            stats = spectra.histogram(
                run, **{k: v for k, v in self.stat.items() if k != "kind"}
            )
            if stats.details["unresolved_multiplets"]:
                self.evidence["unresolved_multiplets"].append(row.index)
            if not len(stats.counts):
                self.evidence["exclusions"].append(
                    [row.index, stats.details["excluded"][0]]
                )
                return
            values = stats.counts[0]
            under, over = int(stats.underflow[0]), int(stats.overflow[0])
            self.evidence["underflow"] += under
            self.evidence["overflow"] += over
            denominator = int(values.sum()) + (
                0 if self.stat["conditional"] else under + over
            )
        else:
            density = spectra._reference(
                self.plan.generation, self.stat["degree"] or None
            ).density
            coefficients = density.compute_variate_coeffs(row.energies)
            values = np.r_[
                coefficients,
                density.variate_pdf(np.asarray(self.stat["grid"]), coeffs=coefficients),
            ]
            denominator = 1
        totals = self.groups.get(denominator, (Moment(),) * self.width)
        self.groups[denominator] = tuple(
            old.merge(Moment.single(float(x)))
            for old, x in zip(totals, values, strict=True)
        )
        self.evidence["retained"] += 1

    def snapshot(self):
        return dict(
            groups=[
                [k, [x.record() for x in self.groups[k]]] for k in sorted(self.groups)
            ],
            evidence=self.evidence,
        )

    def restore(self, data, count, failures):
        for key, group in data["groups"]:
            moments = tuple(map(Moment.restore, group))
            if (
                type(key) is not int
                or key < 0
                or key > self.plan.dimension
                or not self.histogram
                and key != 1
                or len(moments) != self.width
                or not moments[0].count
                or any(
                    m.count != moments[0].count
                    or m.imag
                    or self.histogram
                    and not 0 <= m.real <= key
                    for m in moments
                )
            ):
                raise ValueError("Inconsistent spectral projection")
            self.groups[key] = moments
        self.evidence = data["evidence"]
        n = _support(
            self.plan,
            self.stat,
            self.evidence,
            set(range(1, count + 1)),
            {i: s[0] for i, s in failures},
        )
        if sum(g[0].count for g in self.groups.values()) != n or self.snapshot() != data:
            raise ValueError("Inconsistent projection checkpoint")

    def estimates(self):
        n = self.evidence["retained"]
        axes = _axes(self.stat)
        if not self.histogram:
            moments = self.groups.get(1, (Moment(),) * self.width)
            means = [float(m.real) if n else None for m in moments]
            spread = [_root(m.centered / (n - 1)) if n > 1 else None for m in moments]
            errors = [
                _root(m.centered / (n * (n - 1))) if n > 1 else None for m in moments
            ]
            k = self.stat["degree"] + 1
            grid = self.stat["grid"]
            density = spectra._reference(
                self.plan.generation, self.stat["degree"] or None
            ).density
            reference = density.weight_pdf(np.asarray(grid))
            return dict(
                coefficients=series(
                    range(k), means[:k], errors[:k], n, axis="degree", units="1"
                ),
                spread=series(range(k), spread[:k], None, n, axis="degree", units="1"),
                profile=series(grid, means[k:], errors[k:], n, axis="E", units="1/E"),
                reference=series(grid, reference, None, n, axis="E", units="1/E"),
            ), self.evidence
        total = sum(key * group[0].count for key, group in self.groups.items())
        x, axis, units = axes["density"]
        density, errors = [], []
        for j, width in enumerate(np.diff(self.stat["edges"])):
            pooled = sum(group[j].real * group[j].count for group in self.groups.values())
            density.append(float(pooled / total) / width if total else None)
            if n < 2 or total in self.groups:
                errors.append(None)
                continue
            deleted = Moment()
            for key, group in self.groups.items():
                m = group[j]
                remaining = total - key
                deleted = deleted.merge(
                    Moment(
                        m.count,
                        (pooled - m.real) / remaining,
                        centered=m.centered / remaining**2,
                    )
                )
            errors.append(_root(deleted.centered * (n - 1) / n) / width)
        return dict(
            density=series(x, density, errors, n, axis=axis, units=units)
        ), self.evidence


def calculate(run, stat):
    if stat["strata"] is None:
        return _powers(run, stat, list(range(len(run.rows))))
    values = {}
    diagnostics = {}
    for j, indices in enumerate(stat["strata"]):
        entries, detail = _powers(run, stat, [i - 1 for i in indices])
        diagnostics[str(j)] = detail
        values.update({f"stratum{j}_{key}": value for key, value in entries.items()})
    return values, diagnostics


def _axes(stat):
    if stat["kind"] == "histogram":
        units = (
            "1"
            if stat["quantity"] == "coefficient"
            else "E"
            if stat["coordinate"] == "raw"
            else "state"
        )
        edges = np.asarray(stat["edges"])
        return dict(
            density=(
                (edges[1:] * 0.5 + edges[:-1] * 0.5).tolist(),
                units,
                "1" if units == "1" else "1/" + units,
            )
        )
    if stat["kind"] == "coefficients":
        a = (list(map(float, range(stat["degree"] + 1))), "degree", "1")
        b = (stat["grid"], "E", "1/E")
        return dict(coefficients=a, spread=a, profile=b, reference=b)
    result = {}
    for prefix, selection in (("", stat), ("reference_", stat["against"])):
        if selection is None:
            continue
        axis = "1/E" if selection["coordinate"] == "raw" else "1/state"
        for name in ("ordinary", "connected", "ordinary_spread", "plugin", "deficit"):
            if name != "deficit" or selection["window"] is None:
                result[prefix + name] = (selection["times"], axis, "1")
    for prefix, size in (
        ("delta_", len(stat["contrasts"])),
        ("paired_", len(stat["times"]) if stat["against"] else 0),
    ):
        if size:
            for name in ("ordinary", "connected"):
                result[prefix + name] = (
                    list(map(float, range(size))),
                    "ordered pair",
                    "1",
                )
    return result


def _exclusions(detail, allowed, failures):
    known = {
        "outside support",
        "collapsed levels",
        "unresolved count interpolation",
        "negative fitted density",
        "invalid reference density",
        "reversed count",
        "unresolved symmetry blocks",
    }
    dropped = set()
    for i, reason in detail["exclusions"]:
        if (
            type(i) is not int
            or i not in allowed
            or i in dropped
            or (reason != failures[i] if i in failures else reason not in known)
        ):
            raise ValueError("Invalid excluded spectrum")
        dropped.add(i)
    unresolved = detail["unresolved_multiplets"]
    if (
        not dropped.issuperset(allowed.intersection(failures))
        or type(unresolved) is not list
        or any(
            type(i) is not int or i not in allowed or i in failures for i in unresolved
        )
        or sorted(set(unresolved)) != unresolved
    ):
        raise ValueError("Inconsistent spectral membership")
    return dropped


def _support(plan, stat, detail, allowed, failures):
    n = detail["retained"]
    if type(n) is not int or not 0 <= n <= len(allowed):
        raise ValueError("Invalid spectral support")
    if stat["kind"] == "coefficients":
        if set(detail) != {"retained"} or n != len(allowed) - len(failures):
            raise ValueError("Invalid coefficient support")
        return n
    fields = {"retained", "exclusions", "unresolved_multiplets"}
    if stat["kind"] == "histogram":
        fields.update(("underflow", "overflow", "endpoints"))
        if detail["endpoints"] != "[left,right)" or any(
            type(detail[k]) is not int or not 0 <= detail[k] <= plan.dimension * n
            for k in ("underflow", "overflow")
        ):
            raise ValueError("Invalid histogram tails")
    else:
        fields.update(("attempted", "argument_divisor", "normalization"))
        if detail["attempted"] != len(allowed) or detail["argument_divisor"] != (
            1 if stat["window"] is None else plan.generation.multiplicity
        ):
            raise ValueError("Wrong spectral clock or attempted count")
        if stat["coordinate"] != "raw":
            fields.update(("basis", "calibration"))
            if detail["basis"] not in ("Q-Hermite", "Legendre", "Chebyshev U") or detail[
                "calibration"
            ] not in ("fixed ensemble density", "per complete row"):
                raise ValueError("Unknown spectral reference")
        if stat["window"] is not None:
            fields.update(
                (
                    "support",
                    "nonempty",
                    "scaled_normalization",
                    "log_weight_scale",
                    "effective_rows",
                    "largest_share",
                    "min_remaining_scaled_weight",
                )
            )
            if (
                detail["support"] not in ("positive", "empty", "unresolved")
                or type(detail["nonempty"]) is not int
                or not 0 <= detail["nonempty"] <= n
            ):
                raise ValueError("Invalid window support")
            if "window_reason" in detail:
                fields.add("window_reason")
                if detail["window_reason"] not in (
                    "unresolved_multiplets",
                    "unresolved_window_boundary",
                ):
                    raise ValueError("Wrong window refusal")
        elif detail["normalization"] != plan.dimension**2:
            raise ValueError("Incorrect complete trace normalization")
        if stat["against"]:
            fields.update(("left", "right"))
            left, right = detail["left"], detail["right"]
            if set(left) != {"exclusions", "unresolved_multiplets"} or set(right) - set(
                left
            ) - {"window_reason", "nonempty", "support", "argument_divisor"}:
                raise ValueError("Invalid comparison evidence")
            allowed = allowed - (
                _exclusions(left, allowed, failures)
                | _exclusions(right, allowed, failures)
            )
    if set(detail) != fields or n != len(allowed) - len(
        _exclusions(detail, allowed, failures)
    ):
        raise ValueError("Inconsistent support or unrequested spectral evidence")
    for k in fields - {"exclusions", "unresolved_multiplets", "left", "right"}:
        if isinstance(detail[k], (list, dict)):
            raise ValueError("Unexpected scientific payload")
    return n


def validate(plan, m, values):
    from .spectral_power import REASONS

    stat = m["statistic"]
    strata = stat.get("strata")
    axes = _axes(stat)
    prefixes = [""] if strata is None else [f"stratum{j}_" for j in range(len(strata))]
    diagnostics = m["diagnostics"]
    if strata and set(diagnostics) != {str(j) for j in range(len(strata))}:
        raise ValueError("Mismatched spectral strata")
    if set(values) != {prefix + name for prefix in prefixes for name in axes}:
        raise ValueError("Unexpected spectral output")
    if any(
        len(reasons) != 1 or reasons[0] not in REASONS for _, reasons in m["failures"]
    ):
        raise ValueError("Invalid spectral solver evidence")
    failures = {i: reasons[0] for i, reasons in m["failures"]}
    reasons = {
        "ok",
        "need_1_draw",
        "need_2_draws",
        "need_3_draws",
        "zero_denominator",
        "unsupported_deletion",
        "unavailable",
        "phase_unresolved",
        "no_support",
        "unresolved_multiplets",
        "unresolved_window_boundary",
        "not_requested",
    }
    for j, prefix in enumerate(prefixes):
        detail = diagnostics if not prefix else diagnostics[str(j)]
        allowed = set(strata[j] if prefix else range(1, m["count"] + 1))
        n = _support(plan, stat, detail, allowed, failures)
        for name, expected in axes.items():
            curve = values[prefix + name]
            if (curve["x"], curve["axis"], curve["units"]) != expected or curve[
                "retained"
            ] != [n] * len(curve["x"]):
                raise ValueError("Mismatched spectral grid or support")
            minimum = (
                0
                if name == "reference"
                else 2
                if name.endswith(("connected", "spread"))
                else 1
            )
            for field, status, required in (
                ("estimate", "status", minimum),
                ("se", "se_status", minimum + 1),
            ):
                if any(
                    reason not in reasons
                    or (value is not None) != (reason == "ok")
                    or value is not None
                    and n < required
                    for value, reason in zip(curve[field], curve[status], strict=True)
                ):
                    raise ValueError("Inconsistent spectral availability")
            if (
                not name.startswith(("delta_", "paired_"))
                and name not in ("profile", "coefficients", "reference")
                and any(v is not None and v < 0 for v in curve["estimate"])
            ):
                raise ValueError("Negative spectral power or density")


def prediction(parent, plan, law, key):
    stat = parent.metadata["statistic"]
    name = key.split("_", 1)[1] if key.startswith("stratum") else key
    if name.startswith("reference_"):
        stat = stat.get("against") or {}
        name = name.removeprefix("reference_")
    if (
        parent.metadata["statistic"]["kind"] != "power"
        or name not in ("ordinary", "connected", "deficit")
        or key not in parent.values
    ):
        raise ValueError("Require a supported spectral quantity for this model")
    design = SimpleNamespace(
        plan=plan, id=parent.id, membership=(), valid=np.array([], bool)
    )
    model = {k: stat[k] for k in ("times", "coordinate", "window")}
    ref = spectra.predict(design, model=dict(law=law, **model), reference=None)
    if name not in ref.payload or not np.any(np.isfinite(ref.payload[name])):
        raise ValueError("No spectral prediction available for this quantity")
    return dict(
        law=law,
        parent_id=parent.id,
        quantity=key,
        units="1",
        value=list(map(finite, ref.payload[name])),
        source=ref.details["assumptions"],
        status=ref.point_status(name).tolist(),
    )
