import re
from collections import Counter
from fractions import Fraction
from math import prod
from types import SimpleNamespace

import numpy as np

from . import delay_coordinates, plans
from .channel_grid import _indices, check_failures
from .delay_moments import Pooled
from .ensemble_grid import finite, numbers, series
from .ensemble_store import identity
from .families import delay_statistics as stats
from .families import delays, transmission

MEASURED = ("joint", "independent")
TRANSMISSION_TILE = 1
SIMPLE = ("trace", "contrast")


def _vector(value, c):
    x = np.asarray(value)
    if x.shape == (c, 2) and x.dtype.kind in "ifu":
        x = x[:, 0] + 1j * x[:, 1]
    state = stats._incident(x, c)
    return [[z.real.item(), z.imag.item()] for z in state]


def _probabilities(plan, value):
    if type(value) is str:
        if value not in ("semicircle", "self_consistent", *MEASURED):
            raise ValueError("Specify a transmission model or measured source")
        return value
    a = np.asarray(value, dtype=object)
    if any(
        x is not None
        and (
            isinstance(x, (bool, np.bool_))
            or not isinstance(x, (int, float, np.integer, np.floating))
        )
        for x in a.flat
    ):
        raise ValueError("Require physical transmission probabilities")
    t = delay_coordinates.transmissions(plan, plan.energies, a.astype(float))
    return [[[finite(x) for x in row] for row in slab] for slab in t]


def _spacing(spacing, count, n):
    if spacing is None:
        return None
    if (
        type(spacing) is dict
        and set(spacing) == {"digest"}
        and re.fullmatch("[0-9a-f]{64}", spacing["digest"])
    ):
        return spacing
    a = np.asarray(spacing)
    if (
        a.shape not in ((), (n,), (count, n))
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or np.any(a <= 0)
    ):
        raise ValueError("Use positive physical spacings, optionally by index and energy")
    data = a.astype(float).tolist()
    return dict(digest=identity(data)) if a.ndim == 2 else data


def request(plan, count, statistic):
    d = statistic.copy()
    observable = d.pop("observable", "proper")
    m, e, c2 = plan.packed_shape
    c = plan.contacts.channels
    if (
        plan.fixed_matrix is not None
        or d.pop("kind", None) != "delays"
        or observable not in (*SIMPLE, "proper", "adjusted", "incident", "incident_mean")
    ):
        raise ValueError("Specify an indexed lossless delay observable")
    paired = d.pop("paired", None)
    if paired is not None:
        paired = stats._pair(paired, m)
    result = dict(kind="delays", observable=observable, paired=paired)
    if observable == "contrast":
        result["channels"] = stats._pair(d.pop("channels", None), c)
    if observable not in SIMPLE:
        coordinate = d.pop("coordinate", "raw")
        degree = d.pop("degree", None)
        conditional = d.pop("conditional", False)
        if (
            type(conditional) is not bool
            or coordinate not in ("raw", "ensemble", "fit")
            or (coordinate == "fit") != (degree is not None)
            or degree is not None
            and (
                type(degree) is not int
                or not 1
                <= degree
                <= plans.ensemble_for(
                    plan.generation
                ).spectral_density.max_polynomial_degree
            )
        ):
            raise ValueError(
                "Specify a supported coordinate, fit and reference uncertainty"
            )
        result.update(
            edges=stats._edges(numbers(d.pop("edges", None))).tolist(),
            coordinate=coordinate,
            degree=degree,
            spacing=_spacing(d.pop("spacing", None), count, e),
            conditional=conditional,
        )
    if observable in ("incident", "incident_mean"):
        result["incident"] = _vector(d.pop("incident", None), c)
    if observable == "adjusted":
        model = d.pop("model", "diagonal")
        if model not in ("diagonal", "mean"):
            raise ValueError("Specify a diagonal or mean transmission adjustment")
        t = _probabilities(plan, d.pop("transmission", None))
        result.update(transmission=t, model=model)
        if t in MEASURED:
            estimator = d.pop("estimator", None)
            if estimator not in ("distinct", "plugin"):
                raise ValueError("Specify a distinct-H or plug-in transmission")
            tile = d.pop("transmission_tile", TRANSMISSION_TILE)
            if type(tile) is not int or tile != TRANSMISSION_TILE:
                raise ValueError(
                    "Measured adjustments use a single-energy transmission contraction"
                )
            result.update(estimator=estimator, transmission_tile=tile)
            if t == "independent":
                primary = _indices(d.pop("indices", None), count)
                reference = _indices(d.pop("reference", None), count)
                if len(primary) + len(reference) != count or set(primary).intersection(
                    reference
                ):
                    raise ValueError("Partition original indices between Q and T")
                result.update(indices=primary, reference=reference)
    if d:
        raise ValueError("Unexpected delay settings")
    return result


def checkpoint_bytes(plan, count, stat):
    cells = prod(plan.packed_shape[:2])
    bins = len(stat.get("edges", [])) + 1
    c = plan.contacts.channels
    if stat.get("transmission") in MEASURED:
        return count * (256 + 32 * plan.dimension + cells * (4096 + 64 * (c**2 + c)))
    groups = count if stat["observable"] == "incident" else min(count, c**2)
    return cells * (8192 + 2048 * count + 8192 * (groups + 1) * (bins + 6))


def capacity(plan, count, stat):
    cells = prod(plan.packed_shape[:2])
    b = len(stat.get("edges", [])) + 1
    c = plan.contacts.channels
    return (
        1024 * cells * count * (c * c + b + 8) + count * plan.row_bytes * 3,
        cells * (4096 * count + 4096 * (b + c + 16)),
    )


def _probe(row, slot, scattering):
    a = row.evidence[slot]
    family = transmission if scattering else delays
    reason = family.REASONS[int(a[0])]
    if reason in ("projection", "eigensystem"):
        return [reason, "unavailable", "none", "none", None]
    route = transmission.ROUTES[int(a[1])]
    fallback = family.REASONS[int(a[2])]
    if scattering:
        recovery = transmission.RECOVERY[int(a[20])]
    else:
        recovery = (
            "+".join(delays.EQUATIONS[int(k)] for k in a[15::5] if np.isfinite(k))
            or "none"
        )
    exceptional = (
        reason != "ok"
        or fallback != "ok"
        or (scattering and recovery != "reduced")
        or ("exact_internal" in recovery)
    )
    return [
        reason,
        route,
        fallback,
        recovery,
        [finite(x) for x in a] if exceptional else None,
    ]


def _slots(plan):
    return np.ndindex(plan.packed_shape[:2])


class Probes:
    def __init__(self, plan, stat):
        self.plan = plan
        self.stat = stat
        self.classes = {
            k: [Counter() for _ in _slots(plan)]
            for k in ("Q", "S")
            if k == "Q" or stat.get("transmission") in MEASURED
        }
        self.failed = {k: [[] for _ in _slots(plan)] for k in self.classes}
        self.evidence = {k: [[] for _ in _slots(plan)] for k in self.classes}

    def add(self, k, index, records):
        for counter, excluded, detail, record in zip(
            self.classes[k], self.failed[k], self.evidence[k], records, strict=True
        ):
            counter[tuple(record[:4])] += 1
            if record[4] is not None:
                detail.append([index, record[4]])
            if record[0] != "ok":
                excluded.append([index, record[0]])

    def record(self):
        return {
            k: [
                dict(
                    routes=[[*key, n] for key, n in sorted(c.items())],
                    excluded=bad,
                    exceptions=detail,
                )
                for c, bad, detail in zip(
                    v, self.failed[k], self.evidence[k], strict=True
                )
            ]
            for k, v in self.classes.items()
        }

    def restore(self, data, n, failures, secondary_failures=()):
        check_failures(n, secondary_failures)
        if secondary_failures and (
            not self.plan.widened or self.stat.get("transmission") != "joint"
        ):
            raise ValueError("Unexpected secondary failure")
        for k in self.classes:
            family = delays if k == "Q" else transmission
            cohort = self.stat.get("indices" if k == "Q" else "reference")
            selected = (
                {i for i in cohort if i <= n} if cohort is not None else range(1, n + 1)
            )
            if len(data[k]) != len(self.classes[k]):
                raise ValueError("Missing probe settings")
            secondary = (
                k == "S"
                and self.stat.get("transmission") == "joint"
                and self.plan.widened
            )
            invalid = {
                i: reasons[0]
                for i, reasons in (secondary_failures if secondary else failures)
                if i in selected
            }
            for i, item in enumerate(data[k]):
                table = Counter()
                for reason, route, fallback, recovery, count in item["routes"]:
                    if (
                        reason not in family.REASONS
                        or route not in transmission.ROUTES
                        or fallback not in (*family.REASONS, "none")
                        or type(count) is not int
                        or count <= 0
                        or (k == "S" and recovery not in (*transmission.RECOVERY, "none"))
                        or (
                            k == "Q"
                            and any(
                                name not in (*delays.EQUATIONS, "none")
                                for name in recovery.split("+")
                            )
                        )
                    ):
                        raise ValueError("Invalid delay probe evidence")
                    table[reason, route, fallback, recovery] = count
                bad = item["excluded"]
                indices = [j for j, _ in bad]
                if (
                    sum(table.values()) != len(selected)
                    or sorted(set(indices)) != indices
                    or any(type(j) is not int or j not in selected for j in indices)
                    or Counter(reason for j, reason in bad)
                    != sum(
                        (Counter({r: v}) for (r, *_), v in table.items() if r != "ok"),
                        Counter(),
                    )
                ):
                    raise ValueError("Invalid delay exclusions")
                details = item["exceptions"]
                seen = 0
                exceptional = Counter()
                for j, record in details:
                    if (
                        type(j) is not int
                        or j <= seen
                        or j not in selected
                        or len(record) != len(family.EVIDENCE)
                        or any(
                            x is not None and (type(x) is not float or not np.isfinite(x))
                            for x in record
                        )
                    ):
                        raise ValueError("Invalid diagnostic record")
                    seen = j
                    probe = _probe(
                        SimpleNamespace(evidence=np.array([record], float)), 0, k == "S"
                    )
                    if probe[-1] != record or probe[0] != dict(bad).get(j, "ok"):
                        raise ValueError("Wrong recovered probe")
                    exceptional[tuple(probe[:4])] += 1
                expected = Counter(
                    {
                        key: n
                        for key, n in table.items()
                        if key[0] not in ("eigensystem", "projection")
                        and (
                            key[0] != "ok"
                            or key[2] != "ok"
                            or k == "S"
                            and key[3] != "reduced"
                            or "exact_internal" in key[3]
                        )
                    }
                )
                if exceptional != expected or {
                    j: r for j, r in bad if r in ("eigensystem", "projection")
                } != {
                    j: ("projection" if r == "projection" else "eigensystem")
                    for j, r in invalid.items()
                }:
                    raise ValueError("Incomplete delay routing evidence")
                self.evidence[k][i] = details
                self.classes[k][i] = table
                self.failed[k][i] = bad
        if self.record() != data:
            raise ValueError("Invalid delay settings or probe support")


class Cell:
    def __init__(self, stat):
        self.stat = stat
        self.fields = {"mean": Pooled()}
        self.bins = []
        self.hist = []
        if stat["observable"] not in SIMPLE:
            self.fields.update(reference=Pooled(), difference=Pooled())
            self.bins = [Pooled() for _ in range(len(stat["edges"]) + 1)]
            self.hist = [0] * len(self.bins)
        self.reasons = Counter()

    def record(self):
        return dict(
            fields={k: v.record() for k, v in self.fields.items()},
            bins=[b.record() for b in self.bins],
            hist=self.hist,
            reasons=dict(self.reasons),
        )

    def restore(self, data, n):
        self.fields = {k: Pooled.restore(data["fields"][k], n) for k in self.fields}
        self.bins = [
            Pooled.restore(b, n) for _, b in zip(self.bins, data["bins"], strict=True)
        ]
        self.hist = data["hist"]
        self.reasons = Counter(data["reasons"])
        if (
            any(type(c) is not int or c < 0 for c in [*self.hist, *self.reasons.values()])
            or len(self.hist) != len(self.bins)
            or any(b.count != self.fields["mean"].count for b in self.bins)
            or self.record() != data
        ):
            raise ValueError("Invalid delay statistics checkpoint")

    def results(self):
        fixed = (
            not isinstance(self.stat.get("spacing"), dict)
            and self.stat.get("coordinate") != "fit"
        )
        return {
            k: v.estimate(
                conditional=k == "difference" and self.stat["conditional"],
                fixed=k == "reference" and fixed,
            )
            for k, v in self.fields.items()
        } | {"bins": [b.estimate() for b in self.bins]}


def _simple(plan, stat, packed):
    """Return an exact numerator and divisor for one packed lossless Q.

    The first C entries are physical diagonal delays in 1/E. trace denotes tr Q/C.
    contrast denotes Q_aa−Q_bb for the ordered channel pair. The latter is distinct
    from a paired change of opening.
    """
    if stat["observable"] == "trace":
        c = plan.contacts.channels
        return sum(Fraction(x) for x in packed[:c]), c
    a, b = stat["channels"]
    return Fraction(packed[a]) - Fraction(packed[b]), 1


def _settings(stat):
    state = stat.get("incident")
    t = stat.get("transmission")
    return dict(
        incident=None if state is None else np.array([complex(*z) for z in state]),
        transmission=np.array(t, float) if isinstance(t, list) else t,
        model=stat.get("model"),
    )


def contribute(cell, values, weights, reference, *, edges):
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    ref = (Fraction(reference), 1) if np.isfinite(reference) else None
    if ref:
        cell.fields["reference"].add(ref)
    cell.reasons["rejected"] += int(len(values) - valid.sum())
    if not valid.any():
        return None
    which = np.searchsorted(edges, values[valid], side="right")
    which[values[valid] == edges[-1]] = len(edges) - 1
    bins = [Fraction() for _ in cell.hist]
    amount = Fraction()
    for x, w, b in zip(values[valid], weights[valid], which, strict=True):
        amount += Fraction(x) * Fraction(w)
        bins[b] += Fraction(w)
        cell.hist[b] += 1
    size = sum(bins)
    term = amount, size
    cell.fields["mean"].add(term)
    if ref:
        cell.fields["difference"].add(term, ref)
    for mass, moment in zip(bins, cell.bins, strict=True):
        moment.add((mass, size))
    return term


def _add_modes(cell, data, slot):
    for code, key in ((1, "repeated"), (2, "unresolved")):
        cell.reasons[key] += int(np.sum(data["resolution"][slot] == code))
    cell.reasons["negative"] += int(data["negative"][slot].sum())
    if "adjustment_status" in data:
        reasons = ("ok", "missing_T", "cluster", "nonscalar", "nonpositive", "range")
        for code in data["adjustment_status"][slot]:
            if code > 0:
                cell.reasons[reasons[code]] += 1


def role(stat, index):
    if stat.get("transmission") == "joint":
        return "joint"
    if stat.get("transmission") == "independent" and index in stat["reference"]:
        return "S"
    return None


def reducer(plan, stat):
    if stat.get("transmission") in MEASURED:
        from .delay_adjustment import DelayRefit

        return DelayRefit(plan, stat)
    return DelaySummary(plan, stat)


class DelaySummary:
    def __init__(self, plan, stat):
        self.plan = plan
        self.stat = stat
        self.probes = Probes(plan, stat)
        self.spacing = stat.get("spacing")
        self.settings = _settings(stat)
        if stat["observable"] == "adjusted" and stat["transmission"] not in MEASURED:
            self.settings["transmission"] = delay_coordinates.transmissions(
                plan, plan.energies, self.settings["transmission"]
            )
        self.cells = {slot: Cell(stat) for slot in _slots(plan)}
        self.paired = [Pooled() for _ in plan.energies] if stat["paired"] else []
        self.map_failures = []

    def bind(self, raw):
        if isinstance(self.spacing, dict):
            data = np.asarray(raw.get("spacing"), float)
            if data.ndim != 2 or identity(data.tolist()) != self.spacing["digest"]:
                raise ValueError("Supply the declared ordered spacing measurements")
            self.spacing = data

    def accept(self, row):
        self.probes.add("Q", row.index, [_probe(row, slot, False) for slot in self.cells])
        terms = {}
        stat = self.stat
        valid = row.evidence[..., 0] == 0
        if stat["observable"] in SIMPLE:
            for slot, cell in self.cells.items():
                if valid[slot]:
                    terms[slot] = _simple(self.plan, stat, row.packed[slot])
                    cell.fields["mean"].add(terms[slot])
        else:
            data = dict(valid=valid[None], edges=np.array(stat["edges"]))
            details = stat.copy()
            spacing = self.spacing
            if isinstance(spacing, np.ndarray):
                spacing = spacing[row.index - 1 : row.index]
            run = SimpleNamespace(plan=self.plan, rows=(row,))
            mapped, weights, refs, _ = stats.samples(
                run, data, details, spacing=spacing, **self.settings
            )
            if details.get("map_status", ["ok"])[0] != "ok":
                self.map_failures.append([row.index, details["map_status"][0]])
            for slot, cell in self.cells.items():
                idx = (0, *slot)
                _add_modes(cell, data, idx)
                cell.reasons["mapping_failed"] += int(data["mapping_failed"][idx].sum())
                terms[slot] = contribute(
                    cell, mapped[idx], weights[idx], refs[idx], edges=data["edges"]
                )
        for e, moment in enumerate(self.paired):
            a, b = stat["paired"]
            if terms.get((a, e)) and terms.get((b, e)):
                moment.add(terms[a, e], terms[b, e])

    def snapshot(self):
        return dict(
            probes=self.probes.record(),
            cells=[c.record() for c in self.cells.values()],
            paired=[p.record() for p in self.paired],
            map_failures=self.map_failures,
        )

    def restore(self, data, count, failures):
        self.probes.restore(data["probes"], count, failures)
        self.map_failures = data["map_failures"]
        for cell, record in zip(self.cells.values(), data["cells"], strict=True):
            cell.restore(record, count)
        self.paired = [
            Pooled.restore(r, count)
            for _, r in zip(self.paired, data["paired"], strict=True)
        ]
        if self.snapshot() != data:
            raise ValueError("Invalid delay checkpoint")

    def estimates(self):
        results = {slot: cell.results() for slot, cell in self.cells.items()}
        return curves(
            self.plan, self.stat, results, [p.estimate() for p in self.paired]
        ), self.diagnostics()

    def diagnostics(self):
        return dict(
            probes=self.probes.record(),
            map_failures=self.map_failures,
            widened=self.plan.widened,
            fixed_T=_probabilities(self.plan, self.settings["transmission"])
            if isinstance(self.settings["transmission"], np.ndarray)
            else None,
            points=[
                dict(
                    histogram=c.hist,
                    weight=float(c.fields["mean"].totals[2]) if c.hist else None,
                    reasons=dict(c.reasons),
                    support={k: p.count for k, p in c.fields.items()},
                )
                for c in self.cells.values()
            ],
            paired=[p.count for p in self.paired],
        )


def curves(plan, stat, results, paired):
    out = {}
    unit = "1/E" if stat.get("coordinate", "raw") == "raw" else "1/state"

    def emit(name, x, entries, axis, units, *, spread=False, widths=None):
        widths = [1] * len(x) if widths is None else widths
        fields = [v.fields(w) for v, w in zip(entries, widths, strict=True)]
        point, error, size = zip(*fields, strict=True)
        curve = series(x, point, error, size, axis=axis, units=units)
        for i, v in enumerate(entries):
            if v.point is not None and point[i] is None:
                curve["status"][i] = "range"
            elif "_T_" in name and v.point is not None and not 0 <= v.point <= 1:
                curve["status"][i] = "outside_unit_interval"
            if v.variance is not None and error[i] is None:
                curve["se_status"][i] = "range"
        out[name] = curve
        if spread:
            out[name + "_spread"] = series(
                x,
                [v.dispersion()[0] for v in entries],
                None,
                size,
                axis=axis,
                units=units,
            )

    energies = plan.energies
    for m in range(len(plan.multipliers)):
        row = [results[m, e] for e in range(len(energies))]
        for field in row[0]:
            if field == "bins":
                continue
            emit(
                f"m{m}_{field}",
                energies,
                [r[field] for r in row],
                "energy (E)",
                "1" if field.startswith("T_") else unit,
                spread=not field.startswith("T_"),
            )
        for e, r in enumerate(row):
            if not r["bins"]:
                continue
            prefix = f"m{m}_e{e}_"
            bins = r["bins"]
            emit(
                prefix + "mass",
                range(len(bins)),
                bins,
                "bin including tails",
                "1",
                spread=True,
            )
            edges = np.array(stat["edges"])
            widths = np.diff(edges)
            logs = np.diff(np.log(edges))
            narrow = widths < edges[:-1]
            logs[narrow] = np.log1p(widths[narrow] / edges[:-1][narrow])
            x = edges[:-1] + widths / 2
            emit(
                prefix + "density",
                x,
                bins[1:-1],
                "delay (" + unit + ")",
                "E" if unit == "1/E" else "state",
                widths=widths,
            )
            emit(
                prefix + "log_density",
                x,
                bins[1:-1],
                "delay (" + unit + ")",
                "1",
                widths=logs,
            )
    if paired:
        emit("paired", energies, paired, "energy (E)", unit, spread=True)
    return out


def _retained(probes, stat, n, positions, kind):
    def eligible(k):
        default = range(1, n + 1)
        group = stat.get("indices" if k == "Q" else "reference", default)
        exclusions = {j for p in positions for j, _ in probes.failed[k][p]}
        return len(group) - len(exclusions)

    if stat.get("transmission") == "joint":
        return n - len(
            {j for k in ("S", "Q") for p in positions for j, _ in probes.failed[k][p]}
        )
    return eligible(kind)


def _indices_for(plan, stat, key):
    if key.startswith("paired"):
        return [
            [m * len(plan.energies) + e for m in stat["paired"]]
            for e in range(len(plan.energies))
        ]
    parts = key.split("_")
    m = int(parts[0][1:])
    ecount = len(plan.energies)
    if parts[1].startswith("e"):
        return [[m * ecount + int(parts[1][1:])]]
    return [[m * ecount + i] for i in range(ecount)]


def _check_points(summary, data, n):
    plan, stat = summary.plan, summary.stat
    simple = stat["observable"] in SIMPLE
    measured = stat.get("transmission") in MEASURED
    q = len(stat.get("indices", range(n)))
    terms = 1 if stat["observable"] == "incident_mean" else plan.contacts.channels
    failures = data["map_failures"]
    if (
        not isinstance(failures, list)
        or failures
        and (
            stat.get("coordinate") != "fit"
            or sorted({i for i, _ in failures}) != [i for i, _ in failures]
            or any(
                type(i) is not int
                or not 1 <= i <= n
                or not isinstance(r, str)
                or r == "ok"
                for i, r in failures
            )
        )
    ):
        raise ValueError("Invalid delay mapping status")

    def valid_count(x, bound):
        return type(x) is int and 0 <= x <= bound

    for j, (point, cell) in enumerate(
        zip(data["points"], summary.cells.values(), strict=True)
    ):
        support = point["support"]
        reasons = point["reasons"]
        hist = point["histogram"]
        count = support["mean"]
        available = _retained(summary.probes, stat, n, [j], "Q")
        population = available if measured else q
        if (
            set(point) != {"support", "histogram", "reasons", "weight"}
            or set(support) != set(cell.fields)
            or not valid_count(count, available)
            or any(
                type(k) is not str or type(v) is not int or v < 0
                for k, v in reasons.items()
            )
            or len(hist) != len(cell.hist)
            or any(not valid_count(x, population * terms) for x in hist)
        ):
            raise ValueError("Invalid delay support")
        if simple:
            if count != available or point["weight"] is not None or reasons:
                raise ValueError("Invalid physical delay support")
            continue
        w = point["weight"]
        if (
            not valid_count(support["reference"], population)
            or not valid_count(support["difference"], min(count, support["reference"]))
            or not count <= sum(hist) <= terms * count
            or sum(hist) + reasons.get("rejected", 0) != population * terms
            or type(w) is not float
            or not np.isfinite(w)
            or w < 0
            or bool(w) != bool(count)
            or (
                w > count * (1 + 128 * terms * np.finfo(float).eps)
                if stat["observable"] == "incident"
                else w != sum(hist)
            )
        ):
            raise ValueError("Invalid delay histogram or reference support")
    if len(data["paired"]) != len(summary.paired):
        raise ValueError("Invalid ordered change support")
    if stat["paired"]:
        for indices, size in zip(
            _indices_for(plan, stat, "paired"), data["paired"], strict=True
        ):
            joint = _retained(summary.probes, stat, n, indices, "Q")
            if (
                not valid_count(size, joint)
                or simple
                and size != joint
                or not measured
                and any(size > data["points"][i]["support"]["mean"] for i in indices)
            ):
                raise ValueError("Invalid joint delay support")


def validate(plan, m, values):
    stat = m["statistic"]
    n = m["count"]
    check_failures(n, m["failures"])
    summary = DelaySummary(plan, stat)
    data = m["diagnostics"]
    measured = stat.get("transmission") in MEASURED
    keys = {"points", "map_failures", "probes", "paired", "fixed_T", "widened"}
    if measured:
        keys.add("secondary_failures")
    summary.probes.restore(
        data["probes"], n, m["failures"], data.get("secondary_failures", ())
    )
    if (
        set(data) != keys
        or data["widened"] is not plan.widened
        or data["fixed_T"] != summary.diagnostics()["fixed_T"]
    ):
        raise ValueError("Invalid delay diagnostics")
    _check_points(summary, data, n)
    templates = summary.estimates()[0]
    if measured:
        for i in range(len(plan.multipliers)):
            for a in range(plan.contacts.channels):
                templates[f"m{i}_T_{a}"] = templates[f"m{i}_mean"] | dict(units="1")
    if set(values) != set(templates):
        raise ValueError("Invalid delay quantities")
    for key, v in values.items():
        if any(v[k] != templates[key][k] for k in ("axis", "x", "units")):
            raise ValueError("Invalid delay axes")
        groups = _indices_for(plan, stat, key)
        if key.startswith("paired"):
            sizes = data["paired"]
        elif "_T_" in key:
            sizes = [_retained(summary.probes, stat, n, g, "S") for g in groups]
        else:
            field = (
                "difference"
                if "_difference" in key
                else "reference"
                if "_reference" in key
                else "mean"
            )
            sizes = [data["points"][g[0]]["support"][field] for g in groups]
            if len(groups) == 1:
                sizes *= len(v["x"])
        if sizes != v["retained"]:
            raise ValueError("Inconsistent retained Hamiltonians")
        fixed = (
            "_reference" in key
            and not measured
            and not isinstance(stat["spacing"], dict)
            and stat["coordinate"] != "fit"
        )
        for size, x, se in zip(sizes, v["estimate"], v["se"], strict=True):
            if (
                not size
                and (x is not None or se is not None)
                or key.endswith("_spread")
                and (
                    se is not None
                    or size < 2
                    and x is not None
                    or x is not None
                    and x < 0
                )
                or size == 1
                and se is not None
                and not (fixed and se == 0 or measured)
                or key.endswith("_mass")
                and x is not None
                and not 0 <= x <= 1
                or "_T_" in key
                and stat["estimator"] == "distinct"
                and (size < 2 and x is not None or size < 3 and se is not None)
            ):
                raise ValueError("Invalid delay estimate for support")
        if (
            key.endswith("_mass")
            and sizes[0]
            and not np.isclose(
                sum(x or 0 for x in v["estimate"]),
                1,
                rtol=0,
                atol=8 * np.finfo(float).eps * len(sizes),
            )
        ):
            raise ValueError("Unnormalized delay histogram")


def export_counts(parent, plan):
    m = parent.metadata
    stat = m["statistic"]
    if stat.get("transmission") != "independent":
        return {}, {}
    primary = len(stat["indices"])
    other = len(stat["reference"])
    attempts = {}
    references = {}
    for k, v in parent.values.items():
        if "_T_" in k:
            attempts[k] = other
            continue
        attempts[k] = primary
        excluded = m["diagnostics"]["probes"]["S"]
        retained = [
            other - len({j for i in indices for j, _ in excluded[i]["excluded"]})
            for indices in _indices_for(plan, stat, k)
        ]
        if len(retained) == 1:
            retained *= len(v["x"])
        references[k] = (other, retained)
    return attempts, references


def check_model(plan, m, model):
    stat = m["statistic"]
    key = model["quantity"]
    selection = re.fullmatch(r"m([0-9]+)_e([0-9]+)_(log_)?density", key)
    if (
        not selection
        or stat["observable"] not in ("proper", "adjusted")
        or model["law"]
        not in ("equation16", "equation16_semicircle", "equation16_self_consistent")
    ):
        raise ValueError("Select a proper or adjusted density for Eq. (16)")
    if model["law"] == "equation16" and stat.get("transmission") in MEASURED:
        raise ValueError("Specify an independent transmission model")
    if isinstance(stat["spacing"], dict) and stat["coordinate"] == "raw":
        raise ValueError("A measured clock requires joint comparison")
    return int(selection[1]), int(selection[2]), bool(selection[3])


def prediction(parent, plan, law, key):
    from .theory import delays as theory

    if type(key) is not str or key not in parent.values:
        raise ValueError("Specify a measured delay quantity")
    m = parent.metadata
    stat = m["statistic"]
    i, j, log = check_model(plan, m, dict(law=law, quantity=key))
    t = (
        stat.get("transmission", "semicircle")
        if law == "equation16"
        else law.removeprefix("equation16_")
    )
    source = t if isinstance(t, str) else "supplied"
    if not isinstance(t, str):
        t = np.array(t, float)
    curve = parent.values[key]
    x = np.asarray(curve["x"])
    result, _ = theory.predict(
        SimpleNamespace(plan=plan),
        x=x,
        coordinate=stat["coordinate"],
        degree=stat["degree"],
        transmission=t,
        spacing=stat["spacing"] if stat["coordinate"] == "raw" else None,
    )
    y = result[stat["observable"]][i, j]
    if log:
        y = x * y
    return dict(
        parent_id=parent.id,
        units=curve["units"],
        law=law,
        quantity=key,
        source=f"Eq. (16), mean T ({source})",
        value=list(map(finite, y)),
        status=["ok" if np.isfinite(v) else "unavailable" for v in y],
    )
