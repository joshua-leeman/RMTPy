from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from . import delay_coordinates, sampling, solves
from .delay_grid import (
    TRANSMISSION_TILE,
    Cell,
    DelaySummary,
    _probe,
    contribute,
    curves,
    role,
)
from .delay_moments import Estimate, Pooled, deletion_variance
from .draws import check_input
from .families import delay_statistics as stats
from .families import delays, transmission
from .inference.connected import components
from .inference.transmission import _deficits
from .records import TransmissionPlan
from .survival_moments import _number


def transmission_plan(plan):
    return TransmissionPlan(
        sequence=plan.sequence,
        experiment="transmission",
        fields=("amplitudes",),
        contact_record=plan.contact_record,
        multipliers=plan.multipliers,
        energies=plan.energies,
        tile=TRANSMISSION_TILE,
        pairs=(),
        columns=(),
    )


def measure_pair(plan, coupled, draw):
    s = transmission_plan(plan)
    if coupled == "S":
        return (transmission.measure(draw, plan=s),)
    if coupled != "joint" or plan.fixed_matrix is not None:
        raise ValueError("Require one indexed Q and S request")
    check_input(draw, plan)
    check_input(draw, s)
    solved = solves.eigensystem(draw.matrix.copy(order="F"), vectors=True)
    q = (
        delays.measure(draw, plan=plan)
        if plan.widened
        else delays._observation(draw, plan, None, solved, 0.0)
    )
    z = transmission._observation(draw, s, transmission.workspace(s), solved)
    return q, z


def validate_pair(plan, stat, i, rows):
    key = role(stat, i)
    settings = (
        (plan, transmission_plan(plan))
        if key == "joint"
        else (transmission_plan(plan) if key else plan,)
    )
    for p, row in zip(settings, rows, strict=True):
        if row.index != i:
            raise ValueError("Wrong original delay index")
        sampling._validate_observation(p, row)
    if key == "joint":
        q, z = rows
        if (
            any(
                getattr(q, k) != getattr(z, k)
                for k in (
                    "fingerprint",
                    "frame_fingerprint",
                    "coefficient_fingerprint",
                    "key_digest",
                    "frame_digest",
                    "scale",
                )
            )
            or not plan.widened
            and (
                q.status != z.status
                or q.reason != z.reason
                or not np.array_equal(q.energies, z.energies, equal_nan=True)
            )
        ):
            raise ValueError("Mismatched joint delay measurement")


def _fit(amplitudes, estimator):
    x = components(np.asarray(amplitudes, complex))
    result = tuple(_deficits(x))[int(estimator == "plugin")]
    value = Fraction(result.numerator, result.denominator) if result.denominator else None
    omissions = [
        Fraction(d, result.deletion_denominator) if result.deletion_denominator else None
        for d in result.deletions
    ]
    return Estimate(value, deletion_variance(omissions), None, len(amplitudes)), omissions


def _q_projection(packed, model):
    if model == "diagonal":
        return packed.tolist()
    info = stats.modes(delays.unpack(packed))
    return [info["eigenvalues"].tolist(), info["resolution"].tolist()]


def _modal(q, model):
    if model == "diagonal":
        return stats._modes(delays.unpack(np.array(q)), vectors=True)
    x = np.array(q[0])
    return dict(
        proper=np.where(x >= 0, x, np.nan), resolution=np.array(q[1]), negative=x < 0
    )


def _adjust(rows, t, model):
    """Compute transmission-adjusted time delays at one setting.

    For mode j divide q_j by Σ_a |u_aj|² T_a in the diagonal model. The mean model
    uses the arithmetic channel mean instead. Return values and flags indexed by
    observation and mode. Missing T, unresolved mode dependence, a nonpositive
    divisor or unrepresentable arithmetic can withhold a value.

    This adjustment describes a model for means. It does not identify formation
    events or their probability law.
    """
    n = len(t)
    values = np.full((len(rows), n), np.nan)
    flags = np.zeros(values.shape, int)
    if None in t:
        return values, flags + 1
    scalar = model == "mean" or len(set(t)) == 1
    for i, data in enumerate(rows):
        if scalar:
            denominators = [sum(t) / n] * n
        else:
            denominators = [
                sum(Fraction(w) * v for w, v in zip(weights, t, strict=True))
                for weights in data["weights"]
            ]
            # Require equal T across active channels in an unresolved group.
            for group in np.unique(data["group"][data["resolution"] != 0]):
                mask = data["group"] == group
                active = np.any(data["basis"][:, mask] != 0, axis=1)
                restricted = {v for v, used in zip(t, active, strict=True) if used}
                if len(restricted) > 1:
                    flags[i, mask] = 2 if data["resolution"][group] == 2 else 3
        for j, (q, d) in enumerate(zip(data["proper"], denominators, strict=True)):
            if flags[i, j]:
                continue
            if d <= 0:
                flags[i, j] = 4
            elif not np.isfinite(q) or (v := _number(Fraction(q) / d)) is None:
                flags[i, j] = 5
            else:
                values[i, j] = v
    return values, flags


class Panel:
    def __init__(self, plan, stat, rows, slots):
        self.stat = stat
        self.paired = len(slots) == 2
        self.joint = stat["transmission"] == "joint"
        self.plan = replace(
            plan,
            energies=(plan.energies[slots[0][1]],),
            multipliers=tuple(plan.multipliers[m] for m, e in slots),
        )
        self.slots = slots
        positions = [m * len(plan.energies) + e for m, e in slots]

        def keep(row, key):
            return key in row and all(row[key][i] is not None for i in positions)

        self.q = [r for r in rows if keep(r, "Q") and (not self.joint or keep(r, "S"))]
        self.s = self.q if self.joint else [r for r in rows if keep(r, "S")]
        self.modes = [
            [_modal(r["Q"][i], stat["model"]) for r in self.q] for i in positions
        ]
        self.fits = [
            [
                _fit([complex(*r["S"][i][a]) for r in self.s], stat["estimator"])
                for a in range(plan.contacts.channels)
            ]
            for i in positions
        ]
        spacing = stat["spacing"]
        if isinstance(spacing, dict):
            self.clocks = np.array(
                [
                    delay_coordinates.heisenberg_time(plan, plan.energies, r["spacing"])[
                        slots[0][1]
                    ]
                    for r in self.q
                ]
            )
        else:
            self.clocks = np.full(
                len(self.q),
                delay_coordinates.heisenberg_time(plan, plan.energies, spacing)[
                    slots[0][1]
                ],
            )
        self.edges = np.asarray(stat["edges"])
        self.map_failures = []

    def evaluate(self, omit_q=None, omit_s=None):
        sample = [i for i in range(len(self.q)) if i != omit_q]
        n = len(sample)
        cells = [Cell(self.stat) for _ in self.slots]
        paired = Pooled()
        if not n:
            return cells, paired
        values = np.empty((n, len(cells), 1, self.plan.contacts.channels))
        refs = np.full(values.shape[:-1], np.nan)
        for j, (cell, fits, entries) in enumerate(
            zip(cells, self.fits, self.modes, strict=True)
        ):
            t = [
                estimate.point if omit_s is None else drops[omit_s]
                for estimate, drops in fits
            ]
            modes = [entries[i] for i in sample]
            x, status = _adjust(modes, t, self.stat["model"])
            values[:, j, 0] = x
            if None not in t and sum(t) > 0:
                total = sum(t)
                refs[:, j, 0] = [
                    _number(Fraction(h) / total) if np.isfinite(h) else None
                    for h in self.clocks[sample]
                ]
            if omit_q is None and omit_s is None:
                cell.reasons["outside_unit_interval"] = sum(
                    v is not None and not 0 <= v <= 1 for v in t
                )
                for k, reason in enumerate(
                    ("ok", "missing_T", "cluster", "nonscalar", "nonpositive", "range")
                ):
                    if k:
                        cell.reasons[reason] = int(np.sum(status == k))
                for entry in modes:
                    cell.reasons["negative"] += int(entry["negative"].sum())
                    cell.reasons["repeated"] += int(np.sum(entry["resolution"] == 1))
                    cell.reasons["unresolved"] += int(np.sum(entry["resolution"] == 2))
        if self.stat["coordinate"] != "raw":
            run = SimpleNamespace(
                plan=self.plan,
                rows=[
                    SimpleNamespace(energies=np.asarray(self.q[i].get("levels")))
                    for i in sample
                ],
            )
            _, mapping, mapped, refs = delay_coordinates.map_times(
                run,
                values,
                refs,
                coordinate=self.stat["coordinate"],
                degree=self.stat["degree"],
            )
            if omit_q is None and omit_s is None:
                self.map_failures = [
                    [self.q[i]["index"], reason]
                    for i, reason in zip(sample, mapping["map_status"], strict=True)
                    if reason != "ok"
                ]
                for j, cell in enumerate(cells):
                    cell.reasons["mapping_failed"] = int(
                        np.sum(np.isfinite(values[:, j]) & ~np.isfinite(mapped[:, j]))
                    )
            values = mapped
        weights = np.ones(values.shape[-1])
        for i in range(n):
            terms = [
                contribute(c, values[i, j, 0], weights, refs[i, j, 0], edges=self.edges)
                for j, c in enumerate(cells)
            ]
            if self.paired and all(terms):
                paired.add(*terms)
        return cells, paired

    def fit(self):
        cells, pair = self.evaluate()
        cell = cells[0]
        estimates = (
            [pair.estimate()]
            if self.paired
            else [
                m.estimate(conditional=name == "difference" and self.stat["conditional"])
                for name, m in cell.fields.items()
            ]
            + [b.estimate() for b in cell.bins]
        )

        def omitted(i, j):
            groups, change = self.evaluate(i, j)
            if self.paired:
                return [change.point()]
            result = groups[0]
            points = [p.point() for p in (*result.fields.values(), *result.bins)]
            if self.stat["conditional"]:
                paired = result.fields["difference"]
                x, _, w, _ = paired.totals
                _, b, _, v = cell.fields["difference"].totals
                points[2] = x / w - b / v if w and v else None
            return points

        for entry in estimates:
            entry.variance = Fraction() if entry.point is not None else None
        populations = [((i, i if self.joint else None) for i in range(len(self.q)))]
        if not self.joint:
            populations.append((None, j) for j in range(len(self.s)))
        for population in populations:
            leaves = [omitted(i, j) for i, j in population]
            for k, entry in enumerate(estimates):
                variance = deletion_variance([row[k] for row in leaves])
                if variance is None:
                    entry.variance = None
                elif entry.variance is not None:
                    entry.variance += variance
        if self.paired:
            return pair, estimates[0]
        result = dict(zip(cell.fields, estimates[:3], strict=True), bins=estimates[3:])
        result.update({f"T_{i}": r for i, (r, _) in enumerate(self.fits[0])})
        return cell, result


class DelayRefit(DelaySummary):
    second_pass = True

    def __init__(self, plan, stat):
        super().__init__(plan, stat)
        self.rows = []
        self.secondary_failures = []

    def diagnostics(self):
        return super().diagnostics() | dict(secondary_failures=self.secondary_failures)

    def projection(self, *rows):
        i = rows[0].index
        key = role(self.stat, i)
        result = dict(index=i)
        if key != "S":
            row = rows[0]
            result["q_probe"] = [_probe(row, slot, False) for slot in self.cells]
            result["Q"] = [
                _q_projection(row.packed[slot], self.stat["model"])
                if row.evidence[slot][0] == 0
                else None
                for slot in self.cells
            ]
            if self.stat["coordinate"] == "fit" and row.valid:
                result["levels"] = row.energies.tolist()
            if isinstance(self.spacing, np.ndarray):
                result["spacing"] = self.spacing[i - 1].tolist()
        if key:
            s = rows[-1]
            if key == "joint" and self.plan.widened and not s.valid:
                result["s_failure"] = s.reason
            result["s_probe"] = [_probe(s, slot, True) for slot in self.cells]
            result["S"] = [
                np.stack(
                    (s.amplitudes[slot].real, s.amplitudes[slot].imag), axis=1
                ).tolist()
                if s.evidence[slot][0] == 0
                else None
                for slot in self.cells
            ]
        return result

    def _add(self, r):
        for k in ("Q", "S"):
            if k in r:
                self.probes.add(k, r["index"], r[k.lower() + "_probe"])
        if "s_failure" in r:
            self.secondary_failures.append([r["index"], [r["s_failure"]]])
        self.rows.append(r)

    def accept(self, *rows):
        self._add(self.projection(*rows))

    def snapshot(self):
        return dict(rows=self.rows)

    def restore(self, data, count, failures):
        if set(data) != {"rows"} or len(data["rows"]) != count:
            raise ValueError("Invalid refit support")
        for i, row in enumerate(data["rows"], 1):
            if type(row["index"]) is not int or row["index"] != i:
                raise ValueError("Wrong refit order")
            self._validate(row)
            self._add(row)
        self.probes.restore(
            self.probes.record(), count, failures, self.secondary_failures
        )

    def _validate(self, row):
        i = row["index"]
        key = role(self.stat, i)
        expected = {"index"}
        c = self.plan.contacts.channels

        def finite(data, shape):
            a = np.asarray(data)
            return a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all()

        if key != "S":
            expected.update(("Q", "q_probe"))
            if isinstance(self.spacing, np.ndarray):
                expected.add("spacing")
                if row.get("spacing") != self.spacing[i - 1].tolist():
                    raise ValueError("Mismatched refit spacing")
            if self.stat["coordinate"] == "fit" and row["q_probe"][0][0] not in (
                "eigensystem",
                "projection",
            ):
                expected.add("levels")
                if not finite(row.get("levels"), (self.plan.dimension,)) or np.any(
                    np.diff(row["levels"]) < 0
                ):
                    raise ValueError("Invalid mapping spectrum")
        if key:
            expected.update(("S", "s_probe"))
            if (
                key == "joint"
                and self.plan.widened
                and row["s_probe"][0][0] in ("projection", "eigensystem")
            ):
                expected.add("s_failure")
        if set(row) != expected:
            raise ValueError("Foreign refit fields")
        for name in ("Q", "S"):
            if name not in row:
                continue
            for payload, probe, _ in zip(
                row[name], row[name.lower() + "_probe"], self.cells, strict=True
            ):
                if (payload is None) != (probe[0] != "ok"):
                    raise ValueError("Contradictory refit support")
                if payload is None:
                    continue
                if name == "S":
                    ok = finite(payload, (c, 2))
                elif self.stat["model"] == "mean":
                    ok = (
                        len(payload) == 2
                        and finite(payload[0], (c,))
                        and not np.any(np.diff(payload[0]) < 0)
                        and len(payload[1]) == c
                        and all(type(k) is int and k in (0, 1, 2) for k in payload[1])
                    )
                else:
                    ok = finite(payload, (c * c,)) and min(payload[:c]) >= 0
                if not ok:
                    raise ValueError("Invalid delay projection")

    def projections(self, count, failures):
        return self.rows

    def estimates(self):
        results = {}
        pairs = []
        failed = {}
        for slot in self.cells:
            panel = Panel(self.plan, self.stat, self.rows, [slot])
            self.cells[slot], results[slot] = panel.fit()
            failed.update(panel.map_failures)
        for e in range(len(self.paired)):
            slots = [(m, e) for m in self.stat["paired"]]
            panel = Panel(self.plan, self.stat, self.rows, slots)
            self.paired[e], result = panel.fit()
            pairs.append(result)
        self.map_failures = [list(item) for item in sorted(failed.items())]
        return curves(self.plan, self.stat, results, pairs), self.diagnostics()
