from fractions import Fraction
from math import isfinite, tau

import numpy as np

from .channel_grid import Curves
from .families import correlations, enhancement
from .inference import grouped, ordered
from .transmission_moments import scaled_components


def _selection(plan, stat, key):
    """Map ordered channel requests to measured amplitude slots.

    For zero-based (a,b,c,d) use X=S_ab at the first endpoint and Y=S_cd at the
    second. reverse swaps endpoints while preserving channel labels. Normal
    covariance conjugates Y and anomalous covariance uses Y directly. Enhancement
    needs the two diagonals and S_ab at the center.

    Return the reduction module, moment degrees and ordered endpoint-slot
    selections. The plan must already contain every requested slot.
    """
    indices = {slot: i for i, slot in enumerate(plan.slots)}
    if key[0] == "center":
        return ordered, (1, 1, 2), [((0, i),) for i in range(len(indices))]
    if stat["kind"] == "enhancement":
        slots = [
            ((0, indices[a, a]), (0, indices[b, b]), (0, indices[a, b]))
            for a, b in stat["directions"]
        ]
        return enhancement, (1, 1, 2) * 3, slots
    first, second = (1, 0) if stat["reverse"] else (0, 1)
    slots = [
        ((first, indices[a, b]), (second, indices[c, d])) for a, b, c, d in stat["pairs"]
    ]
    degrees = (1,) * 4 + (2,) * 6 + (4,) + (3,) * 4 + (2,) * 2
    return correlations, degrees, slots


class Block:
    def __init__(self, plan, stat, key):
        module, self.degrees, slots = _selection(plan, stat, key)
        self.moments = module._moments
        self.groups = stat["groups"]
        self.arity = len(slots[0])
        self.slots = slots.copy()
        if key[0] == "paired":
            width = 2 if module is correlations else 1
            self.slots.extend(
                tuple((i + width, j) for i, j in entries) for entries in slots
            )
        self.scale = 1
        self.sums = [
            [[0] * len(self.degrees) for _ in range(self.groups)] for _ in self.slots
        ]

    def accept(self, index, amplitudes):
        # A missing observation must leave later Hamiltonians in their original groups.
        group = (index - 1) % self.groups
        d, components = scaled_components(
            amplitudes[i][j] for slots in self.slots for i, j in slots
        )
        if d > self.scale:
            ratios = [(d // self.scale) ** k for k in self.degrees]
            for sums in self.sums:
                for row in sums:
                    for j, ratio in enumerate(ratios):
                        row[j] *= ratio
            self.scale = d
        width = 2 * self.arity
        scale = self.scale // d
        for i, sums in enumerate(self.sums):
            values = components[i * width : (i + 1) * width]
            row = sums[group]
            for j, v in enumerate(self.moments(*(scale * x for x in values))):
                row[j] += v

    def record(self):
        return [self.scale, self.sums]

    def restore(self, record, counts):
        scale, sums = record
        if (
            type(scale) is not int
            or not 1 <= scale <= 2**1074
            or scale & (scale - 1)
            or len(sums) != len(self.slots)
        ):
            raise ValueError("Invalid ordered checkpoint")
        for table in sums:
            for row, n in zip(table, counts, strict=True):
                if len(row) != len(self.degrees) or any(
                    type(x) is not int or (not n and x) for x in row
                ):
                    raise ValueError("Inconsistent original group totals")
                if n == 1:
                    if self.arity == 2:
                        entries = row[:4]
                    else:
                        entries = [v for i, v in enumerate(row) if i % 3 != 2]
                    if tuple(row) != self.moments(*entries):
                        raise ValueError("Inconsistent singleton group")
                if self.arity == 2:
                    a, b, c, d, r, s, u, v, x2, y2, joint, *_, aa, cc = row
                    if (
                        min(
                            joint,
                            n * aa - a * a,
                            n * (x2 - aa) - b * b,
                            n * cc - c * c,
                            n * (y2 - cc) - d * d,
                        )
                        < 0
                        or max(r * r + s * s, u * u + v * v) > x2 * y2
                    ):
                        raise ValueError("Inconsistent ordered moments")
                elif any(
                    n * row[j + 2] < row[j] ** 2 + row[j + 1] ** 2
                    for j in range(0, len(row), 3)
                ):
                    raise ValueError("Negative amplitude variance")
        self.scale = scale
        self.sums = sums

    def totals(self, i, sizes):
        scales = (self.scale,) * self.arity
        n = sum(sizes)
        table = self.sums[i]
        total = tuple(map(sum, zip(*table, strict=True)))
        yield n, scales, total
        for row, size in zip(table, sizes, strict=True):
            yield n - size, scales, tuple(a - b for a, b in zip(total, row, strict=True))


def _summary(family, blocks, key, counts, i):
    sizes = counts[key]
    data = dict(labels=None, sizes=np.asarray(sizes), retained=sum(sizes))
    return family.summarize(data, list(blocks[key].totals(i, sizes)))


def _contrast(family, blocks, counts, k, stat, i, length):
    if not blocks:
        return {}
    independent = stat["reference"] is not None
    a, b = (("left", k), ("right", k)) if independent else (("paired", k),) * 2
    first = _summary(family, blocks, a, counts, i)
    second = _summary(family, blocks, b, counts, i if independent else i + length)
    result = grouped.difference(
        first,
        second,
        independent=independent,
        conditional=stat["conditional"],
        enhancement=family is enhancement,
    )
    if family is enhancement:
        result["zero_omission"] = any(
            np.any(x[0]["deleted_denominator"] == 0) for x in (first, second)
        )
    return result


def _write(curves, x, axis, prefix, i, n, data, *, other=None):
    size = min(n, other) if other is not None else n

    def emit(field, component="", *, minimum=2, error=None, reason=None):
        name = f"{prefix}{field}_{i}" + ("_" + component if component else "")
        point = data.get(field)
        if component and point is not None:
            point = getattr(point, component)
        se = data.get(error)
        if point is not None and isfinite(point):
            reason = "negative_correction" if field == "F" and point < 0 else None
        elif size < minimum:
            reason = "insufficient_draws" if size else "no_usable_draws"
        elif field in (
            "F",
            "plugin",
            "bias",
            "difference",
            "difference_plugin",
            "largest_fraction",
        ):
            if data.get("denominator") == 0 or data.get("difference_zero_denominator"):
                reason = "zero_denominator"
            elif data.get("zero_omission") or np.any(
                data.get("deleted_denominator") == 0
            ):
                reason = "zero_deleted_denominator"
        missing = reason or "unavailable_deletions"
        if (
            error
            and (
                data.get("zero_omission") or np.any(data.get("deleted_denominator") == 0)
            )
            and reason != "zero_denominator"
        ):
            missing = "zero_deleted_denominator"
        curves.add(
            name,
            x,
            axis,
            n,
            point,
            se=se,
            reason=reason,
            error=missing if error else None,
        )

    return emit


def _correlation(emit):
    for field in ("mean_x", "mean_y"):
        for component in ("real", "imag"):
            emit(field, component, minimum=1)
            emit(f"sd_{field[-1]}_{component}")
    for field in ("normal", "anomalous", "normal_plugin", "anomalous_plugin"):
        stem = "" if field == "normal" else field + "_"
        for component in ("real", "imag"):
            emit(
                field,
                component,
                minimum=1 if field.endswith("plugin") else 2,
                error=stem + component + "_se",
            )
        emit(stem + "real_imag_covariance", reason="unavailable_deletions")
    for field in (
        "intensity",
        "gaussian",
        "residual",
        "gaussian_plugin",
        "residual_plugin",
    ):
        emit(
            field,
            minimum=4 if field in ("gaussian", "residual") else 2,
            error=field + "_se",
        )
    for field in ("two", "four", "residual_bias"):
        emit(field, minimum=4)


def _enhancement(emit):
    emit("F", error="se", reason="unavailable_deletions")
    emit("plugin", error="se")
    emit("bias", reason="unavailable_deletions")
    for field in (
        "variance_a",
        "variance_b",
        "denominator",
        "minimum_denominator",
        "largest_fraction",
        "influential_group",
    ):
        emit(field)


def _center(plan, m, sizes, block, curves, ratios):
    n = sum(sizes)
    strength = plan.multipliers[m]

    def emit(key, x, *, units="1", minimum=2, **kwargs):
        reason = "insufficient_draws" if 0 < n < minimum else None
        if (
            x is not None
            and isfinite(x)
            and key.startswith(("T_", "mean_T"))
            and "covariance" not in key
            and not 0 <= x <= 1
        ):
            reason = "outside_unit_interval"
        curves.add(
            key, strength, "multiplier", n, x, units=units, reason=reason, **kwargs
        )

    channels = plan.contacts.channels
    diagonal = {}
    for i, (a, b) in enumerate(plan.slots):
        data = (
            [ordered._central_amplitude(*row) for row in block.totals(i, sizes)]
            if block
            else []
        )
        for part in ("real", "imag"):
            emit(
                f"mean_{i}_{part}", getattr(data[0][0], part) if data else None, minimum=1
            )
        emit(f"variance_{i}", data[0][1] if data else None)
        if a == b:
            diagonal[a] = data
    if len(diagonal) != channels:
        return
    for j, suffix in ((2, ""), (3, "_plugin")):
        parts = {
            f"T{suffix}_{a}": [row[j] for row in diagonal[a]] for a in range(channels)
        }
        total = [
            sum(row) if None not in row else None
            for row in zip(*parts.values(), strict=True)
        ]
        scales = {"sum_T": 1, "mean_T": Fraction(1, channels)}
        if (d := plan.binding["spacing"]) is not None:
            scales["width"] = Fraction(d) / Fraction(tau)
        for field, scale in scales.items():
            parts[field + suffix] = [scale * v if v is not None else None for v in total]
        for name, values in parts.items():
            summary = (
                grouped.DeleteGroups(values[0], values[1:], sizes) if values else None
            )
            emit(
                name,
                grouped.number(summary.full) if summary else None,
                minimum=1 if suffix else 2,
                units="E" if name.startswith("width") else "1",
                se=summary.se if summary else None,
                error="unavailable_deletions",
            )
            if name == "mean_T" + suffix:
                for i, ratio in enumerate(ratios):
                    joint = grouped.number(summary.covariance(ratio)) if summary else None
                    emit(f"{name}_covariance_{i}", joint)


def results(plan, stat, counts, blocks):
    curves = Curves()
    elastic = stat["kind"] == "enhancement"
    family = enhancement if elastic else correlations
    length = len(stat["directions" if elastic else "pairs"])
    axis = "multiplier" if elastic else f"gap ({plan.units})"
    for m, strength in enumerate(plan.multipliers):
        ratios = []
        for k in range(1 if elastic else len(plan.gaps)):
            x = strength if elastic else plan.gaps[k]
            key = ("level", m, k)
            prefix = "" if elastic else f"m{m}_"
            for i in range(length):
                data, summary = (
                    _summary(family, blocks, key, counts, i) if blocks else ({}, (None,))
                )
                if elastic:
                    ratios.append(summary[0])
                    if data.get("influential_group") == -1:
                        data["influential_group"] = None
                emit = _write(curves, x, axis, prefix, i, sum(counts[key]), data)
                if elastic:
                    _enhancement(emit)
                else:
                    _correlation(emit)
        if ("center", m) in counts:
            key = ("center", m)
            _center(plan, m, counts[key], blocks[key] if blocks else None, curves, ratios)
    if stat["contrast"] is not None:
        for k in range(1 if elastic else len(plan.gaps)):
            x = 0.0 if elastic else plan.gaps[k]
            axis = "gap (energy)" if elastic else axis
            a, b = (
                (("left", k), ("right", k)) if stat["reference"] else (("paired", k),) * 2
            )
            for i in range(length):
                data = _contrast(family, blocks, counts, k, stat, i, length)
                emit = _write(
                    curves, x, axis, "", i, sum(counts[a]), data, other=sum(counts[b])
                )
                if elastic:
                    emit(
                        "difference",
                        error="difference_se",
                        reason="unavailable_deletions",
                    )
                    emit("difference_plugin", error="difference_se")
                else:
                    for part in ("real", "imag"):
                        emit("difference", part, error=f"difference_{part}_se")
    return curves.values


def theory(plan, stat, key, law, branch):
    from .theory import placement, sweep

    parts = key.split("_")
    if branch is None:
        if plan.binding["spacing"] is None:
            raise ValueError("Local comparisons require positive spacing")
        solved = [
            placement.solve(plan.generation, plan.contacts, m, plan.center, law)
            for m in plan.multipliers
        ]
        t = np.array([row[1] for row in solved])
        if key == "mean_T":
            y = t.mean(axis=1)
        elif key == "sum_T":
            y = t.sum(axis=1)
        elif key == "width":
            y = t.sum(axis=1) * plan.binding["spacing"] / tau
        elif parts[0] == "T":
            y = t[:, int(parts[1])]
        else:
            a, b = plan.slots[int(parts[1])]
            if a != b:
                raise ValueError("The contact law predicts diagonal amplitudes")
            y = getattr(np.array([row[0][a] for row in solved]), parts[-1])
        traces = [row[3] for row in solved]
        source = f"{law} at the measured center"
        missing = ["unverified_center"] * len(y)
    else:
        elastic = stat["kind"] == "enhancement"
        settings = dict(kind=stat["kind"], law=law, branch=branch)
        if elastic:
            settings.update(directions=stat["directions"])
            if branch.startswith("bulk"):
                settings.update(branch="bulk", dyson_index=int(branch[-1]))
        else:
            settings.update(
                pairs=stat["pairs"],
                gaps=-np.asarray(plan.gaps) if stat["reverse"] else plan.gaps,
            )
        values, details, _ = sweep.calculate(plan, **settings)
        traces = details["solvers"]
        source = f"{law} with {branch}, " + details["approximation"]
        if elastic:
            i = int(parts[-1])
            q = values["F"][:, i]
            if branch.startswith("bulk"):
                missing = [
                    "zero_total" if t == 0 else "unverified_quadrature"
                    for t in values["total"]
                ]
            else:
                route = details["variance_indices"][i]
                missing = [
                    "invalid_variance"
                    if np.isfinite(v[route]).all()
                    else "unverified_variance"
                    for v in values["variance"]
                ]
            if parts[0] == "difference":
                a, b = stat["contrast"]
                y = [q[a] - q[b]]
                missing = [missing[b] if np.isfinite(q[a]) else missing[a]]
            else:
                y = q
        else:
            q = getattr(values["normal"][:, :, int(parts[-2])], parts[-1])
            if parts[0] == "difference":
                a, b = stat["contrast"]
                y = q[a] - q[b]
                supported = values["supported"][a] & values["supported"][b]
            else:
                m = int(parts[0][1:])
                y = q[m]
                supported = values["supported"][m]
            missing = [
                "unverified_quadrature" if ok else "outside_support" for ok in supported
            ]
    routes = ", ".join(t["requested"] + " to " + t["effective"] for t in traces)
    return y, f"{source} ({routes})", missing
