from fractions import Fraction
from itertools import combinations_with_replacement
from math import atan2, isfinite, tau

import numpy as np

from .channel_grid import Curves
from .inference.connected import ordered_products
from .inference.transmission import _scales
from .transmission_moments import Quadratic, _display, scaled_components


def _fields(plan, stat, level):
    c = plan.contacts.channels
    index = {slot: j for j, slot in enumerate(plan.slots)}
    if level:
        for j in range(len(plan.slots)):
            yield "mean", j, (j,)
    diagonal = tuple(index[i, i] for i in range(c))
    for i, j in enumerate(diagonal):
        yield "T", i, (j,)
    yield "sum_T", None, diagonal
    if level:
        for i, b in enumerate(stat["columns"]):
            yield "flux", i, tuple(index[a, b] for a in range(c))
    for i, (a, b, c, f) in enumerate(stat["pairs"]):
        yield "cov", i, (index[a, b], index[c, f])


def _size(kind, slots):
    if kind == "mean":
        return 2
    if kind == "cov":
        return 6
    return 2 * len(slots) + 1


def _features(kind, slots, amplitudes):
    d, components = scaled_components(z[i] for z in amplitudes for i in slots)
    width = 2 * len(slots)
    row = []
    for start in range(0, len(components), width):
        x = components[start : start + width]
        row.extend(d * v for v in x)
        if kind == "cov":
            row.extend(ordered_products(*x))
        elif kind != "mean":
            row.append(sum(v * v for v in x))
    return Quadratic.single(d * d, tuple(row))


class Block:
    def __init__(self, plan, stat, key):
        self.fields = list(_fields(plan, stat, key[0] == "level"))
        arms = 2 if key[0] == "paired" else 1
        self.tables = [
            Quadratic.empty(arms * _size(kind, slots)) for kind, _, slots in self.fields
        ]

    def accept(self, index, amplitudes):
        for i, (kind, _, slots) in enumerate(self.fields):
            self.tables[i] = self.tables[i].merge(_features(kind, slots, amplitudes))

    def record(self):
        return [table.record() for table in self.tables]

    def restore(self, data, counts):
        for i, record in enumerate(data):
            if i >= len(self.tables):
                raise ValueError("Unexpected transmission moment")
            t = Quadratic.restore(record, len(self.tables[i].totals))
            if t.count != counts[0]:
                raise ValueError("Incorrect transmission sample size")
            kind, _, slots = self.fields[i]
            width = _size(kind, slots)
            gram = dict(
                zip(
                    combinations_with_replacement(range(len(t.totals)), 2),
                    t.products,
                    strict=True,
                )
            )
            for j in range(0, len(t.totals), width):
                if kind == "cov":
                    r = gram[j, j + 2] + gram[j + 1, j + 3]
                    s = gram[j + 1, j + 2] - gram[j, j + 3]
                    if (r, s) != (t.totals[j + 4] * t.scale, t.totals[j + 5] * t.scale):
                        raise ValueError("Inconsistent ordered product")
                elif kind != "mean":
                    end = j + width - 1
                    if sum(gram[k, k] for k in range(j, end)) != t.totals[end] * t.scale:
                        raise ValueError("Inconsistent transmission trace")
            self.tables[i] = t
        if len(data) != len(self.tables):
            raise ValueError("Incomplete transmission checkpoint")


def _score(kind, x, n, q, correction, imag):
    if kind == "cov":
        a, b, c, d, r, s = x
        if imag:
            return n * q * s - b * c + a * d, (-d, c, b, -a, 0, -n * q)
        return n * q * r - a * c - b * d, (c, d, a, b, -n * q, 0)
    *components, trace = x
    numerator = correction * q * trace - sum(v * v for v in components)
    return numerator, (*(2 * v for v in components), -(1 + correction) * q)


def _estimate(table, kind, correction, imag, paired, conditional):
    """Return the selected block estimate and deletion variance.

    For diagonal transmission the plug-in is 1−|mean S_aa|². With correction=1 use
    products from distinct Hamiltonians, equivalently adding the complex sample
    variance divided by n. Keep out-of-range estimates visible.

    A paired table uses the first block minus the second on common support. With
    conditional=True subtract the same reference in the point but omit its
    deletion variation. Insufficient rows give missing components. A corrected
    point needs two rows and its deletion variance needs three.
    """
    n, q = table.count, table.scale
    if n <= correction:
        return None, None
    x = table.totals
    width = len(x) // 2 if paired else len(x)
    numerator, weights = _score(kind, x[:width], n, q, correction, imag)
    if paired:
        other, second = _score(kind, x[width:], n, q, correction, imag)
        numerator -= other
        # Subtract a conditional reference only in the point estimate.
        weights += (0,) * width if conditional else tuple(-w for w in second)
    elif kind != "cov":
        background = width // 2 if kind == "sum_T" else 1
        numerator += background * n * (n - correction) * q * q
    value = Fraction(numerator, n * (n - correction) * q * q)
    variance = table.variance(weights, (n - 1) * (n - 1 - correction) * q * q)
    return value, variance


def _comparison(table, other, kind, correction, imag, paired, conditional):
    if table is None:
        return None, None
    point, variance = _estimate(table, kind, correction, imag, paired, conditional)
    if other is not None:
        y, v = _estimate(other, kind, correction, imag, False, False)
        if point is None or y is None:
            return None, None
        point -= y
        if not conditional:
            variance = variance + v if None not in (variance, v) else None
    return point, variance


def _mean(table, j, prefix, add, n):
    x, y = table.totals if table else (0, 0)
    for label, u, weights in (("real", x, (1, 0)), ("imag", y, (0, 1))):
        if table and n:
            mean = _display(Fraction(u, n * table.scale))
            v = table.variance(weights, (n - 1) * table.scale)
        else:
            mean = v = None
        se = _display(v, root=True)
        sd = _display(n * v, root=True) if v is not None else None
        error = "insufficient_deletions" if n < 2 else "range"
        add(f"{prefix}mean_{j}_{label}", mean, se=se, error=error)
        add(
            f"{prefix}mean_sd_{j}_{label}", sd, reason=error if sd is None and n else None
        )
    scale = max(abs(x), abs(y))
    phase = atan2(y / scale, x / scale) if scale else None
    add(
        f"{prefix}phase_{j}",
        phase,
        units="rad",
        reason="zero_mean" if n and not scale else None,
    )


def _scaled(point, variance, d):
    if not isfinite(d):
        return None, None
    factor = Fraction(d) / Fraction(tau)
    return (
        _display(point * factor) if point is not None else None,
        _display(variance * factor**2, root=True) if variance is not None else None,
    )


def results(plan, stat, counts, blocks):
    curves = Curves()
    spacing = dict(
        density=np.empty(len(plan.energies)), spacing=np.empty(len(plan.energies))
    )
    if blocks is not None:
        _scales(spacing, plan)
    else:
        for x in spacing.values():
            x.fill(np.nan)
    for e, energy in enumerate(plan.energies):
        density, d = map(float, (spacing["density"][e], spacing["spacing"][e]))
        curves.add("density", energy, "energy (E)", 0, density, units="1/E")
        curves.add(
            "spacing",
            energy,
            "energy (E)",
            0,
            d,
            units="E",
            reason="outside_density_support" if density == 0 else None,
        )
        for m in range(len(plan.multipliers) + int(stat["contrast"] is not None)):
            level = m < len(plan.multipliers)
            paired = not level and stat["reference"] is None
            key = ("level", m, e) if level else ("paired" if paired else "left", e)
            ref = key if level or paired else ("right", e)
            n = counts[key][0]
            r = counts[ref][0]
            prefix = f"m{m}_" if level else "delta_"
            conditional = not level and stat["conditional"]

            def add(name, value, energy=energy, n=n, **options):
                curves.add(name, energy, "energy (E)", n, value, **options)

            for i, (kind, j, slots) in enumerate(_fields(plan, stat, level)):
                table = blocks[key].tables[i] if blocks else None
                other = blocks[ref].tables[i] if blocks and ref != key else None
                if kind == "mean":
                    _mean(table, j, prefix, add, n)
                    continue
                for correction in (1, 0):
                    name = prefix + kind + ("" if correction else "_plugin")
                    if j is not None:
                        name += f"_{j}"
                    reason = (
                        "no_usable_draws"
                        if not min(n, r)
                        else "insufficient_draws"
                        if min(n, r) <= correction
                        else None
                    )
                    error = reason or (
                        "insufficient_deletions"
                        if (n if conditional else min(n, r)) <= correction + 1
                        else "range"
                    )
                    for suffix in ("_real", "_imag") if kind == "cov" else ("",):
                        point, variance = _comparison(
                            table,
                            other,
                            kind,
                            correction,
                            suffix == "_imag",
                            paired,
                            conditional,
                        )
                        value, se = _display(point), _display(variance, root=True)
                        status = reason
                        if level and value is not None and kind != "cov":
                            if kind == "sum_T" and not 0 <= value <= len(slots):
                                status = "outside_sum_range"
                            elif kind != "sum_T" and not 0 <= value <= 1:
                                status = "outside_unit_interval"
                        add(
                            name + suffix,
                            value,
                            se=se,
                            reason=status or ("range" if value is None else None),
                            error=error,
                        )
                        if kind == "sum_T":
                            for field, scale, unit in (
                                ("escape", 1.0, "spacings"),
                                ("width", d, "E"),
                            ):
                                target = name.replace("sum_T", field)
                                missing = reason or (
                                    "outside_density_support"
                                    if density == 0 and field == "width"
                                    else None
                                )
                                y, dy = _scaled(point, variance, scale)
                                add(
                                    target,
                                    y,
                                    se=dy,
                                    units=unit,
                                    reason=missing or ("range" if y is None else None),
                                    error=missing or error,
                                )
    return curves.values


def theory(plan, stat, key, law, branch):
    from .scattering import AccuracyStatus
    from .theory import comparison

    if key == "spacing":
        openings, field = [0], key
    else:
        prefix, field = key.split("_", 1)
        openings = stat["contrast"] if prefix == "delta" else [int(prefix[1:])]

    def curve(m):
        values, details, _ = comparison.calculate(
            plan, law=law, opening=m, zero_gap=bool(branch), pairs=stat["pairs"]
        )
        parts = field.split("_")
        if field == "sum_T":
            y = values["T"].sum(axis=1)
        elif parts[0] == "T":
            y = values["T"][:, int(parts[1])]
        elif parts[0] in ("mean", "phase"):
            a, b = plan.slots[int(parts[1])]
            if a != b:
                raise ValueError("The contact law predicts diagonal amplitudes")
            x = values["mean"][:, a]
            y = (
                np.where(x != 0, np.angle(x), np.nan)
                if parts[0] == "phase"
                else getattr(x, parts[2])
            )
        elif parts[0] == "cov":
            i, j = int(branch == "GUE"), int(parts[1])
            ok = values["accuracy_status"][i, :, j] == AccuracyStatus.CONVERGED
            y = np.where(ok, getattr(values["cov"][i, :, j], parts[-1]), np.nan)
        else:
            y = values[field]
        return y, details["backend"]

    y, backend = curve(openings[0])
    if len(openings) == 2:
        other, second = curve(openings[1])
        y = y - other
        backend += f" and {second}"
    source = f"{law} at measured energies ({backend})"
    if branch:
        source += f", {branch} zero gap benchmark"
    missing = (
        "unverified_quadrature"
        if branch
        else "zero_mean"
        if field.startswith("phase_")
        else "no_local_density"
    )
    return y, source, [missing] * len(y)
