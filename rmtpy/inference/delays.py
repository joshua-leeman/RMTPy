from fractions import Fraction
from math import nan

import numpy as np

from .connected import _root
from .grouped import number


def _variance(x):
    n = len(x)
    return (n * sum(z * z for z in x) - sum(x) ** 2) / (n * (n - 1))


def _sqrt(x):
    return _root(x.numerator, x.denominator)


def _ratio(rows):
    total = sum(x for x, w in rows)
    weight = sum(w for x, w in rows)
    deleted = []
    if len(rows) > 1:
        deleted = [(total - x) / (weight - w) for x, w in rows]
    return total / weight, deleted


def _summary(rows, *, reference=None, conditional=False):
    if not rows:
        return nan, nan, nan
    estimate, deleted = _ratio(rows)
    observations = [x / w for x, w in rows]
    if reference is not None:
        target, targets = _ratio(reference)
        estimate -= target
        if conditional:
            observations = [x - target for x in observations]
        else:
            deleted = [x - y for x, y in zip(deleted, targets, strict=True)]
            observations = [
                x - y / w for x, (y, w) in zip(observations, reference, strict=True)
            ]
    n = len(rows)
    if n == 1:
        return number(estimate), nan, nan
    variance = _variance(deleted) * (n - 1) ** 2 / n
    return number(estimate), _sqrt(variance), _sqrt(_variance(observations))


def _series(shape, names):
    return {key: np.full(shape, nan) for key in names}


def _write(values, name, index, summary):
    for ending, statistic in zip(("", "_se", "_spread"), summary, strict=True):
        values[name + ending][index] = statistic


def _positive(rows):
    return [row for row in rows if row[1]]


def _joint(first, second):
    common = [(x, y) for x, y in zip(first, second, strict=True) if x[1] and y[1]]
    return [x for x, y in common], [y for x, y in common]


def _means(rows, paired):
    shape = rows.shape[1:]
    values = _series(shape, ("mean", "mean_se", "mean_spread"))
    values["draw_mean"] = np.full(rows.shape, nan)
    for index in np.ndindex(shape):
        column = rows[(slice(None), *index)]
        _write(values, "mean", index, _summary(_positive(column)))
        values["draw_mean"][(slice(None), *index)] = [
            number(x / w) if w else nan for x, w in column
        ]
    if paired is not None:
        left, right = paired
        values.update(_series(shape[1:], ("paired", "paired_se", "paired_spread")))
        values["paired_retained"] = np.zeros(shape[1:], dtype=np.int64)
        for e in range(shape[1]):
            x, y = _joint(rows[:, left, e], rows[:, right, e])
            _write(values, "paired", e, _summary(x, reference=y))
            values["paired_retained"][e] = len(x)
    return values


def contrast(a, b, paired):
    rows = np.empty(a.shape, object)
    for index in np.ndindex(a.shape):
        rows[index] = (
            (Fraction(a[index]) - Fraction(b[index]), 1)
            if np.isfinite(a[index]) and np.isfinite(b[index])
            else (0, 0)
        )
    return _means(rows, paired)


def _weighted(samples, weights):
    rows = np.empty(samples.shape[:-1], object)
    for idx in np.ndindex(rows.shape):
        pairs = [
            (Fraction(v), Fraction(w))
            for v, w in zip(samples[idx], weights[idx], strict=True)
            if w > 0 and np.isfinite(v)
        ]
        rows[idx] = sum(x * w for x, w in pairs), sum(w for x, w in pairs)
    return rows


def _density(mass, width):
    with np.errstate(under="ignore", over="ignore"):
        density = mass / width
    return np.where(np.isfinite(density) & ((density != 0) | (mass == 0)), density, nan)


def bin_indices(samples, edges, eligible):
    which = np.searchsorted(edges, samples, side="right")
    which[samples == edges[-1]] = len(edges) - 1
    which[~eligible] = -1
    return which


def distribution(
    samples, weights, edges, reference, *, paired=None, conditional=False, fixed=False
):
    eligible = np.isfinite(samples) & np.isfinite(weights) & (weights > 0)
    selected = np.where(eligible, weights, 0.0)
    rows = _weighted(samples, selected)
    values = _means(rows, paired)
    ref = _weighted(reference[..., None], np.ones((*reference.shape, 1)))
    shape = rows.shape[1:]
    values.update(
        _series(
            shape,
            (
                "reference",
                "reference_se",
                "reference_spread",
                "difference",
                "difference_se",
                "difference_spread",
            ),
        )
    )
    values["common_retained"] = np.zeros(shape, dtype=np.int64)
    which = bin_indices(samples, edges, eligible)
    bins = len(edges) + 1
    counts = np.zeros((*shape, bins), dtype=np.int64)
    values.update(_series(counts.shape, ("mass", "mass_se", "mass_spread")))
    for index in np.ndindex(shape):
        column = (slice(None), *index)
        draws = rows[column]
        refs = _positive(ref[column])
        _write(values, "reference", index, _summary(refs))
        if fixed and refs:
            values["reference_se"][index] = 0.0
        joint, targets = _joint(draws, ref[column])
        values["common_retained"][index] = len(joint)
        _write(
            values,
            "difference",
            index,
            _summary(joint, reference=targets, conditional=conditional),
        )
        memberships = which[column]
        counts[index] = np.bincount(memberships[memberships >= 0], minlength=bins)
        contributors = sum(bool(w) for _, w in draws)
        for k in range(bins):
            if not counts[(*index, k)]:
                if contributors:
                    uncertainty = 0.0 if contributors > 1 else nan
                    _write(values, "mass", (*index, k), (0.0, uncertainty, uncertainty))
                continue
            pieces = [
                (sum(map(Fraction, row[b == k])), w)
                for b, row, (_, w) in zip(
                    memberships, selected[column], draws, strict=True
                )
                if w
            ]
            _write(values, "mass", (*index, k), _summary(pieces))
    values.update(
        counts=counts,
        bin_index=which,
        draw_retained=eligible.sum(axis=-1),
        draw_weight=selected.sum(axis=-1),
    )
    widths = np.diff(edges)
    log_widths = np.diff(np.log(edges))
    narrow = widths < edges[:-1]
    log_widths[narrow] = np.log1p(widths[narrow] / edges[:-1][narrow])
    for suffix in ("", "_se"):
        mass = values["mass" + suffix][..., 1:-1]
        values["density" + suffix] = _density(mass, widths)
        values["log_density" + suffix] = _density(mass, log_widths)
    return values


def compare(first, second, *, left, right, conditional=False):
    from ..records import DelayResult, validate_result

    for result in first, second:
        if not isinstance(result, DelayResult) or result.kind != "delays":
            raise ValueError("Specify two delay estimates")
        validate_result(result)
    if (
        type(conditional) is not bool
        or first.unit != second.unit
        or first.coordinate != second.coordinate
        or first.details["degree"] != second.details["degree"]
    ):
        raise ValueError("Expected compatible delay coordinates and units")

    def rows(result, index):
        values = result.values
        if (
            not isinstance(index, (tuple, list))
            or len(index) != 2
            or any(
                type(k) is not int or not 0 <= k < n
                for k, n in zip(index, values["mean"].shape, strict=True)
            )
        ):
            raise ValueError("Specify a strength and an energy by position")
        if result.method == "contrast":
            return [
                (Fraction(a) - Fraction(b), 1)
                if np.isfinite(a) and np.isfinite(b)
                else (0, 0)
                for a, b in values["diagonals"][(slice(None), *index)]
            ]
        selection = (slice(None), *index)
        return _weighted(values["samples"][selection], values["sample_weight"][selection])

    a, b = rows(first, left), rows(second, right)
    if first.membership == second.membership and first.generation == second.generation:
        x, y = _joint(a, b)
        mean, se, _ = _summary(x, reference=y, conditional=conditional)
        return dict(difference=mean, se=se, retained=(len(x), len(y)), paired=True)
    if set(first.membership).intersection(second.membership):
        raise ValueError("Pair identical ordered draws or supply disjoint identities")
    x, y = _positive(a), _positive(b)
    mean = se = nan
    if x and y:
        lhs, d1 = _ratio(x)
        rhs, d2 = _ratio(y)
        mean = number(lhs - rhs)
        if d1 and (conditional or d2):
            variance = _variance(d1) * (len(x) - 1) ** 2 / len(x)
            if not conditional:
                variance += _variance(d2) * (len(y) - 1) ** 2 / len(y)
            se = _sqrt(variance)
    return dict(difference=mean, se=se, retained=(len(x), len(y)), paired=False)
