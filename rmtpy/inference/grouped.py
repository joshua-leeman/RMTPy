from fractions import Fraction
from math import nan

import numpy as np

from .connected import _ratio, _root, components


def support(*samples, groups):
    if type(groups) is not int or groups < 3:
        raise ValueError("Specify at least three deletion groups")
    values = np.asarray(samples)
    if values.ndim != 2 or values.dtype.kind not in "uifc":
        raise ValueError("Expected aligned numerical amplitude vectors")
    valid = np.isfinite(values).all(axis=0)
    labels = np.full(len(valid), -1, dtype=int)
    labels[valid] = np.arange(valid.sum()) % groups
    return dict(
        retained=int(valid.sum()),
        labels=labels,
        sizes=np.bincount(labels[valid], minlength=groups),
    )


def reductions(labels, sizes, moments, *samples):
    valid = labels >= 0
    parts = [components(np.asarray(sample)[valid].astype(complex)) for sample in samples]
    unit = tuple(x.denominator for x in parts)
    columns = [v for x in parts for v in (x.real, x.imag)]
    width = len(moments(*([0] * len(columns))))
    subtotals = [[0] * width for _ in sizes]
    for group, row in zip(labels[valid], zip(*columns, strict=True), strict=True):
        subtotal = subtotals[group]
        for i, value in enumerate(moments(*row)):
            subtotal[i] += value
    total = tuple(map(sum, zip(*subtotals, strict=True)))
    n = int(sum(sizes))
    yield n, unit, total
    for group, size in zip(subtotals, sizes, strict=True):
        yield n - int(size), unit, tuple(a - b for a, b in zip(total, group, strict=True))


def ratio(numerator, denominator):
    return Fraction(numerator, denominator) if denominator else None


def number(x):
    return _ratio(x.numerator, x.denominator) if x is not None else nan


def subtract(x, y):
    return x - y if x is not None and y is not None else None


def _error(variance):
    return (
        _root(variance.numerator, variance.denominator) if variance is not None else nan
    )


def _pairwise_sum(terms):
    values = list(terms)
    while len(values) > 1:
        pairs = iter(values)
        values = [left + next(pairs, 0) for left in pairs]
    return values[0]


class DeleteGroups:
    def __init__(self, full, deleted, sizes):
        self.full = full
        self.sizes = tuple(map(int, sizes))
        self.deleted = tuple(
            x if m else None for m, x in zip(self.sizes, deleted, strict=True)
        )
        n = sum(self.sizes)
        self.pseudo = tuple(
            full + (n - m) * (full - x) / m
            if full is not None and x is not None
            else None
            for m, x in zip(self.sizes, self.deleted, strict=True)
        )
        occupied = [(m, p) for m, p in zip(self.sizes, self.pseudo, strict=True) if m]
        self.center = None
        if len(occupied) >= 3 and all(p is not None for _, p in occupied):
            self.center = _pairwise_sum(m * p for m, p in occupied) / n
        self.divisor = n * (len(occupied) - 1)

    def covariance(self, other):
        if self.sizes != other.sizes:
            raise ValueError("Reestimate with the same deletion sizes")
        if self.center is None or other.center is None:
            return None
        product = _pairwise_sum(
            m * x * y
            for m, x, y in zip(self.sizes, self.pseudo, other.pseudo, strict=True)
            if m
        )
        return (product - sum(self.sizes) * self.center * other.center) / self.divisor

    @property
    def deviations(self):
        if self.center is None:
            return np.full(len(self.sizes), nan)
        a, b = self.center.as_integer_ratio()
        return np.array(
            [
                _ratio(p.numerator * b - p.denominator * a, p.denominator * b)
                if p is not None
                else nan
                for p in self.pseudo
            ]
        )

    @property
    def se(self):
        return _error(self.covariance(self))

    def write(self, data, prefix):
        data[prefix + "se"] = self.se
        data[prefix + "pseudovalues"] = np.array(list(map(number, self.pseudo)))
        data[prefix + "deviations"] = self.deviations


def jackknife(full, deleted, sizes):
    sizes = np.asarray(sizes)
    if (
        sizes.ndim != 1
        or sizes.shape != np.shape(deleted)
        or sizes.dtype.kind not in "iu"
        or np.any(sizes < 0)
    ):
        raise ValueError("Expected nonnegative deletion sizes")

    def fraction(x):
        return Fraction(x) if np.isfinite(x) else None

    summary = DeleteGroups(fraction(full), map(fraction, deleted), sizes)
    return np.array(list(map(number, summary.pseudo))), number(summary.center), summary.se


def covariance(first, second, labels, reference_labels):
    if not np.array_equal(labels, reference_labels) or len(first) != len(second):
        raise ValueError("Reestimate on common support with the same groups")
    labels = np.asarray(labels)
    sizes = np.bincount(labels[labels >= 0], minlength=len(first))
    used = sizes > 0
    x, y = np.asarray(first)[used], np.asarray(second)[used]
    if len(x) < 3 or not np.isfinite([x, y]).all():
        return nan
    a, b = components(x), components(y)
    n = int(sizes.sum())
    xy = sum(int(w) * u * v for w, u, v in zip(sizes[used], a.real, b.real, strict=True))
    sx = sum(int(w) * u for w, u in zip(sizes[used], a.real, strict=True))
    sy = sum(int(w) * v for w, v in zip(sizes[used], b.real, strict=True))
    return _ratio(n * xy - sx * sy, n * n * (len(x) - 1) * a.denominator * b.denominator)


def difference(left, right, *, independent, conditional, enhancement):
    a, first = left
    b, second = right
    result = {}
    points = []
    parts = ("",) if enhancement else ("real_", "imag_")
    for part, x, y in zip(parts, first, second, strict=True):
        prefix = "difference_" + part
        if enhancement:
            x, y = x.aligned(y)
        full = subtract(x.full, y.full)
        point = subtract(x.center, y.center) if enhancement else full
        points.append(number(point))
        if enhancement:
            result["difference_plugin"] = number(full)
            result["difference_available"] = point is not None
            result["difference_zero_denominator"] = full is None
        if conditional or independent:
            variance = x.covariance(x)
            if not conditional:
                other = y.covariance(y)
                variance = variance + other if None not in (variance, other) else None
            result[prefix + "se"] = _error(variance) if point is not None else nan
        else:
            deleted = tuple(map(subtract, x.deleted, y.deleted, strict=True))
            paired = DeleteGroups(full, deleted, x.sizes)
            paired.write(result, prefix)
            if enhancement:
                result["difference_deleted"] = np.array(list(map(number, deleted)))
    result["difference"] = points[0] if enhancement else complex(*points)
    for prefix, sample in (("difference_", a), ("reference_", b)):
        for key in ("retained", "labels", "sizes"):
            result[prefix + key] = sample[key]
    return result
