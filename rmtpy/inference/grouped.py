from fractions import Fraction
from math import fsum, hypot, nan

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


def _wide_jackknife(full, values, counts):
    n = sum(map(int, counts))
    points = []
    for size, x in zip(counts, values, strict=True):
        points.append(
            Fraction(full)
            + Fraction(n - int(size), int(size)) * (Fraction(full) - Fraction(x))
        )
    mean = sum(int(m) * p for m, p in zip(counts, points, strict=True)) / n
    variance = sum(
        int(m) * (p - mean) ** 2 for m, p in zip(counts, points, strict=True)
    ) / (n * (len(counts) - 1))
    return _ratio(mean.numerator, mean.denominator), _root(
        variance.numerator, variance.denominator
    )


def jackknife(full, deleted, sizes):
    sizes = np.asarray(sizes)
    if (
        sizes.ndim != 1
        or sizes.shape != np.shape(deleted)
        or sizes.dtype.kind not in "iu"
        or np.any(sizes < 0)
    ):
        raise ValueError("Expected nonnegative deletion sizes")
    valid = sizes > 0
    n = int(sizes.sum())
    weights = sizes[valid] / n
    values = np.asarray(deleted)[valid]
    pseudo = np.full(len(sizes), nan)
    with np.errstate(all="ignore"):
        pseudo[valid] = full + (1 - weights) / weights * (full - values)
    pseudo[~np.isfinite(pseudo)] = nan
    if len(weights) < 3 or not np.isfinite(full) or not np.isfinite(values).all():
        return pseudo, nan, nan
    selected = pseudo[valid]
    if not np.isfinite(selected).all():
        return pseudo, *_wide_jackknife(full, values, sizes[valid])
    scale = max(abs(selected))
    if not scale:
        return pseudo, 0.0, 0.0
    if scale > np.finfo(float).max / 4 or scale < np.finfo(float).tiny:
        return pseudo, *_wide_jackknife(full, values, sizes[valid])
    mean = fsum(selected * weights)
    displacement = selected - selected[0]
    centered = displacement - fsum(displacement * weights)
    error = hypot(*(centered * np.sqrt(weights / (len(weights) - 1))))
    return pseudo, mean, error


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


def difference(a, b, *, independent, conditional, enhancement):
    name = "F" if enhancement else "normal"
    x, y = a[name], b[name]
    result = dict(difference=x - y)
    if enhancement:
        result["difference_plugin"] = a["plugin"] - b["plugin"]
    for part in ("",) if enhancement else ("real", "imag"):
        key = f"{part}_se" if part else "se"
        delta = "difference_" + key
        if conditional or independent:
            se = a[key] if conditional else hypot(a[key], b[key])
            result[delta] = se if np.isfinite(x - y) else nan
        else:
            if enhancement:
                point, deleted = result["difference_plugin"], a["deleted"] - b["deleted"]
            else:
                point = getattr(x - y, part)
                deleted = getattr(a["deleted"] - b["deleted"], part)
            pseudo, center, error = jackknife(point, deleted, a["sizes"])
            result[delta] = error
            if enhancement:
                result.update(
                    difference=center,
                    difference_deleted=deleted,
                    difference_pseudovalues=pseudo,
                )
            else:
                result[f"difference_{part}_pseudovalues"] = pseudo
    for prefix, sample in (("difference_", a), ("reference_", b)):
        for key in ("retained", "labels", "sizes"):
            result[prefix + key] = sample[key]
    return result
