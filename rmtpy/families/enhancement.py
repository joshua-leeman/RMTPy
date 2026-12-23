from math import nan

import numpy as np

from ..inference import grouped, ordered
from ..inference.connected import _ratio, _root


def ratio(aa, bb, ab):
    variances = np.broadcast_arrays(aa, bb, ab)
    if any(x.dtype.kind not in "fiu" for x in variances):
        raise ValueError("Expected real variances")
    result = np.full(variances[0].shape, nan)
    for idx in np.ndindex(result.shape):
        x, y, z = (float(v[idx]) for v in variances)
        if x >= 0 and y >= 0 and z > 0 and np.isfinite([x, y, z]).all():
            a, p = x.as_integer_ratio()
            b, q = y.as_integer_ratio()
            c, r = z.as_integer_ratio()
            result[idx] = _root(a * b * r * r, p * q * c * c)
    return result


def _moments(a, b, c, d, e, f):
    return a, b, a * a + b * b, c, d, c * c + d * d, e, f, e * e + f * f


def _ratio_terms(n, scales, moments):
    a, b, x2, c, d, y2, e, f, z2 = moments
    x, y, z = scales
    aa, bb, ab = n * x2 - a * a - b * b, n * y2 - c * c - d * d, n * z2 - e * e - f * f
    divisor = n * (n - 1)
    return (
        _root(aa * bb * z**4, (ab * x * y) ** 2),
        _ratio(aa, divisor * x * x),
        _ratio(bb, divisor * y * y),
        _ratio(ab, divisor * z * z),
    )


def statistics(aa, bb, ab, *, groups=3):
    data = grouped.support(aa, bb, ab, groups=groups)
    labels, sizes = data["labels"], data["sizes"]
    totals = list(grouped.reductions(labels, sizes, _moments, aa, bb, ab))
    terms = np.array([_ratio_terms(*row) for row in totals])
    n, _, moments = totals[0]
    x, y, square = moments[-3:]
    norm = n * (n * square - x * x - y * y)
    fractions = np.full(groups, nan)
    if norm:
        for i, (remaining, _, row) in enumerate(totals[1:]):
            if remaining == n:
                continue
            u, v, trace = row[-3:]
            power = (
                n * n * (square - trace)
                - 2 * n * (x * (x - u) + y * (y - v))
                + (n - remaining) * (x * x + y * y)
            )
            fractions[i] = _ratio(power, norm)
    plugin, va, vb, denominator = terms[0]
    terms[1:][sizes == 0] = nan
    deleted = terms[1:, 0]
    omitted = terms[1:, 3]
    pseudo, corrected, se = grouped.jackknife(plugin, deleted, sizes)
    usable = omitted[np.isfinite(omitted)]
    minimum = min(usable, default=nan)
    data.update(
        plugin=plugin,
        F=corrected,
        se=se,
        bias=plugin - corrected,
        deleted=deleted,
        pseudovalues=pseudo,
        variance_a=va,
        variance_b=vb,
        denominator=denominator,
        deleted_denominator=omitted,
        minimum_denominator=minimum,
        denominator_fractions=fractions,
        largest_fraction=float(np.nanmax(fractions)) if norm else nan,
        influential_group=int(np.nanargmin(omitted)) if usable.size else -1,
    )
    return data


def estimate(
    run, *, directions=None, groups=3, contrast=None, reference=None, conditional=False
):
    return ordered.estimate(
        run,
        kind="enhancement",
        statistics=statistics,
        selection=run.plan.directions if directions is None else directions,
        groups=groups,
        reverse=False,
        contrast=contrast,
        reference=reference,
        conditional=conditional,
    )
