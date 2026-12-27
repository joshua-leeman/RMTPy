from fractions import Fraction
from math import isqrt, nan
from sys import float_info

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
        grouped.ratio(aa * bb * z**4, (ab * x * y) ** 2),
        _ratio(aa, divisor * x * x),
        _ratio(bb, divisor * y * y),
        _ratio(ab, divisor * z * z),
    )


def _rational_root(square):
    a, b = square.as_integer_ratio()
    p, q = isqrt(a), isqrt(b)
    if p * p == a and q * q == b:
        return Fraction(p, q)
    return None


def _root_ratio(square):
    if square is None:
        return None
    if (exact := _rational_root(square)) is not None:
        return exact
    a, b = square.as_integer_ratio()
    binary64_span = float_info.max_exp - float_info.min_exp + float_info.mant_dig
    bits = (
        binary64_span
        + 2 * float_info.mant_dig
        + max(0, (b.bit_length() - a.bit_length()) // 2)
    )
    return Fraction(isqrt((a << (2 * bits)) // b), 1 << bits)


class _Ratios(grouped.DeleteGroups):
    def __init__(self, squares, sizes, bases=()):
        self.squares = squares
        if not bases:
            anchors = {}
            for size, square in zip((0, *sizes), squares, strict=True):
                if square:
                    anchors[size] = min(square, anchors.get(size, square))
            bases = tuple(sorted(set(anchors.values())))
        self.bases = bases
        roots = [(base, _root_ratio(base)) for base in self.bases]

        def root(square):
            if not square:
                return square
            for base, value in roots:
                if square == base:
                    return value
                if (factor := _rational_root(square / base)) is not None:
                    return factor * value
            return _root_ratio(square)

        super().__init__(root(squares[0]), map(root, squares[1:]), sizes)

    def aligned(self, other):
        if self.bases == other.bases:
            return self, other
        bases = tuple(sorted(set(self.bases + other.bases)))
        return (
            _Ratios(self.squares, self.sizes, bases),
            _Ratios(other.squares, other.sizes, bases),
        )


def _summary(aa, bb, ab, *, groups):
    data = grouped.support(aa, bb, ab, groups=groups)
    labels, sizes = data["labels"], data["sizes"]
    totals = list(grouped.reductions(labels, sizes, _moments, aa, bb, ab))
    return summarize(data, totals)


def summarize(data, totals):
    """Reduce full and group-omitted moments for one ordered channel direction.

    Use √(V_aa V_bb)/V_ab with centered complex variances. The plug-in uses the
    full sample. F uses group-size-weighted pseudovalues. Bias is plug-in minus F.
    A missing or nonpositive denominator can prevent the ratio or its deletion
    analysis.

    Update and return data with the estimates and denominator diagnostics,
    together with the ratio summary for paired calculations. Use the retained
    counts per group. F needs at least three occupied groups and usable omissions.
    """
    sizes = data["sizes"]
    groups = len(sizes)
    terms = [_ratio_terms(*row) for row in totals]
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
    _, va, vb, denominator = terms[0]
    summary = _Ratios(tuple(row[0] for row in terms), sizes)
    plugin = summary.full
    omitted = np.array([row[3] for row in terms[1:]])
    omitted[sizes == 0] = nan
    summary.write(data, "")
    usable = omitted[np.isfinite(omitted)]
    minimum = min(usable, default=nan)
    data.update(
        plugin=grouped.number(plugin),
        F=grouped.number(summary.center),
        bias=grouped.number(grouped.subtract(plugin, summary.center)),
        deleted=np.array(list(map(grouped.number, summary.deleted))),
        variance_a=va,
        variance_b=vb,
        denominator=denominator,
        deleted_denominator=omitted,
        minimum_denominator=minimum,
        denominator_fractions=fractions,
        largest_fraction=float(np.nanmax(fractions)) if norm else nan,
        influential_group=int(np.nanargmin(omitted)) if usable.size else -1,
    )
    return data, (summary,)


def statistics(aa, bb, ab, *, groups=3):
    return _summary(aa, bb, ab, groups=groups)[0]


def estimate(
    run, *, directions=None, groups=3, contrast=None, reference=None, conditional=False
):
    return ordered.estimate(
        run,
        kind="enhancement",
        statistics=_summary,
        selection=run.plan.directions if directions is None else directions,
        groups=groups,
        reverse=False,
        contrast=contrast,
        reference=reference,
        conditional=conditional,
    )
