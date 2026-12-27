import numpy as np

from ..inference import grouped, ordered
from ..inference.connected import _ratio, _root, centered, ordered_products


def _moments(a, b, c, d):
    x2, y2 = a * a + b * b, c * c + d * d
    return (
        a,
        b,
        c,
        d,
        *ordered_products(a, b, c, d),
        *ordered_products(a, b, c, -d),
        x2,
        y2,
        x2 * y2,
        a * y2,
        b * y2,
        c * x2,
        d * x2,
        a * a,
        c * c,
    )


def _estimate(n, scales, moments):
    x, y = scales
    a, b, c, d, r, s, u, v, x2, y2, joint, ay2, by2, cx2, dx2, aa, cc = moments
    pair = n * (n - 1)
    unit = x * y

    def amplitude(p, q, denom):
        return complex(_ratio(p, denom), _ratio(q, denom))

    def pair_value(p, q, denom):
        return grouped.ratio(p, denom), grouped.ratio(q, denom)

    C, D = centered(n, r, s, a, b, c, d)
    P, Q = centered(n, u, v, a, b, c, -d)
    result = dict(
        mean_x=amplitude(a, b, n * x),
        mean_y=amplitude(c, d, n * y),
        sd_x_real=_root(n * aa - a * a, pair * x * x),
        sd_x_imag=_root(n * (x2 - aa) - b * b, pair * x * x),
        sd_y_real=_root(n * cc - c * c, pair * y * y),
        sd_y_imag=_root(n * (y2 - cc) - d * d, pair * y * y),
        normal=pair_value(C, D, pair * unit),
        normal_plugin=pair_value(C, D, n * n * unit),
        anomalous=pair_value(P, Q, pair * unit),
        anomalous_plugin=pair_value(P, Q, n * n * unit),
    )
    intensity = n * joint - x2 * y2
    cr, ci = ordered_products(a, b, c, d)
    pr, pi = ordered_products(a, b, c, -d)
    plugin = n * (C * C + D * D + P * P + Q * Q) + 2 * (n - 1) * (
        cr * C + ci * D + pr * P + pi * Q
    )
    norm = pair * unit**2
    divisor = n * pair
    result.update(
        intensity=grouped.ratio(intensity, norm),
        gaussian_plugin=grouped.ratio(plugin, divisor * norm),
        residual_plugin=grouped.ratio(intensity * divisor - plugin, divisor * norm),
        two=None,
        four=None,
        gaussian=None,
        residual=None,
    )
    if n >= 4:
        two = r * r + s * s + u * u + v * v - 2 * joint
        shared = (
            (cr * r + ci * s + pr * u + pi * v) // 2
            - (a * ay2 + b * by2 + c * cx2 + d * dx2)
            + joint
        )
        four = (a * a + b * b - x2) * (c * c + d * d - y2) - 4 * shared + two
        remaining = (n - 2) * (n - 3)
        gaussian = remaining * two - 2 * four
        result.update(
            two=grouped.ratio(two, norm),
            four=grouped.ratio(four, remaining * norm),
            gaussian=grouped.ratio(gaussian, remaining * norm),
            residual=grouped.ratio(remaining * intensity - gaussian, remaining * norm),
        )
    return result


def _summary(x, y, *, groups):
    data = grouped.support(x, y, groups=groups)
    totals = grouped.reductions(data["labels"], data["sizes"], _moments, x, y)
    return summarize(data, totals)


def summarize(data, totals):
    sizes = data["sizes"]
    full, *others = (_estimate(*row) for row in totals)
    for key in ("normal", "normal_plugin", "anomalous", "anomalous_plugin"):
        real, imag = (
            grouped.DeleteGroups(point, (row[key][i] for row in others), sizes)
            for i, point in enumerate(full[key])
        )
        prefix = "" if key == "normal" else key + "_"
        data[key] = complex(grouped.number(real.full), grouped.number(imag.full))
        real.write(data, prefix + "real_")
        imag.write(data, prefix + "imag_")
        data[prefix + "real_imag_covariance"] = grouped.number(real.covariance(imag))
        if key == "normal":
            normal = real, imag
            data["deleted"] = np.array(
                [
                    complex(grouped.number(a), grouped.number(b))
                    for a, b in zip(real.deleted, imag.deleted, strict=True)
                ]
            )
    for key in (
        "intensity",
        "gaussian",
        "gaussian_plugin",
        "residual",
        "residual_plugin",
    ):
        summary = grouped.DeleteGroups(full[key], (row[key] for row in others), sizes)
        summary.write(data, key + "_")
        data[key] = grouped.number(full[key])
    for key in ("mean_x", "mean_y", "sd_x_real", "sd_x_imag", "sd_y_real", "sd_y_imag"):
        data[key] = full[key]
    for key in ("two", "four"):
        data[key] = grouped.number(full[key])
    data["residual_bias"] = grouped.number(
        grouped.subtract(full["residual_plugin"], full["residual"])
    )
    return data, normal


def statistics(x, y, *, groups=3):
    return _summary(x, y, groups=groups)[0]


def estimate(
    run,
    *,
    pairs=None,
    groups=3,
    reverse=False,
    contrast=None,
    reference=None,
    conditional=False,
):
    if type(reverse) is not bool:
        raise ValueError("Specify a boolean endpoint reversal")
    return ordered.estimate(
        run,
        kind="correlations",
        statistics=_summary,
        selection=run.plan.pairs if pairs is None else pairs,
        groups=groups,
        reverse=reverse,
        contrast=contrast,
        reference=reference,
        conditional=conditional,
    )
