from math import nan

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

    C, D = centered(n, r, s, a, b, c, d)
    P, Q = centered(n, u, v, a, b, c, -d)
    result = dict(
        mean_x=amplitude(a, b, n * x),
        mean_y=amplitude(c, d, n * y),
        sd_x_real=_root(n * aa - a * a, pair * x * x),
        sd_x_imag=_root(n * (x2 - aa) - b * b, pair * x * x),
        sd_y_real=_root(n * cc - c * c, pair * y * y),
        sd_y_imag=_root(n * (y2 - cc) - d * d, pair * y * y),
        normal=amplitude(C, D, pair * unit),
        normal_plugin=amplitude(C, D, n * n * unit),
        anomalous=amplitude(P, Q, pair * unit),
        anomalous_plugin=amplitude(P, Q, n * n * unit),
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
        intensity=_ratio(intensity, norm),
        gaussian_plugin=_ratio(plugin, divisor * norm),
        residual_plugin=_ratio(intensity * divisor - plugin, divisor * norm),
        two=nan,
        four=nan,
        gaussian=nan,
        residual=nan,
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
            two=_ratio(two, norm),
            four=_ratio(four, remaining * norm),
            gaussian=_ratio(gaussian, remaining * norm),
            residual=_ratio(remaining * intensity - gaussian, remaining * norm),
        )
    return result


def statistics(x, y, *, groups=3):
    data = grouped.support(x, y, groups=groups)
    sizes = data["sizes"]
    full, *others = (
        _estimate(n, scales, values)
        for n, scales, values in grouped.reductions(data["labels"], sizes, _moments, x, y)
    )
    data.update(full)
    for key in (
        "normal",
        "normal_plugin",
        "anomalous",
        "anomalous_plugin",
        "intensity",
        "gaussian",
        "gaussian_plugin",
        "residual",
        "residual_plugin",
    ):
        deleted = np.array([row[key] for row in others])
        deleted[sizes == 0] = nan
        if key == "normal":
            data["deleted"] = deleted
        if np.iscomplexobj(deleted):
            real, _, er = grouped.jackknife(full[key].real, deleted.real, sizes)
            imag, _, ei = grouped.jackknife(full[key].imag, deleted.imag, sizes)
            prefix = "" if key == "normal" else key + "_"
            data[prefix + "real_se"] = er
            data[prefix + "imag_se"] = ei
            data[prefix + "real_pseudovalues"] = real
            data[prefix + "imag_pseudovalues"] = imag
            data[prefix + "real_imag_covariance"] = grouped.covariance(
                real, imag, data["labels"], data["labels"]
            )
        else:
            pseudo, _, error = grouped.jackknife(full[key], deleted, sizes)
            data[key + "_se"] = error
            data[key + "_pseudovalues"] = pseudo
    data["residual_bias"] = data["residual_plugin"] - data["residual"]
    return data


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
        statistics=statistics,
        selection=run.plan.pairs if pairs is None else pairs,
        groups=groups,
        reverse=reverse,
        contrast=contrast,
        reference=reference,
        conditional=conditional,
    )
