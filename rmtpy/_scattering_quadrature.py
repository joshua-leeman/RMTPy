"""Regularized quadratures for the VWZ and unitary scattering measures.

The source polynomials include transmission prefactors.  E denotes the physical
elastic combination (2 B + (1-T) D for GOE, B + (1-T) D for GUE).
"""

import math

import numba
import numpy as np


@numba.njit(cache=True, fastmath=False)
def _goe_point(
    p,
    scale,
    P,
    lam,
    delta,
    q,
    ls,
    us,
    jac,
    transmissions,
    groups,
    counts,
    kinds,
    first,
    second,
    values,
    compensation,
):
    rem = P - 2 * lam
    q2 = q * q
    uh, vh = rem * q2 / (1 + q2), rem / (1 + q2)
    u, v = scale * uh, scale * vh
    geometry = (
        0.5
        * ls
        * rem
        * (1 - q2)
        * jac
        / (
            (1 + q2) ** 2
            * (ls + us) ** 2
            * (lam + vh) ** 2
            * math.sqrt((1 + u) * (1 + v))
        )
    )
    log_delta = math.log(delta)
    log_product = 0.0
    for c in range(len(groups)):
        T = groups[c]
        log_product += counts[c] * (
            math.log((1 - T) + T * delta)
            - 0.5 * math.log1p(T * u)
            - 0.5 * math.log1p(T * v)
        )
    common = math.exp(log_product + log_delta)
    for k in range(len(kinds)):
        kind = kinds[k]
        if kind == 2:
            source = 2 * p if scale != 1.0 or p <= 2 else 2 * p * p
            contribution = geometry * common * source
        else:
            a, b = transmissions[first[k]], transmissions[second[k]]
            if a == 0 or b == 0:
                continue
            au, av, bu, bv = 1 + a * u, 1 + a * v, 1 + b * u, 1 + b * v
            da, db = (1 - a) + a * delta, (1 - b) + b * delta
            # Use inexpensive ratios when representable with ample exponent
            # margin; otherwise combine exponents before evaluating the term.
            safe_ratio = log_product + log_delta > -500.0
            log_da = 0.0 if safe_ratio else math.log(da)
            log_db = 0.0 if safe_ratio else math.log(db)
            if kind == 3:
                # 4*lambda*((1-lambda)+(1-T)*lambda)/(1-T*lambda)
                # equals 4*lambda. Remove exactly one compact channel factor.
                # This cancels the endpoint layer in the physical GOE elastic
                # combination, for arbitrary spectator channels as well.
                da = (1 - a) + a * delta
                h = uh / au + vh / av
                noncompact = uh * (1 + u) / (au * au) + vh * (1 + v) / (av * av)
                source = (
                    2 * da * noncompact
                    + (1 - a) * scale * (da * h * h + 4 * lam * h)
                    + 4 * lam
                )
                contribution = (
                    geometry
                    * a
                    * a
                    * source
                    * (
                        common / da
                        if safe_ratio
                        else math.exp(log_product - log_da + log_delta)
                    )
                )
            elif kind == 0:
                source = common * (
                    uh * (1 + u) / (au * bu) + vh * (1 + v) / (av * bv)
                ) + 2 * lam * (
                    common * (delta / da) / db
                    if safe_ratio
                    else math.exp(log_product - log_da - log_db + 2 * log_delta)
                )
                contribution = geometry * a * b * source
            else:
                ha, hb = uh / au + vh / av, uh / bu + vh / bv
                if safe_ratio:
                    source = scale * common * (ha + 2 * lam / da) * (hb + 2 * lam / db)
                else:
                    source = scale * (
                        common * ha * hb
                        + 2 * lam * ha * math.exp(log_product - log_db + log_delta)
                        + 2 * lam * hb * math.exp(log_product - log_da + log_delta)
                        + 4
                        * lam
                        * lam
                        * math.exp(log_product - log_da - log_db + log_delta)
                    )
                contribution = geometry * a * b * source
        # Kahan accumulation, including sums across panels.
        term = contribution - compensation[k]
        total = values[k] + term
        compensation[k] = (total - values[k]) - term
        values[k] = total


@numba.njit(cache=True, fastmath=False)
def goe_density(p, nodes, weights, transmissions, groups, counts, kinds, first, second):
    values = np.zeros(len(kinds))
    compensation = np.zeros(len(kinds))
    if len(kinds) == 0:
        return values, 0
    if p == 0:
        for k in range(len(kinds)):
            if kinds[k] == 0:
                values[k] = transmissions[first[k]] * transmissions[second[k]] / 2
            elif kinds[k] == 3:
                values[k] = transmissions[first[k]] ** 2
        return values, 0
    scale = p if p <= 2 else 1.0
    P = 1.0 if p <= 2 else p
    L = 0.5 if p <= 2 else 1.0
    A = L / 2
    alpha = math.sqrt(A / P)
    stop = 1 / alpha
    delta_L = 1 - p / 2 if p <= 2 else 0.0
    n = len(nodes)
    work = 0
    # lambda=A*z^2, q=alpha*y.  Blow up the (z,y)=(0,0) corner.
    # Factors of x^2 in the Jacobian and measure cancel analytically.
    for triangle in range(2):
        for i in range(n):
            x = nodes[i]
            for j in range(n):
                w = nodes[j]
                zr, yr = (1.0, w) if triangle == 0 else (w, 1.0)
                ls = A * zr * zr
                lam = x * x * ls
                q = alpha * x * yr
                us = (P - 2 * lam) * (alpha * yr) ** 2 / (1 + q * q)
                jac = 2 * A * alpha * zr * weights[i] * weights[j]
                _goe_point(
                    p,
                    scale,
                    P,
                    lam,
                    1 - scale * lam,
                    q,
                    ls,
                    us,
                    jac,
                    transmissions,
                    groups,
                    counts,
                    kinds,
                    first,
                    second,
                    values,
                    compensation,
                )
        work += n * n
    # Geometric angular panels keep the u~lambda scale resolved for large p.
    yedges = [0.0, 1.0]
    while yedges[-1] < stop:
        yedges.append(min(2 * yedges[-1], stop))
    for panel in range(1, len(yedges) - 1):
        lo, hi = yedges[panel], yedges[panel + 1]
        for i in range(n):
            z = nodes[i]
            lam = A * z * z
            for j in range(n):
                q = alpha * (lo + (hi - lo) * nodes[j])
                uh = (P - 2 * lam) * q * q / (1 + q * q)
                jac = 2 * A * z * alpha * (hi - lo) * weights[i] * weights[j]
                _goe_point(
                    p,
                    scale,
                    P,
                    lam,
                    1 - scale * lam,
                    q,
                    lam,
                    uh,
                    jac,
                    transmissions,
                    groups,
                    counts,
                    kinds,
                    first,
                    second,
                    values,
                    compensation,
                )
        work += n * n
    # Store distance from the compact endpoint, not a rounded lambda near one.
    dedges = [0.0, L - A]
    for k in range(len(kinds)):
        if kinds[k] == 2 or kinds[k] == 3:
            continue
        if first[k] != second[k]:
            continue
        T_source = transmissions[first[k]]
        if np.count_nonzero(transmissions == T_source) >= 2:
            continue
        for channel in (first[k],):
            T = transmissions[channel]
            if 0 < T <= 1:
                gap = ((1 - T) + T * delta_L) / (T * scale)
                if gap > 0:
                    while gap < L - A:
                        dedges.append(gap)
                        gap *= 4
    dedges = sorted(set(dedges))
    for panel in range(len(dedges) - 1):
        dlo, dhi = dedges[panel], dedges[panel + 1]
        for angular in range(len(yedges) - 1):
            lo, hi = yedges[angular], yedges[angular + 1]
            for i in range(n):
                distance = dlo + (dhi - dlo) * nodes[i]
                lam = L - distance
                delta = delta_L + scale * distance
                for j in range(n):
                    q = alpha * (lo + (hi - lo) * nodes[j])
                    uh = (P - 2 * lam) * q * q / (1 + q * q)
                    jac = (dhi - dlo) * alpha * (hi - lo) * weights[i] * weights[j]
                    _goe_point(
                        p,
                        scale,
                        P,
                        lam,
                        delta,
                        q,
                        lam,
                        uh,
                        jac,
                        transmissions,
                        groups,
                        counts,
                        kinds,
                        first,
                        second,
                        values,
                        compensation,
                    )
            work += n * n
    return values, work


def gue_density(t, nodes, weights, transmissions, groups, counts, requests):
    """Factor source denominators into the channel product before exponentiation."""
    if not requests:
        return np.empty(0), 0
    if t == 0:
        return np.array(
            [
                transmissions[i] * transmissions[j] if kind in ("B", "E") else 0.0
                for kind, i, j in requests
            ]
        ), 0
    if all(kind == "E" for kind, _, _ in requests) and sum(counts) == 1:
        T = groups[0]
        if t <= 1:
            value = T * T * (1 + t) / (1 + T * t) ** 2
        else:
            lower, upper = 1 + T * (t - 1), 1 + T * t
            value = (
                (T / lower) * (T / upper) * (2 + T * (2 - T) * (t - 1)) / lower / upper
            )
        return np.full(len(requests), value), 0
    width = min(t, 1.0)
    # Only B/D sources with an uncancelled compact denominator require this map.
    singular = []
    for kind, i, j in requests:
        if kind not in ("B", "D") or i != j:
            continue
        T = transmissions[i]
        multiplicity = int(np.count_nonzero(transmissions == T))
        if T > 0 and multiplicity == 1 and T * width < 1:
            singular.append(T)
    star = max(singular, default=0.0)
    if star:
        ell = -math.log1p(-star * width)
        v = -np.expm1(-ell * nodes) / star
        # These expressions preserve the endpoint distance even when v rounds to 1.
        delta = (1 - star * width) * np.expm1(ell * (1 - nodes)) / star + (1 - width)
        jac_log = math.log(ell / star) - ell * nodes
    else:
        v = width * nodes
        delta = (1 - width) + width * (1 - nodes)
        jac_log = np.full_like(v, math.log(width))
    u = (t - width) + (width - v)
    log_compact = {float(T): np.log((1 - T) + T * delta) for T in groups}
    log_open = {float(T): np.log1p(T * u) for T in groups}
    product = np.zeros_like(v)
    for T, count in zip(groups, counts, strict=True):
        product += count * (log_compact[float(T)] - log_open[float(T)])
    values = []
    for kind, i, j in requests:
        a, b = transmissions[i], transmissions[j]
        if kind == "Q":
            integrand = 2 * np.exp(product + jac_log)
        elif a == 0 or b == 0:
            integrand = np.zeros_like(v)
        elif kind == "E":
            # Remove one occurrence, even when several channels have equal T.
            rest = product - (log_compact[float(a)] - log_open[float(a)])
            integrand = (
                a
                * a
                / t
                * (1 + (2 - a) * u)
                * np.exp(rest - 3 * log_open[float(a)] + jac_log)
            )
        elif kind == "D":
            log_integrand = (
                product
                - log_open[float(a)]
                - log_open[float(b)]
                - log_compact[float(a)]
                - log_compact[float(b)]
                + jac_log
            )
            integrand = a * b * np.exp(log_integrand)
        else:
            noncompact = (
                (u / t)
                * ((1 + u) / t)
                * np.exp(product - log_open[float(a)] - log_open[float(b)] + jac_log)
            )
            compact = (
                (v / t)
                * (delta / t)
                * np.exp(
                    product - log_compact[float(a)] - log_compact[float(b)] + jac_log
                )
            )
            integrand = a * b * (noncompact + compact)
        values.append(float(np.dot(weights, integrand)))
    return np.asarray(values), len(nodes)
