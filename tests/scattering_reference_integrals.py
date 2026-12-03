"""Independent reference integrals; deliberately do not call production kernels."""

import math
from decimal import Decimal, localcontext

import numpy as np
from scipy.integrate import quad


def goe_original_density(p, transmissions, kind, i, j, *, tolerance=2e-12):
    """VWZ (2.6)--(2.8), v=p-2*lambda-u, u=(p-2*lambda)*x^2/2.

    Symmetry reduces u<=v with prefactor 1/4. The square substitution removes
    the inverse sqrt(u) endpoint. Adaptive nested integration handles the
    remaining corner, independently of the production rational/Duffy panels.
    """
    a, b = transmissions[i], transmissions[j]
    if p == 0:
        return a * b / 2 if kind == "B" else 0.0
    L = min(p / 2, 1.0)

    def compact(lam):
        rem = p - 2 * lam

        def inner(x):
            u = rem * x * x / 2
            v = rem - u
            measure = (
                math.sqrt(2)
                / 4
                * lam
                * (1 - lam)
                * (v - u)
                / (
                    (lam + u) ** 2
                    * (lam + v) ** 2
                    * math.sqrt((1 + u) * (1 + v) * (1 - x * x / 2))
                )
            )
            product = math.prod(
                (1 - T * lam) / math.sqrt((1 + T * u) * (1 + T * v))
                for T in transmissions
            )
            if kind == "B":
                source = (
                    a
                    * b
                    * (
                        u * (1 + u) / ((1 + a * u) * (1 + b * u))
                        + v * (1 + v) / ((1 + a * v) * (1 + b * v))
                        + 2 * lam * (1 - lam) / ((1 - a * lam) * (1 - b * lam))
                    )
                )
            else:
                source = (
                    a
                    * b
                    * (u / (1 + a * u) + v / (1 + a * v) + 2 * lam / (1 - a * lam))
                    * (u / (1 + b * u) + v / (1 + b * v) + 2 * lam / (1 - b * lam))
                )
            return measure * product * source

        return quad(inner, 0, 1, epsabs=tolerance / 20, epsrel=tolerance / 20, limit=300)[
            0
        ]

    edges = [0.0, L]
    for T in transmissions:
        if T and T < 1:
            gap = (1 - T) / T
            while gap < L / 2:
                if 0 < 1 - gap < L:
                    edges.append(1 - gap)
                gap *= 10
    edges = sorted(set(edges))
    return sum(
        quad(compact, lo, hi, epsabs=tolerance / len(edges), epsrel=tolerance, limit=300)[
            0
        ]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )


def gue_single_d(t, transmission):
    """Exact antiderivative of T^2/[x^3(x-T*t)], evaluated at high precision."""
    if t == 0 or transmission == 0:
        return 0.0
    with localcontext() as context:
        context.prec = 75
        T, time = Decimal(float(transmission)), Decimal(float(t))
        b = T * time
        lo = 1 + T * (time - min(time, Decimal(1)))
        hi = 1 + T * time

        def primitive(x):
            return ((x - b).ln() - x.ln()) / b**3 + 1 / (b * b * x) + 1 / (2 * b * x * x)

        return float(T * (primitive(hi) - primitive(lo)))


def gue_single_physical_density(t, T):
    """Fyodorov Eq. (19), integrated in the original compact variable."""
    if t == 0:
        return T * T
    return (
        T
        * T
        / t
        * quad(
            lambda v: (1 + (2 - T) * (t - v)) / (1 + T * (t - v)) ** 3,
            0,
            min(t, 1.0),
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]
    )


def gue_single_transform(epsilon, T, absorption=0.0):
    def density(t):
        return gue_single_physical_density(t, T) * math.exp(-absorption * t)

    if epsilon == 0:
        scale = 1 / max(T, absorption)
        return complex(
            quad(density, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]
            + quad(
                lambda x: scale * density(1 + scale * x),
                0,
                np.inf,
                epsabs=1e-12,
                epsrel=1e-12,
            )[0]
        )
    parts = []
    for weight in ("cos", "sin"):
        options = dict(
            weight=weight,
            wvar=2 * np.pi * abs(epsilon),
            epsabs=1e-12,
            epsrel=1e-12,
            limit=300,
        )
        parts.append(
            quad(density, 0, 1, **options)[0]
            + quad(density, 1, np.inf, limlst=200, **options)[0]
        )
    return complex(parts[0], -math.copysign(1.0, epsilon) * parts[1])
