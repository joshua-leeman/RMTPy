from dataclasses import dataclass
from fractions import Fraction
from math import gcd, hypot, ldexp, nan, sqrt

import numpy as np


def _ratio(numerator, denominator):
    if not denominator:
        return nan
    try:
        value = numerator / denominator
    except OverflowError:
        return nan
    return nan if numerator and not value else value


def _root(numerator, denominator):
    if not denominator:
        return nan
    if not numerator:
        return 0.0
    exponent = (numerator.bit_length() - denominator.bit_length()) // 2
    scaled = (numerator << max(0, -2 * exponent)) / (denominator << max(0, 2 * exponent))
    try:
        return ldexp(sqrt(scaled), exponent) or nan
    except OverflowError:
        return nan


@dataclass(frozen=True)
class Statistic:
    numerator: int
    denominator: int
    deletions: tuple[int, ...]
    deletion_denominator: int

    @property
    def value(self):
        return _ratio(self.numerator, self.denominator)

    def error(self, *, spread=False):
        n = len(self.deletions)
        if n < 2 or not self.deletion_denominator:
            return nan
        centered = n * sum(x * x for x in self.deletions) - sum(self.deletions) ** 2
        variance = (n - 1) * centered
        return _root(
            variance * (n if spread else 1), (n * self.deletion_denominator) ** 2
        )

    def combine(self, other, sign=1):
        if not self.denominator or not other.denominator:
            return Statistic(0, 0, (), 0)
        common = gcd(self.denominator, other.denominator)
        a, b = other.denominator // common, sign * (self.denominator // common)
        if a * self.deletion_denominator != abs(b) * other.deletion_denominator:
            raise ValueError("Incompatible deletion denominators")
        return Statistic(
            a * self.numerator + b * other.numerator,
            a * self.denominator,
            tuple(
                a * x + b * y
                for x, y in zip(self.deletions, other.deletions, strict=True)
            ),
            a * self.deletion_denominator,
        )

    def compare(self, other=None, *, independent=False, conditional=False):
        if other is None:
            return self.value, self.error()
        if not self.denominator or not other.denominator:
            return nan, nan
        value = Fraction(self.numerator, self.denominator) - Fraction(
            other.numerator, other.denominator
        )
        if conditional:
            error = self.error()
        elif independent:
            error = hypot(self.error(), other.error())
        else:
            error = self.combine(other, -1).error()
        return _ratio(value.numerator, value.denominator), error


def sample(values, valid=None):
    vector = np.asarray(values)
    if vector.ndim != 1 or vector.dtype.kind not in "fciu":
        raise ValueError("Expected a numerical amplitude vector")
    if valid is not None:
        mask = np.asarray(valid)
        if mask.shape != vector.shape or mask.dtype != bool:
            raise ValueError("Require one validity flag per draw")
        vector = vector[mask]
    if not np.isfinite(vector).all():
        raise ValueError("Nonfinite retained amplitude")
    return vector.astype(complex, copy=False)


@dataclass(frozen=True)
class Components:
    real: tuple[int, ...]
    imag: tuple[int, ...]
    denominator: int

    def means(self):
        n = len(self.real)
        for values in (self.real, self.imag):
            total = sum(values)
            yield Statistic(
                total,
                n * self.denominator,
                tuple(total - x for x in values),
                (n - 1) * self.denominator,
            )


def components(values):
    real = [float(x).as_integer_ratio() for x in values.real]
    imag = [float(x).as_integer_ratio() for x in values.imag]
    denominator = max((d for _, d in real + imag), default=1)
    return Components(
        tuple(x * (denominator // d) for x, d in real),
        tuple(y * (denominator // d) for y, d in imag),
        denominator,
    )


def estimates(numerators, n, denominator):
    point, *omissions = numerators
    for correction in (1, 0):
        yield Statistic(
            point,
            n * (n - correction) * denominator,
            tuple(omissions),
            (n - 1) * (n - 1 - correction) * denominator,
        )


def ordered_products(a, b, c, d):
    return a * c + b * d, b * c - a * d


def centered(n, real, imag, a, b, c, d):
    p, q = ordered_products(a, b, c, d)
    return n * real - p, n * imag - q


def connected(x, y):
    n = len(x.real)
    draws = tuple(zip(x.real, x.imag, y.real, y.imag, strict=True))
    products = [ordered_products(*row) for row in draws]
    real, imag = sum(p for p, _ in products), sum(q for _, q in products)
    a, b, c, d = sum(x.real), sum(x.imag), sum(y.real), sum(y.imag)
    p, q = centered(n, real, imag, a, b, c, d)
    real_part, imag_part = [p], [q]
    for (u, v, w, z), (r, s) in zip(draws, products, strict=True):
        p, q = centered(n - 1, real - r, imag - s, a - u, b - v, c - w, d - z)
        real_part.append(p)
        imag_part.append(q)
    denominator = x.denominator * y.denominator
    return tuple(
        zip(
            estimates(real_part, n, denominator),
            estimates(imag_part, n, denominator),
            strict=True,
        )
    )


def covariance(x, y, *, valid=None):
    left, right = sample(x, valid), sample(y, valid)
    if len(left) != len(right):
        raise ValueError("Expected aligned draw vectors")
    statistics = connected(components(left), components(right))
    return (
        np.array([complex(re.value, im.value) for re, im in statistics]),
        np.array([(re.error(), im.error()) for re, im in statistics]),
    )
