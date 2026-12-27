from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt, ulp
from sys import float_info

_MINIMUM = Fraction(ulp(0.0))


def _number(value):
    if value is None:
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if number or not value else None


def _root(variance):
    if not variance:
        return _number(variance)
    units = isqrt(variance // _MINIMUM**2)
    shift = max(0, units.bit_length() - float_info.mant_dig)
    step = _MINIMUM * (1 << shift)
    significand = units >> shift
    midpoint_squared = ((significand + Fraction(1, 2)) * step) ** 2
    if variance > midpoint_squared or (variance == midpoint_squared and significand % 2):
        significand += 1
    return _number(significand * step) if significand else None


def status(values, n, *, signed=False):
    if type(n) is not int or n < 0 or values.keys() != {"estimate", "se"}:
        raise ValueError("Invalid survival support or fields")
    missing = False
    for field, required in (("estimate", 1), ("se", 2)):
        value = values[field]
        if value is None:
            missing |= n >= required
        elif (
            n < required
            or type(value) is not float
            or not isfinite(value)
            or (value < 0 and (field == "se" or not signed))
        ):
            raise ValueError("Invalid survival estimate or deletion error")
    if missing:
        return "range"
    return ("no_support", "one_observation")[n] if n < 2 else "ok"


def populations(vector, initial):
    if type(initial) is not int or not 0 <= initial < len(vector):
        raise ValueError("Invalid survival basis index")
    p = q = Fraction()
    for j, component in enumerate(vector):
        probability = float(component)
        if not isfinite(probability) or probability < 0:
            raise ValueError("Require finite nonnegative populations")
        if j == initial:
            p = Fraction(probability)
        else:
            q += Fraction(probability)
    return p, q


@dataclass(frozen=True)
class SurvivalMoments:
    count: int = 0
    seed: Fraction = Fraction()
    seed_squares: Fraction = Fraction()
    other: Fraction = Fraction()
    other_squares: Fraction = Fraction()

    @classmethod
    def observation(cls, vector, initial):
        p, q = populations(vector, initial)
        return cls(1, p, p * p, q, q * q)

    def merge(self, other):
        return SurvivalMoments(
            self.count + other.count,
            self.seed + other.seed,
            self.seed_squares + other.seed_squares,
            self.other + other.other,
            self.other_squares + other.other_squares,
        )

    def record(self):
        return [
            self.count,
            str(self.seed),
            str(self.seed_squares),
            str(self.other),
            str(self.other_squares),
        ]

    @classmethod
    def restore(cls, record):
        if (
            type(record) is not list
            or len(record) != 5
            or type(record[0]) is not int
            or record[0] < 0
            or any(
                type(x) is not str or not x.replace("/", "").isdigit() for x in record[1:]
            )
        ):
            raise ValueError("Invalid survival checkpoint")
        try:
            moments = cls(record[0], *map(Fraction, record[1:]))
        except ZeroDivisionError as error:
            raise ValueError("Invalid survival moment") from error
        if moments.record() != record or not moments._consistent():
            raise ValueError("Inconsistent survival checkpoint")
        return moments

    def _consistent(self):
        for total, squares in (
            (self.seed, self.seed_squares),
            (self.other, self.other_squares),
        ):
            if (
                _MINIMUM.denominator % total.denominator
                or _MINIMUM.denominator**2 % squares.denominator
                or not squares <= total**2 <= self.count * squares
            ):
                return False
        return True

    def exact(self):
        n = self.count
        if not n:
            return None, None, "unavailable"
        point = self.seed / n
        if 2 * self.seed > n:
            total, squares, coordinate = self.other, self.other_squares, "complement"
        else:
            total, squares, coordinate = self.seed, self.seed_squares, "direct"
        variance = None
        if n > 1:
            variance = (n * squares - total**2) / (n * n * (n - 1))
        return point, variance, coordinate

    def estimates(self):
        point, variance, _ = self.exact()
        values = dict(estimate=_number(point), se=_root(variance))
        return values, dict(
            retained=self.count, sizes=[], status=status(values, self.count)
        )

    def spread(self):
        _, variance, _ = self.exact()
        return _root(self.count * variance) if variance is not None else None
