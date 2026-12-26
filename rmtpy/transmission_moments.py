from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import combinations_with_replacement
from math import isfinite

_UPPER = tuple(combinations_with_replacement(range(5), 2))


def _display(value, *, root=False):
    if value is None:
        return None
    if root:
        with localcontext(Context(prec=50)):
            value = (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if isfinite(number) and (number or not value) else None


def status(values, n, *, single=False):
    minimum = dict(estimate=2, se=3, plugin=1, plugin_se=2)
    if type(n) is not int or n < 0 or values.keys() != minimum.keys():
        raise ValueError("Invalid transmission support or fields")
    out_of_range = False
    for field, required in minimum.items():
        value = values[field]
        if value is None:
            out_of_range |= n >= required
        elif (
            n < required
            or type(value) is not float
            or not isfinite(value)
            or (field in ("se", "plugin_se") and value < 0)
        ):
            raise ValueError("Invalid transmission estimate or deletion error")
    if out_of_range:
        return "range"
    if n < 3:
        return ("no_usable_draws", "insufficient_draws", "insufficient_deletions")[n]
    lower = 0 if single else -1
    if any(not lower <= values[key] <= 1 for key in ("estimate", "plugin")):
        return "outside_unit_interval" if single else "outside_contrast_range"
    return "ok"


@dataclass(frozen=True)
class TransmissionMoments:
    count: int = 0
    totals: tuple[Fraction, ...] = (Fraction(),) * 5
    products: tuple[Fraction, ...] = (Fraction(),) * 15

    @classmethod
    def pair(cls, x, y):
        components = (float(x.real), float(x.imag), float(y.real), float(y.imag))
        if not all(map(isfinite, components)):
            raise ValueError("Nonfinite transmission amplitude")
        a, b, c, d = map(Fraction, components)
        features = (a, b, c, d, a * a + b * b - c * c - d * d)
        return cls(1, features, tuple(features[i] * features[j] for i, j in _UPPER))

    def merge(self, other):
        return TransmissionMoments(
            self.count + other.count,
            tuple(a + b for a, b in zip(self.totals, other.totals, strict=True)),
            tuple(a + b for a, b in zip(self.products, other.products, strict=True)),
        )

    def record(self):
        return [self.count, *map(str, self.totals), *map(str, self.products)]

    @classmethod
    def restore(cls, record):
        if (
            type(record) is not list
            or len(record) != 21
            or type(record[0]) is not int
            or record[0] < 0
            or any(type(x) is not str for x in record[1:])
        ):
            raise ValueError("Invalid transmission checkpoint")
        try:
            moments = cls(
                record[0],
                tuple(map(Fraction, record[1:6])),
                tuple(map(Fraction, record[6:])),
            )
        except ZeroDivisionError as exc:
            raise ValueError("Invalid transmission moment") from exc
        if moments.record() != record or not moments._consistent():
            raise ValueError("Inconsistent transmission checkpoint")
        return moments

    def _consistent(self):
        if not self.count:
            return self == TransmissionMoments()
        gram = dict(zip(_UPPER, self.products, strict=True))
        if gram[0, 0] + gram[1, 1] - gram[2, 2] - gram[3, 3] != self.totals[4]:
            return False
        centered = {
            (i, j): self.count * gram[i, j] - self.totals[i] * self.totals[j]
            for i, j in _UPPER
        }
        if self.count == 1:
            return not any(centered.values())
        return all(centered[i, i] >= 0 for i in range(5)) and all(
            centered[i, j] ** 2 <= centered[i, i] * centered[j, j] for i, j in _UPPER
        )

    def exact(self, corrected, *, single=False):
        n = self.count
        if n <= corrected:
            return None, None
        a, b, c, d, norm_difference = self.totals
        numerator = corrected * norm_difference - (a * a + b * b) + (c * c + d * d)
        point = int(single) + numerator / (n * (n - corrected))
        if n <= 1 + corrected:
            return point, None

        weights = (2 * a, 2 * b, -2 * c, -2 * d, -1 - corrected)
        total = sum(w * x for w, x in zip(weights, self.totals, strict=True))
        squares = sum(
            (1 if i == j else 2) * weights[i] * weights[j] * product
            for (i, j), product in zip(_UPPER, self.products, strict=True)
        )
        centered = squares - total**2 / n
        if centered < 0:
            raise ValueError("Negative transmission deletion variance")
        denominator = (n - 1) * (n - 1 - corrected)
        variance = (n - 1) * centered / (n * denominator**2)
        return point, variance

    def estimates(self, *, single=False):
        point, variance = self.exact(corrected=True, single=single)
        plugin, plugin_variance = self.exact(corrected=False, single=single)
        values = dict(
            estimate=_display(point),
            se=_display(variance, root=True),
            plugin=_display(plugin),
            plugin_se=_display(plugin_variance, root=True),
        )
        return values, dict(
            retained=self.count,
            sizes=[],
            status=status(values, self.count, single=single),
        )
