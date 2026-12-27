from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import combinations_with_replacement
from math import isfinite


def _upper(size):
    return combinations_with_replacement(range(size), 2)


def _components(amplitudes):
    values = tuple(float(x) for z in amplitudes for x in (z.real, z.imag))
    if not values or not all(map(isfinite, values)):
        raise ValueError("Require finite transmission amplitudes")
    return tuple(map(Fraction, values))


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


def outside_sum_range(values, channels):
    return [
        key
        for key in ("estimate", "plugin")
        if type(values.get(key)) is float and not 0 <= values[key] <= channels
    ]


def status(values, n, *, single=False, channels=None):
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
    if channels is not None:
        return "outside_sum_range" if outside_sum_range(values, channels) else "ok"
    lower = 0 if single else -1
    if any(not lower <= values[key] <= 1 for key in ("estimate", "plugin")):
        return "outside_unit_interval" if single else "outside_contrast_range"
    return "ok"


@dataclass(frozen=True)
class TransmissionMoments:
    count: int = 0
    totals: tuple[Fraction, ...] = (Fraction(),) * 5
    products: tuple[Fraction, ...] = (Fraction(),) * 15
    channels: int | None = None

    @classmethod
    def empty_sum(cls, channels):
        if type(channels) is not int or channels < 1:
            raise ValueError("Specify the number of physical channels")
        size = 2 * channels + 1
        products = size * (size + 1) // 2
        return cls(0, (Fraction(),) * size, (Fraction(),) * products, channels)

    @classmethod
    def _observation(cls, features, channels=None):
        products = tuple(features[i] * features[j] for i, j in _upper(len(features)))
        return cls(1, features, products, channels)

    @classmethod
    def diagonal(cls, amplitudes):
        x = _components(amplitudes)
        norm = sum(v * v for v in x)
        return cls._observation((*x, norm), len(x) // 2)

    @classmethod
    def pair(cls, x, y):
        a, b, c, d = _components((x, y))
        return cls._observation((a, b, c, d, a * a + b * b - c * c - d * d))

    def merge(self, other):
        if self.channels != other.channels:
            raise ValueError("Mismatched transmission moments")
        return TransmissionMoments(
            self.count + other.count,
            tuple(a + b for a, b in zip(self.totals, other.totals, strict=True)),
            tuple(a + b for a, b in zip(self.products, other.products, strict=True)),
            self.channels,
        )

    def record(self):
        return [self.count, *map(str, self.totals), *map(str, self.products)]

    @classmethod
    def restore(cls, record, *, channels=None):
        empty = cls() if channels is None else cls.empty_sum(channels)
        end = 1 + len(empty.totals)
        if (
            type(record) is not list
            or len(record) != end + len(empty.products)
            or type(record[0]) is not int
            or record[0] < 0
            or any(type(x) is not str for x in record[1:])
        ):
            raise ValueError("Invalid transmission checkpoint")
        try:
            moments = cls(
                record[0],
                tuple(map(Fraction, record[1:end])),
                tuple(map(Fraction, record[end:])),
                channels,
            )
        except ZeroDivisionError as exc:
            raise ValueError("Invalid transmission moment") from exc
        if moments.record() != record or not moments._consistent():
            raise ValueError("Inconsistent transmission checkpoint")
        return moments

    def _consistent(self):
        if not self.count:
            return not any(self.totals) and not any(self.products)
        size = len(self.totals)
        gram = dict(zip(_upper(size), self.products, strict=True))
        trace = sum(gram[i, i] for i in range(size - 1))
        if self.channels is None:
            trace -= 2 * (gram[2, 2] + gram[3, 3])
        if trace != self.totals[-1]:
            return False
        centered = {
            (i, j): self.count * gram[i, j] - self.totals[i] * self.totals[j]
            for i, j in gram
        }
        if self.count == 1:
            return not any(centered.values())
        return all(centered[i, i] >= 0 for i in range(size)) and all(
            centered[i, j] ** 2 <= centered[i, i] * centered[j, j] for i, j in gram
        )

    def exact(self, corrected, *, single=False):
        n = self.count
        if n <= corrected:
            return None, None
        if self.channels is not None:
            components = self.totals[:-1]
            numerator = corrected * self.totals[-1] - sum(x * x for x in components)
            background = self.channels
            weights = (*(2 * x for x in components), -1 - corrected)
        else:
            a, b, c, d, norm_difference = self.totals
            numerator = corrected * norm_difference - (a * a + b * b) + (c * c + d * d)
            background = int(single)
            weights = (2 * a, 2 * b, -2 * c, -2 * d, -1 - corrected)
        point = background + numerator / (n * (n - corrected))
        if n <= 1 + corrected:
            return point, None

        total = sum(w * x for w, x in zip(weights, self.totals, strict=True))
        squares = sum(
            (1 if i == j else 2) * weights[i] * weights[j] * product
            for (i, j), product in zip(_upper(len(weights)), self.products, strict=True)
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
            status=status(values, self.count, single=single, channels=self.channels),
        )
