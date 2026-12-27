import dataclasses
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import combinations_with_replacement
from math import isfinite


def _upper(size):
    return combinations_with_replacement(range(size), 2)


def scaled_components(amplitudes):
    values = tuple(float(x) for z in amplitudes for x in (z.real, z.imag))
    if not values or not all(map(isfinite, values)):
        raise ValueError("Require finite transmission amplitudes")
    ratios = [v.as_integer_ratio() for v in values]
    d = max(q for _, q in ratios)
    return d, tuple(p * (d // q) for p, q in ratios)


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


def _rational(x, scale):
    if not x:
        return "0"
    factor = min(x & -x, scale)
    if factor == scale:
        return str(x // scale)
    return f"{x // factor}/{scale // factor}"


@dataclass(frozen=True, eq=False)
class Quadratic:
    count: int
    scale: int
    totals: tuple[int, ...]
    products: tuple[int, ...]

    @classmethod
    def empty(cls, size):
        return cls(0, 1, (0,) * size, (0,) * (size * (size + 1) // 2))

    @classmethod
    def single(cls, scale, row):
        return cls(1, scale, row, tuple(row[i] * row[j] for i, j in _upper(len(row))))

    def check_single(self):
        if (
            self.count != 1
            or type(self.scale) is not int
            or self.scale <= 0
            or self.scale & (self.scale - 1)
            or self.products != type(self).single(self.scale, self.totals).products
        ):
            raise ValueError("Inconsistent single-Hamiltonian Gram products")

    def __reduce__(self):
        if self.count == 1:
            self.check_single()
            return type(self).single, (self.scale, self.totals)
        return type(self), (self.count, self.scale, self.totals, self.products)

    def merge(self, other):
        if len(self.totals) != len(other.totals):
            raise ValueError("Mismatched feature vectors")
        if not self.count:
            return other
        if not other.count:
            return self
        scale = max(self.scale, other.scale)
        a, b = scale // self.scale, scale // other.scale

        def combine(x, y, left, right):
            if left == right:
                return tuple(u + v for u, v in zip(x, y, strict=True))
            return tuple(left * u + right * v for u, v in zip(x, y, strict=True))

        return Quadratic(
            self.count + other.count,
            scale,
            combine(self.totals, other.totals, a, b),
            combine(self.products, other.products, a * a, b * b),
        )

    def __eq__(self, other):
        return isinstance(other, Quadratic) and self.record() == other.record()

    __hash__ = None

    def record(self):
        return [
            self.count,
            *(_rational(x, self.scale) for x in self.totals),
            *(_rational(x, self.scale**2) for x in self.products),
        ]

    @classmethod
    def restore(cls, record, size):
        end = 1 + size
        if (
            type(record) is not list
            or len(record) != end + size * (size + 1) // 2
            or type(record[0]) is not int
            or record[0] < 0
            or any(type(x) is not str for x in record[1:])
        ):
            raise ValueError("Invalid transmission checkpoint")
        try:
            values = [Fraction(x) for x in record[1:]]
        except ZeroDivisionError as exc:
            raise ValueError("Invalid transmission moment") from exc
        powers = [v.denominator.bit_length() - 1 for v in values]
        if any(v.denominator != 1 << k for v, k in zip(values, powers, strict=True)):
            raise ValueError("Nonbinary transmission moment")
        scale = 1 << max(max(powers[:size]), (max(powers[size:]) + 1) // 2)
        total = tuple(v.numerator * (scale // v.denominator) for v in values[:size])
        products = tuple(v.numerator * (scale**2 // v.denominator) for v in values[size:])
        moments = cls(record[0], scale, total, products)
        if moments.record() != record or not moments._consistent():
            raise ValueError("Inconsistent transmission checkpoint")
        return moments

    def _consistent(self):
        if not self.count:
            return not any(self.totals) and not any(self.products)
        size = len(self.totals)
        centered = {
            (i, j): self.count * product - self.totals[i] * self.totals[j]
            for (i, j), product in zip(_upper(size), self.products, strict=True)
        }
        if self.count == 1:
            return not any(centered.values())
        return all(centered[i, i] >= 0 for i in range(size)) and all(
            value**2 <= centered[i, i] * centered[j, j]
            for (i, j), value in centered.items()
        )

    def variance(self, weights, divisor):
        n = self.count
        if n < 2 or not divisor:
            return None
        total = sum(w * x for w, x in zip(weights, self.totals, strict=True))
        squares = sum(
            (1 if i == j else 2) * weights[i] * weights[j] * product
            for (i, j), product in zip(_upper(len(weights)), self.products, strict=True)
        )
        centered = n * squares - total**2
        if centered < 0:
            raise ValueError("Negative transmission deletion variance")
        return Fraction((n - 1) * centered, (n * divisor) ** 2)


@dataclass(frozen=True)
class TransmissionMoments:
    moments: Quadratic = dataclasses.field(default_factory=lambda: Quadratic.empty(5))
    channels: int | None = None

    @property
    def count(self):
        return self.moments.count

    @classmethod
    def empty_sum(cls, channels):
        if type(channels) is not int or channels < 1:
            raise ValueError("Specify the number of physical channels")
        return cls(Quadratic.empty(2 * channels + 1), channels)

    @classmethod
    def diagonal(cls, amplitudes):
        d, x = scaled_components(amplitudes)
        features = (*(d * v for v in x), sum(v * v for v in x))
        return cls(Quadratic.single(d * d, features), len(x) // 2)

    @classmethod
    def pair(cls, x, y):
        q, (a, b, c, d) = scaled_components((x, y))
        return cls(
            Quadratic.single(
                q * q, (a * q, b * q, c * q, d * q, a * a + b * b - c * c - d * d)
            )
        )

    def merge(self, other):
        if self.channels != other.channels:
            raise ValueError("Mismatched transmission moments")
        return TransmissionMoments(self.moments.merge(other.moments), self.channels)

    def single_record(self):
        q = self.moments
        q.check_single()
        return [self.channels, *(_rational(x, q.scale) for x in q.totals)]

    def record(self):
        return self.moments.record()

    @classmethod
    def restore(cls, record, *, channels=None):
        empty = cls() if channels is None else cls.empty_sum(channels)
        size = len(empty.moments.totals)
        data = Quadratic.restore(record, size)
        gram = dict(zip(_upper(size), data.products, strict=True))
        trace = sum(gram[i, i] for i in range(size - 1))
        if channels is None:
            trace -= 2 * (gram[2, 2] + gram[3, 3])
        if trace != data.totals[-1] * data.scale:
            raise ValueError("Inconsistent transmission trace")
        return cls(data, channels)

    def exact(self, corrected, *, single=False):
        n = self.count
        if n <= corrected:
            return None, None
        q = self.moments.scale
        *components, norm = self.moments.totals
        if self.channels is None:
            a, b, c, d = components
            signed = (a, b, -c, -d)
            background = int(single)
        else:
            signed = components
            background = self.channels
        numerator = corrected * q * norm - sum(
            x * y for x, y in zip(components, signed, strict=True)
        )
        point = background + Fraction(numerator, n * (n - corrected) * q * q)
        weights = (*(2 * x for x in signed), -(1 + corrected) * q)
        divisor = (n - 1) * (n - 1 - corrected) * q * q
        return point, self.moments.variance(weights, divisor)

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
