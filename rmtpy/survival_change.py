from dataclasses import dataclass
from fractions import Fraction

from .survival_moments import _MINIMUM, _number, _root, populations, status


def _differences(count, seed_a, other_a, seed_b, other_b):
    return (
        seed_b - seed_a,
        count - other_b - seed_a,
        seed_b + other_a - count,
        other_a - other_b,
    )


@dataclass(frozen=True)
class ChangeMoments:
    count: int = 0
    seed_a: Fraction = Fraction()
    other_a: Fraction = Fraction()
    seed_b: Fraction = Fraction()
    other_b: Fraction = Fraction()
    direct_direct: Fraction = Fraction()
    direct_complement: Fraction = Fraction()
    complement_direct: Fraction = Fraction()
    complement_complement: Fraction = Fraction()

    @classmethod
    def observation(cls, a, b, initial):
        if a is None or b is None:
            return cls()
        if len(a) != len(b):
            raise ValueError("Require a common basis at both times")
        sums = (*populations(a, initial), *populations(b, initial))
        return cls(1, *sums, *(d * d for d in _differences(1, *sums)))

    def _sums(self):
        return self.seed_a, self.other_a, self.seed_b, self.other_b

    def squares(self):
        return (
            self.direct_direct,
            self.direct_complement,
            self.complement_direct,
            self.complement_complement,
        )

    def merge(self, other):
        return ChangeMoments(
            self.count + other.count,
            *(a + b for a, b in zip(self._sums(), other._sums(), strict=True)),
            *(a + b for a, b in zip(self.squares(), other.squares(), strict=True)),
        )

    def record(self):
        return [self.count, *map(str, self._sums()), *map(str, self.squares())]

    @classmethod
    def restore(cls, record):
        if (
            type(record) is not list
            or len(record) != 9
            or type(record[0]) is not int
            or record[0] < 0
            or any(
                type(x) is not str or not x.replace("/", "").isdigit() for x in record[1:]
            )
        ):
            raise ValueError("Invalid paired survival checkpoint")
        try:
            moments = cls(record[0], *map(Fraction, record[1:]))
        except ZeroDivisionError as error:
            raise ValueError("Invalid paired survival moment") from error
        if moments.record() != record or not moments._consistent():
            raise ValueError("Inconsistent paired survival checkpoint")
        return moments

    def _consistent(self):
        n = self.count
        if not n:
            return self == ChangeMoments()
        if any(_MINIMUM.denominator % p.denominator for p in self._sums()):
            return False
        p, q, r, s = self._sums()
        upper_bounds = (
            p**2 + r**2,
            n - 2 * (p + s) + (p + s) ** 2,
            n - 2 * (q + r) + (q + r) ** 2,
            q**2 + s**2,
        )
        for total, squares, upper in zip(
            _differences(n, p, q, r, s), self.squares(), upper_bounds, strict=True
        ):
            if (
                _MINIMUM.denominator**2 % squares.denominator
                or not total**2 <= n * squares <= n * upper
                or (n == 1 and squares != total**2)
            ):
                return False
        return True

    def exact(self, contrast):
        if (
            type(contrast) not in (tuple, list)
            or any(type(index) is not int for index in contrast)
            or tuple(contrast) not in ((1, 0), (0, 1))
        ):
            raise ValueError("Specify two distinct survival positions")
        n = self.count
        if not n:
            return None, None, ("unavailable", "unavailable")
        high_a, high_b = 2 * self.seed_a > n, 2 * self.seed_b > n
        coordinates = tuple(
            "complement" if high else "direct" for high in (high_a, high_b)
        )
        branch = 2 * high_a + high_b
        total = _differences(n, *self._sums())[branch]
        point = (total if contrast[0] == 1 else -total) / n
        variance = None
        if n > 1:
            squares = self.squares()[branch]
            variance = (n * squares - total**2) / (n * n * (n - 1))
        return point, variance, coordinates

    def estimates(self, contrast):
        point, variance, _ = self.exact(contrast)
        values = dict(estimate=_number(point), se=_root(variance))
        return values, dict(
            retained=self.count, sizes=[], status=status(values, self.count, signed=True)
        )
