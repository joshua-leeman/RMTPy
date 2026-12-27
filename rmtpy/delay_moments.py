from fractions import Fraction

from .reduction import Moment
from .survival_moments import _number, _root


class Pooled:
    def __init__(self):
        self.strata = {}

    def add(self, first, second=(0, 1)):
        x, w = map(Fraction, first)
        y, v = map(Fraction, second)
        if w <= 0 or v <= 0:
            raise ValueError("Require positive retained weights")
        previous = self.strata.get((w, v), (Moment(),) * 3)
        self.strata[w, v] = tuple(
            m.merge(Moment.single(value))
            for m, value in zip(previous, (x, y, x - y), strict=True)
        )

    def record(self):
        return [
            [str(w), str(v), *[m.record() for m in moments]]
            for (w, v), moments in sorted(self.strata.items())
        ]

    @classmethod
    def restore(cls, records, count):
        self = cls()
        for w, v, *data in records:
            x, y, d = map(Moment.restore, data)
            cross = x.centered + y.centered - d.centered
            if (
                not 1 <= x.count == y.count == d.count <= count
                or x.imag
                or y.imag
                or d.imag
                or not Fraction(w) > 0
                or not Fraction(v) > 0
                or x.real - y.real != d.real
                or cross**2 > 4 * x.centered * y.centered
            ):
                raise ValueError("Invalid pooled delay moments")
            self.strata[Fraction(w), Fraction(v)] = (x, y, d)
        if self.count > count or self.record() != records:
            raise ValueError("Invalid pooled delay support")
        return self

    @property
    def count(self):
        return sum(x.count for x, _, _ in self.strata.values())

    @property
    def totals(self):
        a = b = p = q = Fraction()
        for (w, v), (x, y, _) in self.strata.items():
            a += x.real * x.count
            b += y.real * y.count
            p += w * x.count
            q += v * y.count
        return a, b, p, q

    def point(self):
        a, b, p, q = self.totals
        return a / p - b / q if p else None

    def estimate(self, *, conditional=False, fixed=False):
        a, b, p, q = self.totals
        n = self.count
        if not n:
            return Estimate(None, None, None, 0)
        point = a / p - b / q
        if n == 1:
            return Estimate(point, Fraction() if fixed else None, None, 1)
        spread = Moment()
        omissions = Moment()
        for (w, v), (x, y, d) in self.strata.items():
            cross = x.centered + y.centered - d.centered
            for delete in (False, True):
                left = p - w if delete else w
                right = q - v if delete else v
                center = (a - x.real if delete else x.real) / left
                center -= (
                    b / q if conditional else (b - y.real if delete else y.real) / right
                )
                scatter = x.centered / left**2
                if not conditional:
                    scatter += y.centered / right**2 - cross / (left * right)
                block = Moment(x.count, center, Fraction(), scatter)
                if delete:
                    omissions = omissions.merge(block)
                else:
                    spread = spread.merge(block)
        variance = Fraction() if fixed else omissions.centered * (n - 1) / n
        return Estimate(point, variance, spread.centered / (n - 1), n)


class Estimate:
    def __init__(self, point, variance, spread, count):
        self.point = point
        self.variance = variance
        self.spread = spread
        self.count = count

    def fields(self, width=1):
        scale = Fraction(width)
        return (
            _number(self.point / scale if self.point is not None else None),
            _root(self.variance / scale**2 if self.variance is not None else None),
            self.count,
        )

    def dispersion(self):
        return _root(self.spread), None, self.count


def deletion_variance(leaves):
    if len(leaves) < 2 or None in leaves:
        return None
    avg = sum(leaves) / len(leaves)
    return sum((x - avg) ** 2 for x in leaves) * (len(leaves) - 1) / len(leaves)
