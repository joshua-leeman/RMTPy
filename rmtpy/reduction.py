from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .families import delays, enhancement, transmission
from .inference import grouped
from .records import TransmissionPlan
from .spectral_power import OrdinaryPower
from .survival import Survival, SurvivalChange
from .transmission_moments import TransmissionMoments


@dataclass(frozen=True)
class Moment:
    count: int = 0
    real: Fraction = Fraction()
    imag: Fraction = Fraction()
    centered: Fraction = Fraction()

    @classmethod
    def single(cls, value):
        return cls(1, Fraction(value.real), Fraction(value.imag))

    def merge(self, other):
        if not self.count:
            return other
        if not other.count:
            return self
        count = self.count + other.count
        weight = Fraction(other.count, count)
        dx, dy = other.real - self.real, other.imag - self.imag
        between = self.count * weight * (dx * dx + dy * dy)
        return Moment(
            count,
            self.real + weight * dx,
            self.imag + weight * dy,
            self.centered + other.centered + between,
        )

    def record(self):
        return [self.count, str(self.real), str(self.imag), str(self.centered)]

    @classmethod
    def restore(cls, record):
        count, x, y, centered = record
        moment = cls(count, Fraction(x), Fraction(y), Fraction(centered))
        if (
            type(count) is not int
            or count < 0
            or moment.centered < 0
            or (count < 2 and moment.centered)
            or (not count and moment != cls())
            or moment.record() != record
        ):
            raise ValueError("Invalid centered moment")
        return moment


def label(index, groups):
    return (index - 1) % groups


def observation(plan, selection, row):
    if plan.experiment == "spectra":
        if not row.valid:
            return (), (row.reason,)
        return (OrdinaryPower.observe(row, plan, selection),), ()

    if plan.experiment == "states":
        if not row.valid:
            return (), (row.reason,)
        if selection == "delta_survival":
            return (SurvivalChange.observe(row, plan),), ()
        return (Survival.observe(row, plan),), ()

    if isinstance(plan, TransmissionPlan):
        reasons = tuple(transmission.REASONS[int(code)] for code in row.evidence[:, 0, 0])
        if any(reason != "ok" for reason in reasons):
            return (), reasons
        if selection == "sum_T":
            slots = {slot: i for i, slot in enumerate(plan.slots)}
            diagonal = (
                row.amplitudes[0, 0, slots[a, a]] for a in range(plan.contacts.channels)
            )
            return (TransmissionMoments.diagonal(diagonal),), ()
        channel, contrast = selection
        slot = plan.slots.index((channel, channel))
        if contrast is None:
            z = row.amplitudes[0, 0, slot]
            return (TransmissionMoments.pair(z, 0j),), ()
        left, right = contrast
        x, y = row.amplitudes[[left, right], 0, slot]
        return (TransmissionMoments.pair(x, y),), ()

    if selection is None:
        reason = delays.REASONS[int(row.evidence[0, 0, 0])]
        if reason != "ok":
            return (), (reason,)
        c = plan.contacts.channels
        trace = sum(Fraction(float(x)) for x in row.packed[0, 0, :c])
        return (Moment.single(trace / c),), ()

    a, b = selection
    slots = [plan.slots.index(slot) for slot in ((a, a), (b, b), (a, b))]
    reasons = tuple(transmission.REASONS[int(code)] for code in row.evidence[:, 0, 0, 0])
    if any(reason != "ok" for reason in reasons):
        return (), reasons
    return tuple(Moment.single(z) for z in row.amplitudes[:, 0, 0, slots].flat), ()


def combine(left, right):
    return tuple(x.merge(y) for x, y in zip(left, right, strict=True))


def _squared_ratio(triple):
    aa, bb, ab = triple
    if ab.centered:
        return aa.centered * bb.centered / ab.centered**2
    return None


def paired(groups):
    sizes = [group[0].count for group in groups]
    if any(
        slot.count != n for group, n in zip(groups, sizes, strict=True) for slot in group
    ):
        raise ValueError("Mismatched common support")
    low, high = [], []
    for omit in (None, *range(len(groups))):
        pooled = (Moment(),) * 6
        for j, group in enumerate(groups):
            if j != omit:
                pooled = combine(pooled, group)
        low.append(_squared_ratio(pooled[:3]))
        high.append(_squared_ratio(pooled[3:]))
    strong, weak = enhancement._Ratios(high, sizes).aligned(
        enhancement._Ratios(low, sizes)
    )
    return grouped.DeleteGroups(
        grouped.subtract(strong.full, weak.full),
        map(grouped.subtract, strong.deleted, weak.deleted, strict=True),
        sizes,
    )


def estimates(groups):
    sizes = [group[0].count for group in groups]
    n = sum(sizes)
    reason = "ok"
    if len(groups) == 1:
        (delay,) = groups[0]
        mean = grouped.number(delay.real) if n else None
        se = grouped._error(delay.centered / (n * (n - 1))) if n >= 2 else None
        if n < 2:
            reason = "one_observation" if n else "no_support"
        values = dict(estimate=mean, se=se)
        sizes = []
    else:
        change = paired(groups)
        if n < 2:
            reason = "insufficient_support"
        elif change.full is None:
            reason = "zero_denominator"
        elif sum(size > 0 for size in sizes) < 3:
            reason = "insufficient_groups"
        elif change.center is None:
            reason = "lost_deletion"
        values = dict(
            estimate=grouped.number(change.center) if change.center is not None else None,
            se=change.se if change.center is not None else None,
            plugin=grouped.number(change.full) if change.full is not None else None,
        )
    for key, value in values.items():
        if value is not None and not isfinite(value):
            values[key] = None
            reason = "range"
    return values, dict(retained=n, sizes=sizes, status=reason)
