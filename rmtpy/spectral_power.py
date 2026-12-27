from dataclasses import dataclass
from fractions import Fraction
from math import isclose, isfinite

import numpy as np
import psutil

from . import evolution, multiplets, plans
from .power import complete_power
from .survival_moments import _number, _root

REASONS = ("solver_status", "shape", "precision", "nonfinite", "unsorted")


def check_memory(plan, workers, *, half_available=None):
    if half_available is None:
        half_available = psutil.virtual_memory().available // 2
    costs = plans.capacity(plan, workers=workers, count=workers)
    required = costs["workers"] + costs["receipts"] + costs["staging"]
    if required + workers * (128 * plan.dimension + 16384) > half_available:
        raise MemoryError("Spectral measurement exceeds half of available memory")


def _screen(plan, maximum, split, time):
    with np.errstate(over="ignore"):
        flags = evolution.phase_bounds(
            maximum, split, None, times=[time], generation=plan.generation
        )
    return bool(flags["phase_unresolved"][0])


def _evidence(plan, n, maximum, split, unresolved):
    if (
        any(type(x) is not float or not isfinite(x) or x < 0 for x in (maximum, split))
        or type(unresolved) is not int
        or not 0 <= unresolved <= n
        or (not n and maximum)
        or split > 2 * maximum
        or (split and plan.generation.multiplicity == 1)
        or (unresolved and not plan.stores_centers)
    ):
        raise ValueError("Invalid spectral evidence")
    return dict(
        max_abs_energy=maximum,
        max_doublet_splitting=split,
        unresolved_multiplets=unresolved,
    )


def _status(n, veto, values):
    if not n:
        return "no_support"
    if veto:
        return "phase_unresolved"
    if values["estimate"] is None or values["deficit"] is None:
        return "range"
    if n == 1:
        return "one_observation"
    return "range" if None in values.values() else "ok"


def validate(plan, metadata, values, n):
    diag = _evidence(
        plan,
        n,
        metadata["max_abs_energy"],
        metadata["max_doublet_splitting"],
        metadata["unresolved_multiplets"],
    )
    veto = _screen(
        plan, diag["max_abs_energy"], diag["max_doublet_splitting"], metadata["time"]
    )
    if set(values) != {"estimate", "deficit", "se"}:
        raise ValueError("Invalid power fields")
    point, loss, se = values["estimate"], values["deficit"], values["se"]
    if (
        any(
            v is not None and (type(v) is not float or not 0 <= v <= 1)
            for v in values.values()
        )
        or (not n or veto)
        and any(v is not None for v in values.values())
        or n
        and not veto
        and (
            loss != 1
            if point is None
            else point != 1
            if loss is None
            else not isclose(point + loss, 1, rel_tol=2e-16)
        )
        or n < 2
        and se is not None
        or n
        and not metadata["time"]
        and (point != 1 or loss != 0 or (n > 1 and se != 0))
        or metadata["status"] != _status(n, veto, values)
    ):
        raise ValueError("Inconsistent spectral power")
    return diag


@dataclass(frozen=True)
class OrdinaryPower:
    count: int = 0
    total: Fraction = Fraction()
    squares: Fraction = Fraction()
    maximum: float = 0.0
    split: float = 0.0
    unresolved: int = 0

    @classmethod
    def observe(cls, row, plan, time):
        energies = row.energies
        g = plan.generation.multiplicity
        maximum = float(abs(energies).max())
        split = float(np.max(energies[1::2] - energies[::2])) if g == 2 else 0.0
        levels = multiplets.levels(row, plan.generation)
        unresolved = levels is None
        if unresolved:
            levels = energies
        if _screen(plan, maximum, split, time):
            return cls(1, maximum=maximum, split=split, unresolved=int(unresolved))
        _, power, deficit = complete_power(levels, times=[time], multiplicity=g)
        value = (
            1 - Fraction(float(deficit[0]))
            if power[0] > 0.5
            else Fraction(float(power[0]))
        )
        return cls(1, value, value * value, maximum, split, int(unresolved))

    def merge(self, other):
        return OrdinaryPower(
            self.count + other.count,
            self.total + other.total,
            self.squares + other.squares,
            max(self.maximum, other.maximum),
            max(self.split, other.split),
            self.unresolved + other.unresolved,
        )

    def record(self):
        return [
            self.count,
            str(self.total),
            str(self.squares),
            self.maximum,
            self.split,
            self.unresolved,
        ]

    @classmethod
    def restore(cls, record, plan):
        n, total, squares, maximum, split, unresolved = record
        stats = cls(n, Fraction(total), Fraction(squares), maximum, split, unresolved)
        if (
            type(n) is not int
            or n < 0
            or stats.record() != record
            or not 0 <= stats.squares <= stats.total <= n
            or (1 << 1074) % stats.total.denominator
            or (1 << 2148) % stats.squares.denominator
            or stats.total**2 > n * stats.squares
            or (n == 1 and stats.total**2 != stats.squares)
        ):
            raise ValueError("Invalid spectral checkpoint")
        _evidence(plan, n, maximum, split, unresolved)
        return stats

    def estimates(self, plan, time):
        n = self.count
        diagnostics = _evidence(plan, n, self.maximum, self.split, self.unresolved)
        veto = _screen(plan, self.maximum, self.split, time)
        mean = self.total / n if n and not veto else None
        variance = (
            (n * self.squares - self.total**2) / (n**2 * (n - 1))
            if n > 1 and not veto
            else None
        )
        values = dict(
            estimate=_number(mean),
            deficit=_number(1 - mean) if mean is not None else None,
            se=_root(variance),
        )
        return values, dict(
            retained=n, sizes=[], status=_status(n, veto, values), **diagnostics
        )
