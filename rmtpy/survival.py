from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np
import psutil

from . import evolution, plans, survival_moments
from .families import state_statistics, states
from .survival_change import ChangeMoments
from .survival_moments import SurvivalMoments

REASONS = (
    "solver_status",
    "shape",
    "precision",
    "nonfinite",
    "unsorted",
    "evolution",
    "nonfinite_phase",
    "nonfinite_population",
)


def specification(plan, *, contrast=None):
    selection = (
        dict(observable="survival", time=plan.times[0])
        if contrast is None
        else dict(observable="delta_survival", times=plan.times, contrast=contrast)
    )
    return dict(
        **selection,
        initial=plan.initial,
        time_unit="1/E",
        frame=states._frame(plan.generation),
        partner=states._partner(plan),
        multiplication=evolution._precision(
            plan.generation.precision, plan.evolution
        ).name,
        phases="complex128",
        residual_role="auxiliary frame"
        if plan.generation.law == "Poisson"
        else "physical",
    )


def check_memory(plan, workers, *, half_available=None):
    if half_available is None:
        half_available = psutil.virtual_memory().available // 2
    costs = plans.capacity(plan, workers=workers, count=workers)
    if costs["workers"] + costs["receipts"] + costs["staging"] > half_available:
        raise MemoryError("State measurements exceed half of available local memory")


def _epsilon(plan):
    precision = plan.generation.precision
    return max(
        np.finfo(precision).eps,
        np.finfo(evolution._precision(precision, plan.evolution)).eps,
    )


@dataclass(frozen=True)
class Evidence:
    max_abs_energy: float = 0.0
    max_residual: float = 0.0
    max_norm_error: float = 0.0
    trace_unresolved: bool = False
    all_common_phase: bool = True
    max_doublet_splitting: float = 0.0
    max_leakage: float = 0.0
    unresolved_blocks: int = 0

    @classmethod
    def observe(cls, row, plan):
        levels = row.energies
        paired = plan.generation.multiplicity == 2
        trace = state_statistics._trace_unresolved(row.populations[None], _epsilon(plan))
        shared = dict(
            max_abs_energy=float(abs(levels).max()),
            max_residual=float(row.residual),
            all_common_phase=bool(levels[0] == levels[-1]),
            max_doublet_splitting=float(np.max(levels[1::2] - levels[::2]))
            if paired
            else 0.0,
            unresolved_blocks=int(
                paired and np.any(np.diff(levels)[1::2] <= 2 * row.residual)
            ),
        )

        return tuple(
            cls(
                **shared,
                max_norm_error=abs(float(norm)),
                trace_unresolved=bool(bad),
                max_leakage=float(leakage),
            )
            for norm, bad, leakage in zip(row.norm_error, trace, row.leakage, strict=True)
        )

    def merge(self, other):
        return Evidence(
            max(self.max_abs_energy, other.max_abs_energy),
            max(self.max_residual, other.max_residual),
            max(self.max_norm_error, other.max_norm_error),
            self.trace_unresolved or other.trace_unresolved,
            self.all_common_phase and other.all_common_phase,
            max(self.max_doublet_splitting, other.max_doublet_splitting),
            max(self.max_leakage, other.max_leakage),
            self.unresolved_blocks + other.unresolved_blocks,
        )

    def diagnostics(self, plan, count, position=0):
        paired = plan.generation.multiplicity == 2
        if (
            type(self.trace_unresolved) is not bool
            or type(self.all_common_phase) is not bool
            or type(self.unresolved_blocks) is not int
            or not 0 <= self.unresolved_blocks <= count
            or any(
                type(x) is not float or not isfinite(x) or x < 0
                for x in (
                    self.max_abs_energy,
                    self.max_residual,
                    self.max_norm_error,
                    self.max_doublet_splitting,
                    self.max_leakage,
                )
            )
            or self.max_norm_error > 64 * plan.dimension * _epsilon(plan)
            or (not count and self != Evidence())
            or (
                not paired
                and (
                    self.max_doublet_splitting
                    or self.max_leakage
                    or self.unresolved_blocks
                )
            )
            or (self.all_common_phase and self.max_doublet_splitting)
            or (
                (self.all_common_phase or plan.times[position] == 0)
                and self.trace_unresolved
            )
        ):
            raise ValueError("Invalid survival diagnostics")
        if not count:
            return {}
        result = asdict(self)
        if not paired:
            for key in ("max_doublet_splitting", "max_leakage", "unresolved_blocks"):
                del result[key]
        with np.errstate(over="ignore"):
            phase = evolution.phase_bounds(
                self.max_abs_energy,
                self.max_doublet_splitting,
                self.max_residual,
                times=(plan.times[position],),
                generation=plan.generation,
            )
        bad = bool(phase.pop("phase_unresolved")[0])
        result["phase_unresolved"] = bad and not self.all_common_phase
        for key, (value,) in phase.items():
            result[key] = float(value) if isfinite(value) else "overflow"
        return result


def reasons(diagnostics):
    return [
        name for name in ("trace_unresolved", "phase_unresolved") if diagnostics.get(name)
    ]


@dataclass(frozen=True)
class Survival:
    sums: SurvivalMoments = SurvivalMoments()
    evidence: Evidence = Evidence()

    @property
    def count(self):
        return self.sums.count

    @classmethod
    def observe(cls, row, plan):
        return cls(
            SurvivalMoments.observation(row.populations[:, 0], plan.initial),
            Evidence.observe(row, plan)[0],
        )

    def merge(self, other):
        return Survival(self.sums.merge(other.sums), self.evidence.merge(other.evidence))

    def record(self):
        return dict(sums=self.sums.record(), evidence=asdict(self.evidence))

    @classmethod
    def restore(cls, record, plan):
        if (
            type(record) is not dict
            or record.keys() != {"sums", "evidence"}
            or type(record["evidence"]) is not dict
            or record["evidence"].keys() != asdict(Evidence()).keys()
        ):
            raise ValueError("Invalid survival checkpoint")
        sums = SurvivalMoments.restore(record["sums"])
        evidence = Evidence(**record["evidence"])
        evidence.diagnostics(plan, sums.count)
        if (
            not evidence.trace_unresolved
            and not sums.seed_squares <= sums.seed <= sums.count
        ):
            raise ValueError("Inconsistent seed moments")
        allowance = evidence.max_norm_error + 8 * plan.dimension * np.finfo(float).eps
        if abs(sums.seed + sums.other - sums.count) > sums.count * allowance:
            raise ValueError("Inconsistent population mass")
        if (not plan.times[0] or evidence.all_common_phase) and (
            sums.seed != sums.count or sums.other
        ):
            raise ValueError("Inconsistent common-phase moments")
        return cls(sums, evidence)

    def estimates(self, plan):
        values, support = self.sums.estimates()
        diagnostics = self.evidence.diagnostics(plan, self.count)
        unresolved = reasons(diagnostics)
        if unresolved:
            values = dict(estimate=None, se=None)
            support["status"] = "unresolved"
        return values, dict(
            support,
            coordinate=self.sums.exact()[2],
            diagnostics=diagnostics,
            unresolved=unresolved,
        )


def validate(plan, metadata, values, count):
    if len(plan.times) == 2:
        return _validate_change(plan, metadata, values, count)
    saved = metadata.get("diagnostics")
    if type(saved) is not dict:
        raise ValueError("Invalid survival evidence")
    evidence = Evidence(**{k: saved[k] for k in asdict(Evidence()) if k in saved})
    diagnostics = evidence.diagnostics(plan, count)
    unresolved = reasons(diagnostics)
    coordinate = metadata.get("coordinate")
    if coordinate not in (("direct", "complement") if count else ("unavailable",)):
        raise ValueError("Invalid survival error coordinate")
    if unresolved:
        if values != dict(estimate=None, se=None):
            raise ValueError("Unresolved survival must be withheld")
        status = "unresolved"
    else:
        status = survival_moments.status(values, count)
        point = values["estimate"]
        if point is not None and (
            point > 1 or (point != 0.5 and (point > 0.5) != (coordinate == "complement"))
        ):
            raise ValueError("Inconsistent survival probability")
        if (
            count
            and (not plan.times[0] or evidence.all_common_phase)
            and values != dict(estimate=1.0, se=0.0 if count > 1 else None)
        ):
            raise ValueError("Inconsistent common phase or origin")
    return dict(
        diagnostics=diagnostics,
        unresolved=unresolved,
        coordinate=coordinate,
        status=status,
    )


def _paired_diagnostics(plan, count, evidence):
    a, b = evidence
    if (
        a.max_abs_energy != b.max_abs_energy
        or a.max_residual != b.max_residual
        or a.max_doublet_splitting != b.max_doublet_splitting
        or a.all_common_phase != b.all_common_phase
        or a.unresolved_blocks != b.unresolved_blocks
    ):
        raise ValueError("Different eigensystem diagnostics at the two times")
    diagnostics = [item.diagnostics(plan, count, j) for j, item in enumerate(evidence)]
    unresolved = [
        dict(position=j, reasons=issues)
        for j, entry in enumerate(diagnostics)
        if (issues := reasons(entry))
    ]
    return dict(diagnostics=diagnostics, unresolved=unresolved)


@dataclass(frozen=True)
class SurvivalChange:
    sums: ChangeMoments = ChangeMoments()
    evidence: tuple[Evidence, Evidence] = (Evidence(), Evidence())

    @property
    def count(self):
        return self.sums.count

    @classmethod
    def observe(cls, row, plan):
        a, b = row.populations.T
        return cls(
            ChangeMoments.observation(a, b, plan.initial), Evidence.observe(row, plan)
        )

    def merge(self, other):
        a, b = self.evidence
        c, d = other.evidence
        return SurvivalChange(self.sums.merge(other.sums), (a.merge(c), b.merge(d)))

    def record(self):
        return dict(sums=self.sums.record(), evidence=[asdict(x) for x in self.evidence])

    @classmethod
    def restore(cls, record, plan):
        if (
            type(record) is not dict
            or record.keys() != {"sums", "evidence"}
            or type(record["evidence"]) is not list
            or len(record["evidence"]) != 2
            or any(
                type(x) is not dict or x.keys() != asdict(Evidence()).keys()
                for x in record["evidence"]
            )
        ):
            raise ValueError("Invalid paired survival checkpoint")
        sums = ChangeMoments.restore(record["sums"])
        evidence = tuple(Evidence(**x) for x in record["evidence"])
        n = sums.count
        _paired_diagnostics(plan, n, evidence)
        allowance = 0.0
        totals = ((sums.seed_a, sums.other_a), (sums.seed_b, sums.other_b))
        for time, item, (seed, other) in zip(plan.times, evidence, totals, strict=True):
            error = item.max_norm_error + 8 * plan.dimension * np.finfo(float).eps
            if abs(seed + other - n) > n * error or (
                not item.trace_unresolved and seed > n
            ):
                raise ValueError("Inconsistent survival mass")
            if (not time or item.all_common_phase) and (seed != n or other):
                raise ValueError("Inconsistent common-phase mass")
            allowance += error
        squares = sums.squares()
        if max(squares) - min(squares) > n * allowance * (2 + 2 * allowance):
            raise ValueError("Inconsistent squared survival differences")
        return cls(sums, evidence)

    def estimates(self, plan, contrast):
        values, support = self.sums.estimates(contrast)
        support.update(_paired_diagnostics(plan, self.count, self.evidence))
        support["coordinates"] = list(self.sums.exact(contrast)[2])
        if support["unresolved"]:
            values = dict(estimate=None, se=None)
            support["status"] = "unresolved"
        return values, support


def _validate_change(plan, metadata, values, count):
    saved = metadata.get("diagnostics")
    coordinates = metadata.get("coordinates")
    options = ("direct", "complement") if count else ("unavailable",)
    if (
        type(saved) is not list
        or len(saved) != 2
        or any(type(x) is not dict for x in saved)
        or type(coordinates) is not list
        or len(coordinates) != 2
        or any(x not in options for x in coordinates)
    ):
        raise ValueError("Invalid paired survival evidence")
    evidence = tuple(
        Evidence(**{k: d[k] for k in asdict(Evidence()) if k in d}) for d in saved
    )
    result = _paired_diagnostics(plan, count, evidence)
    known = [
        not t or x.all_common_phase for t, x in zip(plan.times, evidence, strict=True)
    ]
    if count and any(known[j] and coordinates[j] != "complement" for j in (0, 1)):
        raise ValueError("Inconsistent origin or common-phase coordinate")
    if result["unresolved"]:
        if values != dict(estimate=None, se=None):
            raise ValueError("Unresolved change must be withheld")
        status = "unresolved"
    else:
        status = survival_moments.status(values, count, signed=True)
        point = values["estimate"]
        if point is not None and abs(point) > 1:
            raise ValueError("Invalid survival change")
        if (
            count
            and all(known)
            and values != dict(estimate=0.0, se=0.0 if count > 1 else None)
        ):
            raise ValueError("Inconsistent common phase or origin")
    return dict(result, coordinates=coordinates, status=status)
