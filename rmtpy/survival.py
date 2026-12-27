from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np
import psutil

from . import evolution, plans, survival_moments
from .families import state_statistics, states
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


def specification(plan):
    return dict(
        observable="survival",
        initial=plan.initial,
        time=plan.times[0],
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


def check_memory(plan, workers):
    costs = plans.capacity(plan, workers=workers, count=workers)
    if (
        costs["workers"] + costs["receipts"] + costs["staging"]
        > psutil.virtual_memory().available // 2
    ):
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
        return cls(
            max_abs_energy=float(abs(levels).max()),
            max_residual=float(row.residual),
            max_norm_error=abs(float(row.norm_error[0])),
            trace_unresolved=bool(trace[0]),
            all_common_phase=bool(levels[0] == levels[-1]),
            max_doublet_splitting=float(np.max(levels[1::2] - levels[::2]))
            if paired
            else 0.0,
            max_leakage=float(row.leakage[0]),
            unresolved_blocks=int(
                paired and np.any(np.diff(levels)[1::2] <= 2 * row.residual)
            ),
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

    def diagnostics(self, plan, count):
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
            or ((self.all_common_phase or plan.times[0] == 0) and self.trace_unresolved)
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
                times=plan.times,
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
            Evidence.observe(row, plan),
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
