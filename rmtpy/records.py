import json
import math
import os
import platform
import re
import struct
from dataclasses import asdict, dataclass, field
from functools import cached_property
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .draws import Generation, Sequence

type Membership = tuple[tuple[int, int, int], ...]
type Environment = tuple[tuple[str, str], ...]

POWER_METHOD = "power-v10b"


def _typed(value):
    if type(value) is int:
        if not -(2**31) <= value < 2**128:
            raise ValueError("Integer outside the record format")
        tag = "i32" if value < 0 else "u64" if value < 2**64 else "u128"
        return {tag: str(value)}
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Nonfinite metadata")
        return {"f64": struct.pack("<d", value).hex()}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Expected string field names")
        return {key: _typed(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_typed(item) for item in value]
    if value is None or isinstance(value, str | bool):
        return value
    raise TypeError(f"Unsupported record value {type(value)}")


def canonical(data) -> bytes:
    return json.dumps(
        _typed(data), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest(data) -> str:
    return sha256(canonical(data)).hexdigest()


def environment() -> Environment:
    build = np.__config__.show(mode="dicts")
    settings = {
        "python": platform.python_version(),
        "system": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "numpy_build": digest(build),
        "blas": build["Build Dependencies"]["blas"]["version"],
        "compiler": build["Compilers"]["c"]["version"],
        "scipy": version("scipy"),
        "numba": version("numba"),
    }
    for name in (
        "NUMBA_NUM_THREADS",
        "NUMBA_DISABLE_JIT",
        "NUMBA_CPU_NAME",
        "NUMBA_CPU_FEATURES",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        settings[name] = os.environ.get(name, "")
    return tuple(sorted(settings.items()))


def readonly(values: np.ndarray) -> np.ndarray:
    if values.dtype.hasobject:
        raise TypeError("Object arrays are not numerical observations")
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def withhold(details, series, names, mask, reason):
    times = np.flatnonzero(mask).tolist()
    if not times:
        return
    for quantity in names:
        for name in (quantity, quantity + "_se", quantity + "_spread"):
            if name not in series:
                continue
            reasons = details.setdefault("withheld", {}).setdefault(name, {})
            previous = reasons.get(reason)
            reasons[reason] = (
                times if not previous else sorted(set(previous).union(times))
            )
            series[name][..., mask] = np.nan


@dataclass(frozen=True)
class Plan:
    sequence: Sequence
    experiment: str = "spectra"
    fields: tuple[str, ...] = ("energies",)
    coordinate: str = "raw"

    initial: int | None = None
    times: tuple[float, ...] = ()
    evolution: str = "native"
    tile: int = 128

    @property
    def generation(self) -> Generation:
        return self.sequence.generation

    @property
    def dimension(self) -> int:
        return self.generation.dimension

    @property
    def stores_centers(self) -> bool:
        from .multiplets import requires_centers

        return self.experiment == "spectra" and requires_centers(self.generation)

    @property
    def row_bytes(self) -> int:
        if self.stores_centers:
            return 16 * self.dimension
        return 8 * (self.dimension + (self.dimension + 2) * len(self.times))

    @property
    def measurement_id(self) -> str:
        method = "indexed-eigensystem-v3"
        if self.experiment == "states":
            method = "indexed-eigensystem-v3a"
        if self.stores_centers:
            method = "indexed-eigensystem-centers-v1"
        return digest(
            {
                "method": method,
                "initial": self.initial,
                "physical_times": self.times,
                "evolution": self.evolution,
                "tile": self.tile,
                "generation": asdict(self.generation),
                "experiment": self.experiment,
                "fields": self.fields,
                "coordinate": self.coordinate,
            }
        )

    @property
    def id(self) -> str:
        return digest(
            {"measurement": self.measurement_id, "sequence": asdict(self.sequence)}
        )


@dataclass(frozen=True, kw_only=True)
class ContactPlan(Plan):
    contact_record: str
    multipliers: tuple[float, ...]

    @cached_property
    def contacts(self):
        from .contacts import prepare

        return prepare(json.loads(self.contact_record), ensemble=self.generation)


@dataclass(frozen=True, kw_only=True)
class DelayPlan(ContactPlan):
    energies: tuple[float, ...]
    route: str

    @property
    def fixed_matrix(self):
        from .draws import FixedGeneration

        if isinstance(self.generation, FixedGeneration):
            return self.generation.matrix
        return None

    @property
    def widened(self):
        return self.generation.precision == "float32" and self.generation.law not in (
            "Poisson",
            "fixed",
        )

    @property
    def packed_shape(self):
        return len(self.multipliers), len(self.energies), self.contacts.channels**2

    @property
    def evidence_shape(self):
        from .families.delays import EVIDENCE

        return *self.packed_shape[:-1], len(EVIDENCE)

    @property
    def row_bytes(self):
        return super().row_bytes + 8 * (
            math.prod(self.packed_shape) + math.prod(self.evidence_shape)
        )

    @property
    def measurement_id(self):
        return digest(
            dict(
                method="wigner-smith-wide-v2" if self.widened else "wigner-smith-v1",
                spectrum=super().measurement_id,
                contacts=self.contact_record,
                multipliers=self.multipliers,
                energies=self.energies,
                route=self.route,
                convention="B=mW, L=EI-H+iBB†/2, Q=X†X",
                time_unit="1/E",
                absorption=0.0,
                hbar=1,
            )
        )


@dataclass(frozen=True, kw_only=True)
class AmplitudePlan(ContactPlan):
    @property
    def evidence_shape(self):
        from .families.transmission import EVIDENCE

        return *self.amplitude_shape[:-1], len(EVIDENCE)

    @property
    def row_bytes(self):
        return (
            super().row_bytes
            + 16 * math.prod(self.amplitude_shape)
            + 8 * math.prod(self.evidence_shape)
        )


@dataclass(frozen=True, kw_only=True)
class SweepPlan(AmplitudePlan):
    center: float
    gaps: tuple[float, ...]
    units: str
    loss: float
    law: str | None
    probe_record: str
    slots: tuple[tuple[int, int], ...]
    pairs: tuple[tuple[int, int, int, int], ...]
    directions: tuple[tuple[int, int], ...]

    @property
    def binding(self):
        return json.loads(self.probe_record)

    @property
    def energies(self):
        return tuple(dict.fromkeys(z for m, z in self.probes))

    @cached_property
    def probes(self):
        return tuple(dict.fromkeys(self.requests))

    @property
    def requests(self):
        binding = self.binding
        return tuple(
            (abs(m), complex(z, binding["shift"]))
            for m, grid in zip(self.multipliers, binding["energies"], strict=True)
            for ends in grid
            for z in ends
        )

    @property
    def routes(self):
        index = {probe: i for i, probe in enumerate(self.probes)}
        return np.array([index[probe] for probe in self.requests]).reshape(
            self.amplitude_shape[:-1]
        )

    @property
    def amplitude_shape(self):
        return len(self.multipliers), len(self.gaps), 2, len(self.slots)

    @property
    def measurement_id(self):
        physical = {
            k: v for k, v in self.binding.items() if k not in ("solvers", "diagnostics")
        }
        return digest(
            dict(
                method="directed-scattering-v3",
                generation=asdict(self.generation),
                experiment=self.experiment,
                contacts=self.contact_record,
                multipliers=self.multipliers,
                slots=self.slots,
                pairs=self.pairs,
                directions=self.directions,
                center=self.center,
                gaps=self.gaps,
                units=self.units,
                loss=self.loss,
                law=self.law,
                physical=physical,
            )
        )

    @property
    def id(self):
        return digest(
            dict(physical=super().id, binding=self.probe_record, tile=self.tile)
        )


@dataclass(frozen=True, kw_only=True)
class TransmissionPlan(AmplitudePlan):
    energies: tuple[float, ...]
    pairs: tuple[tuple[int, int, int, int], ...]
    columns: tuple[int, ...]

    @cached_property
    def slots(self):
        from .families.transmission import slots

        return slots(self.contacts.channels, self.pairs, self.columns)

    @property
    def amplitude_shape(self):
        return len(self.multipliers), len(self.energies), len(self.slots)

    @property
    def measurement_id(self):
        return digest(
            dict(
                method="physical-transmission-v3",
                spectrum=super().measurement_id,
                contacts=self.contact_record,
                multipliers=self.multipliers,
                energies=self.energies,
                pairs=self.pairs,
                columns=self.columns,
                slots=self.slots,
                convention="S=I-iB†(EI-H+iBB†/2)^(-1)B",
                background="identity",
                absorption=0.0,
            )
        )


@dataclass(frozen=True, kw_only=True)
class ResonancePlan(ContactPlan):
    @property
    def solver(self):
        if self.generation.multiplicity == 2:
            return "zgeev-binary64-left-right-multiplets-v1"
        return "zgeev-binary64-left-right-v1"

    @property
    def pole_shape(self):
        return len(self.multipliers), self.dimension

    @property
    def evidence_names(self):
        from .families.resonances import EVIDENCE, PHYSICAL

        return EVIDENCE + PHYSICAL if self.generation.multiplicity == 2 else EVIDENCE

    @property
    def evidence_shape(self):
        return *self.pole_shape, len(self.evidence_names)

    @property
    def row_bytes(self):
        return (
            super().row_bytes
            + 16 * math.prod(self.pole_shape)
            + 8 * math.prod(self.evidence_shape)
        )

    @property
    def measurement_id(self):
        return digest(
            dict(
                method=self.solver,
                generation=asdict(self.generation),
                experiment=self.experiment,
                coordinate=self.coordinate,
                fields=self.fields,
                contacts=self.contact_record,
                multipliers=self.multipliers,
                opening="H-i(mW)(mW)^dagger/2",
            )
        )


@dataclass(frozen=True, kw_only=True)
class WidthPlan(ContactPlan):
    states: tuple[int, ...]
    channels: tuple[int, ...]
    totals: bool

    @property
    def intensity_shape(self):
        return len(self.multipliers), len(self.states), len(self.channels)

    @property
    def row_bytes(self):
        return super().row_bytes + 8 * math.prod(self.intensity_shape)

    @property
    def measurement_id(self):
        return digest(
            dict(
                method="closed-intensities-v1",
                spectrum=super().measurement_id,
                contacts=self.contact_record,
                states=self.states,
                channels=self.channels,
                multipliers=self.multipliers,
                totals=self.totals,
                ordering="ascending-energy-indices",
                convention="native-LAPACK-columns",
            )
        )


@dataclass(frozen=True, eq=False)
class Observation:
    index: int
    fingerprint: str
    energies: np.ndarray
    status: int | None
    reason: str
    scale: float
    key_digest: str
    residual: float | None = None
    frame_digest: str | None = None

    coefficient_fingerprint: str | None = None
    frame_fingerprint: str | None = None
    populations: np.ndarray | None = None
    norm_error: np.ndarray | None = None
    leakage: np.ndarray | None = None
    intensity: np.ndarray | None = None
    amplitudes: np.ndarray | None = None
    poles: np.ndarray | None = None
    evidence: np.ndarray | None = None
    packed: np.ndarray | None = None

    @property
    def valid(self) -> bool:
        return self.reason == "ok"

    def __post_init__(self):
        for name in (
            "energies",
            "populations",
            "norm_error",
            "leakage",
            "intensity",
            "amplitudes",
            "poles",
            "packed",
            "evidence",
        ):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, readonly(values))


@dataclass(frozen=True)
class Allocation:
    plan: Plan
    indices: tuple[int, ...]
    workers: int
    attempt: str


@dataclass(frozen=True, eq=False)
class Receipt:
    worker: int
    indices: tuple[int, ...]
    observations: tuple[Observation, ...]
    attempt: str
    plan_id: str
    environment: Environment
    elapsed_ns: int
    checksum: str


@dataclass(frozen=True, eq=False, kw_only=True)
class StagedSample:
    allocations: tuple[Allocation, ...]
    receipts: tuple[Receipt, ...]
    parents: tuple[str, ...] = ()
    sources: tuple[Path, ...] = ()

    @property
    def plan(self) -> Plan:
        return self.allocations[0].plan

    def indexed_rows(self) -> list[tuple[tuple[int, int, int], Observation]]:
        sequences = {a.attempt: a.plan.sequence for a in self.allocations}
        entries = []
        for receipt in self.receipts:
            sequence = sequences[receipt.attempt]
            for row in receipt.observations:
                key = (sequence.master_seed, sequence.stream, row.index)
                entries.append((key, row))
        return sorted(entries, key=lambda entry: entry[0])

    @property
    def membership(self) -> Membership:
        return tuple(key for key, row in self.indexed_rows())

    @property
    def rows(self) -> tuple[Observation, ...]:
        return tuple(row for key, row in self.indexed_rows())

    @property
    def energies(self) -> np.ndarray:
        return readonly(np.stack([row.energies for row in self.rows]))

    @property
    def populations(self) -> np.ndarray:
        if self.plan.experiment != "states":
            raise ValueError("A spectrum does not contain a state evolution")
        return readonly(np.stack([row.populations for row in self.rows]))

    @property
    def packed(self) -> np.ndarray:
        if not isinstance(self.plan, DelayPlan):
            raise ValueError("No Wigner–Smith matrices in this measurement")
        return readonly(np.stack([row.packed for row in self.rows]))

    @property
    def amplitudes(self) -> np.ndarray:
        if not isinstance(self.plan, AmplitudePlan):
            raise ValueError("No physical amplitudes in this measurement")
        return readonly(np.stack([row.amplitudes for row in self.rows]))

    @property
    def poles(self) -> np.ndarray:
        if self.plan.experiment != "resonances":
            raise ValueError("No open spectrum")
        return readonly(np.stack([row.poles for row in self.rows]))

    @property
    def intensity(self) -> np.ndarray:
        if self.plan.experiment != "widths":
            raise ValueError("No closed-state intensities")
        return readonly(np.stack([row.intensity for row in self.rows]))

    @property
    def total(self) -> np.ndarray:
        if self.plan.experiment != "widths" or not self.plan.totals:
            raise ValueError("Totals require all contributing physical channels")
        return readonly(self.intensity.sum(axis=-1))

    @property
    def valid(self) -> np.ndarray:
        return readonly(np.array([row.valid for row in self.rows]))


@dataclass(frozen=True, eq=False, kw_only=True)
class Run(StagedSample):
    id: str
    store: Path


@dataclass(frozen=True, eq=False, kw_only=True)
class Result:
    parent_id: str
    membership: Membership
    generation: Generation
    retained: int
    times: np.ndarray
    details: dict = field(default_factory=dict)
    id: str | None = None
    reference_ids: tuple[str, ...] = ()
    coordinate: str = "raw"
    unit: str = "1"
    time_unit: str = "1/E"
    computed_with: Environment = field(default_factory=environment)
    calculation_digest: str | None = None

    @property
    def attempted(self) -> int:
        return len(self.membership)

    @property
    def failed(self) -> int:
        return self.attempted - self.retained - self.excluded

    @property
    def excluded(self):
        return int(self.details.get("excluded_count", 0))

    def point_status(self, name: str) -> np.ndarray:
        values = self.payload[name]
        status = np.full(values.shape, "ok", dtype=object)
        status[np.isnan(values)] = self._missing_reason(name)
        status[np.isinf(values)] = "divergent"
        if name == "ordinary":
            status[self.details.get("outside_unit_interval", [])] = (
                "outside_unit_interval"
            )
        if name.removesuffix("_se") in ("power", "deficit"):
            for key in ("power", "deficit"):
                base = self.payload.get(key)
                if base is not None:
                    status[(base < 0) | (base > 1)] = "outside_unit_interval"
        invalid = self.details.get("invalid_prediction", [])
        if invalid:
            columns = np.zeros(len(self.times), dtype=bool)
            columns[invalid] = True
            status[columns & np.isnan(values)] = "unsupported"
        if name.startswith("kl") and not name.endswith("_se"):
            for i in self.details.get("unresolved_kl", []):
                if np.isnan(values[i]):
                    status[i] = "unresolved_leakage"
        withheld = self.details.get("withheld", {})
        if name.removesuffix("_se") in self.details.get("diagnostics", ()):
            uncertain = np.zeros(len(self.times), dtype=bool)
            for reasons in withheld.values():
                for positions in reasons.values():
                    uncertain[positions] = True
            status[uncertain & np.isfinite(values)] = "diagnostic_only"
        for reason in sorted(withheld.get(name, {}), reverse=True):
            status[..., withheld[name][reason]] = reason
        return status

    def _missing_reason(self, name: str) -> str:
        return "unavailable"

    def __post_init__(self):
        object.__setattr__(self, "times", readonly(self.times))
        if self.calculation_digest is None:
            object.__setattr__(self, "calculation_digest", self._digest())

    def _digest(self) -> str:
        return digest(
            {
                "parent": self.parent_id,
                "generation": asdict(self.generation),
                "membership": self.membership,
                "retained": self.retained,
                "method": self.method,
                "kind": self.kind,
                "coordinate": self.coordinate,
                "unit": self.unit,
                "time_unit": self.time_unit,
                "reference_ids": self.reference_ids,
                "details": self.details,
                "environment": self.computed_with,
                "arrays": {
                    name: (a.dtype.str, a.shape, sha256(a).hexdigest())
                    for name, a in self.payload.items()
                },
            }
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class WidthResult(Result):
    kind: str
    method: str
    edges: np.ndarray
    values: dict[str, np.ndarray]
    times: None = field(default=None, init=False)
    time_unit: str = "none"
    coordinate: str = "width"
    uncertainty = "delete_draw"

    def __post_init__(self):
        object.__setattr__(self, "edges", readonly(self.edges))
        object.__setattr__(
            self, "values", {k: readonly(v) for k, v in self.values.items()}
        )
        if self.calculation_digest is None:
            object.__setattr__(self, "calculation_digest", self._digest())

    @property
    def payload(self):
        return {"edges": self.edges, **self.values}

    def point_status(self, name):
        reason = self.details["reason"]
        if name == "counts" and reason != "ok":
            return np.full(self.values[name].shape, reason, dtype=object)
        if "mean" in name or name == "scale_se":
            if self.retained:
                minimum = 1 if name.endswith("mean") else 2
                reason = "insufficient_draws" if self.retained < minimum else "ok"
        else:
            if reason == "ok":
                reason = self.details.get("theory", {}).get("reason", "ok")
            if reason == "ok" and name.endswith("_se"):
                reason = self.details["error_reason"]
            if reason == "ok" and name.startswith("contrast_"):
                reason = self.details["contrast"]["error_reason"]
        if reason == "ok":
            reason = "unrepresentable"
        return np.where(np.isnan(self.values[name]), reason, "ok")


@dataclass(frozen=True, eq=False, kw_only=True)
class SeriesResult(Result):
    kind: str
    method: str
    values: dict[str, np.ndarray]
    uncertainty = "delete_draw"

    def __post_init__(self):
        object.__setattr__(
            self, "values", {k: readonly(v) for k, v in self.values.items()}
        )
        super().__post_init__()

    @property
    def payload(self):
        return {"times": self.times, **self.values}


@dataclass(frozen=True, eq=False, kw_only=True)
class DelayResult(SeriesResult):
    def point_status(self, name):
        values = self.payload[name]
        if name == "valid" and self.kind == "delays":
            status = np.full(values.shape, "ok", dtype="U24")
            for i, m, e, reason in self.details["failed_points"]:
                status[i, m, e] = reason
            return status
        return np.where(
            np.isfinite(values),
            "ok",
            self.details.get("reasons", {}).get(name, "unavailable"),
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class StateResult(SeriesResult):
    pass


@dataclass(frozen=True, eq=False, kw_only=True)
class SweepResult(SeriesResult):
    uncertainty = "delete_group"

    def point_status(self, name):
        if name == "times" or self.kind.endswith("_prediction"):
            return np.where(
                np.isfinite(self.payload[name]),
                "ok",
                self.details.get("reasons", {}).get(name, "unavailable"),
            )
        from .inference.ordered import point_status

        return point_status(self, name)


@dataclass(frozen=True, eq=False, kw_only=True)
class TransmissionResult(SeriesResult):
    def point_status(self, name):
        if self.kind == "transmission_prediction":
            return np.where(
                np.isfinite(self.payload[name]),
                "ok",
                self.details.get("reasons", {}).get(name, "unavailable"),
            )
        from .inference.transmission import point_status

        return point_status(self, name)


@dataclass(frozen=True, eq=False, kw_only=True)
class ResonanceResult(SeriesResult):
    def point_status(self, name):
        if self.method == "open_powers":
            from .families.open_powers import point_status

            return point_status(self, name)
        values = self.payload[name]
        reason = self.details.get("reasons", {}).get(name, "unavailable")
        return np.where(
            np.isnan(values), reason, np.where(np.isinf(values), "divergent", "ok")
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class PowerResult(Result):
    ordinary: np.ndarray
    connected: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        for name in self.arrays:
            if name != "times":
                object.__setattr__(self, name, readonly(getattr(self, name)))
        object.__setattr__(self, "extra", {k: readonly(v) for k, v in self.extra.items()})
        super().__post_init__()

    @property
    def payload(self):
        return {name: getattr(self, name) for name in self.arrays} | self.extra

    def status(self, quantity: str) -> str:
        statuses = self.point_status(quantity)
        return statuses[0] if np.all(statuses == statuses[0]) else "mixed"

    def se_status(self, quantity: str) -> str:
        name = quantity + "_se"
        return self.status(name) if name in self.payload else "not_applicable"


@dataclass(frozen=True, eq=False, kw_only=True)
class Estimate(PowerResult):
    kind = "estimate"
    ordinary_se: np.ndarray
    connected_se: np.ndarray
    plugin: np.ndarray
    method = POWER_METHOD
    uncertainty = "delete_draw"
    arrays = ("times", "ordinary", "connected", "ordinary_se", "connected_se", "plugin")

    def _missing_reason(self, name):
        if name.removesuffix("_se") not in ("ordinary", "connected", "deficit"):
            return "unavailable"
        minimum = (2 if name.startswith("connected") else 1) + name.endswith("_se")
        if self.retained < minimum:
            return "need_1_draw" if minimum == 1 else f"need_{minimum}_draws"
        return "unsupported_deletion" if name.endswith("_se") else "zero_denominator"


@dataclass(frozen=True, eq=False, kw_only=True)
class Prediction(PowerResult):
    kind = "prediction"

    @property
    def method(self):
        return self.details.get("model", "paired_uniform-v3a")

    uncertainty = None
    arrays = ("times", "ordinary", "connected")

    def _missing_reason(self, name):
        return "unsupported"


def _validate_state_values(name, values):
    bounded = name in (
        "populations",
        "prediction",
        "survival",
        "predicted_survival",
        "purity",
    )
    if bounded and ((values < 0).any() or (values > 1).any()):
        raise ValueError(f"Invalid probability or purity in {name}")
    nonnegative = name in ("entropy", "distance") or (
        name.startswith(("kl", "hs")) and not name.endswith("_difference")
    )
    if nonnegative and (values < 0).any():
        raise ValueError(f"Negative physical value in {name}")


def _validate_resonance(result: ResonanceResult):
    if (
        result.method == "complex_histogram"
        and result.details.get("width_normalization") != "local_mean_spacing"
    ):
        raise ValueError("Complex histograms require widths in local mean spacings")
    if (
        result.kind not in ("resonances", "resonance_prediction")
        or not result.method
        or not 0 <= result.retained <= result.attempted
        or not 0 <= result.excluded <= result.attempted - result.retained
        or not result.values
        or "times" in result.values
        or result.times.ndim != 1
        or result.times.dtype != np.float64
        or not np.isfinite(result.times).all()
    ):
        raise ValueError("Invalid resonance result")
    for name, array in result.values.items():
        if (
            not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name)
            or array.dtype.kind not in "biufc"
        ):
            raise ValueError(f"Invalid resonance field {name}")
    for name, reason in result.details.get("reasons", {}).items():
        if name not in result.values or not isinstance(reason, str) or not reason:
            raise ValueError(f"Invalid resonance reason for {name}")


def validate_result(result: Result) -> None:
    if not isinstance(
        result,
        Estimate
        | Prediction
        | DelayResult
        | StateResult
        | ResonanceResult
        | SweepResult
        | TransmissionResult
        | WidthResult,
    ):
        raise TypeError("Expected an estimate or prediction")
    ids = (result.parent_id, *result.reference_ids)
    if result.id is not None:
        ids += (result.id,)
    if not all(re.fullmatch("[0-9a-f]{64}", item) for item in ids):
        raise ValueError("Invalid record identifier")
    if (
        isinstance(result, Estimate)
        or isinstance(result, ResonanceResult)
        and result.method == "open_powers"
    ) and result.details.get("algorithm") != POWER_METHOD:
        raise ValueError("Stale spectral power. Recompute with verified measurements")
    if result._digest() != result.calculation_digest:
        raise ValueError("Result differs from the bound calculation")
    if isinstance(result, DelayResult):
        from .delay_results import validate

        return validate(result)
    if isinstance(result, TransmissionResult | SweepResult):
        kinds = (
            (
                "correlations",
                "enhancement",
                "correlations_prediction",
                "enhancement_prediction",
            )
            if isinstance(result, SweepResult)
            else ("transmission", "transmission_prediction")
        )
        if (
            result.kind not in kinds
            or not result.method
            or not 0 <= result.retained <= result.attempted
            or not 0 <= result.excluded <= result.attempted - result.retained
            or not result.values
            or "times" in result.values
            or result.times.ndim != 1
            or not result.times.size
            or result.times.dtype != np.float64
            or not np.isfinite(result.times).all()
        ):
            raise ValueError("Invalid scattering record")
        for name, values in result.values.items():
            axes = result.details["axes"][name]
            if (
                not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name)
                or values.dtype.kind not in "biufc"
                or len(axes) != values.ndim
                or (
                    "energy" in axes
                    and values.shape[axes.index("energy")] != len(result.times)
                )
            ):
                raise ValueError(f"Invalid scattering field {name}")
        return
    if isinstance(result, ResonanceResult):
        return _validate_resonance(result)
    if isinstance(result, WidthResult):
        from .families.width_statistics import validate

        return validate(result)
    if (
        result.kind not in ("estimate", "prediction")
        or result.coordinate not in ("raw", "ensemble", "fit")
        or result.unit != "1"
        or result.time_unit != ("1/E" if result.coordinate == "raw" else "1/state")
        or not 0 <= result.retained <= result.attempted
        or not 0 <= result.excluded <= result.attempted - result.retained
    ):
        raise ValueError("Incompatible units or membership")
    if (
        result.times.ndim != 1
        or not result.times.size
        or not np.isfinite(result.times).all()
    ):
        raise ValueError("Expected a finite time grid")
    shapes = {result.times.shape}
    if isinstance(result, StateResult):
        shapes.add((result.generation.dimension, result.times.size))
        if "times" in result.values or result.coordinate != "raw" or not result.values:
            raise ValueError("Expected physical population series")
    elif set(result.extra).intersection(result.arrays) or result.reference_ids:
        raise ValueError("Incompatible spectrum supplement")
    payload = result.payload
    for name, reasons in result.details.get("withheld", {}).items():
        if name not in payload or name == "times":
            raise ValueError(f"Unknown withheld series {name}")
        for reason, positions in reasons.items():
            if (
                not re.fullmatch("[a-z][a-z0-9_]*", reason)
                or reason == "ok"
                or not positions
                or min(positions) < 0
                or max(positions) >= result.times.size
                or not np.isnan(payload[name][..., positions]).all()
            ):
                raise ValueError(f"Inconsistent reason for withholding {name}")
    for name, values in payload.items():
        if (
            not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name)
            or values.dtype != np.float64
            or values.shape not in shapes
        ):
            raise ValueError(f"Invalid {name} representation")
        if name == "times":
            continue
        if name.endswith(("_se", "_spread")):
            quantity = name.rsplit("_", 1)[0]
            if (
                quantity not in payload
                or payload[quantity].shape != values.shape
                or np.isinf(values).any()
                or (values < 0).any()
                or np.isfinite(values[~np.isfinite(payload[quantity])]).any()
            ):
                raise ValueError(f"Invalid uncertainty in {name}")
        elif isinstance(result, StateResult):
            _validate_state_values(name, values)
        if isinstance(result, PowerResult):
            if np.isinf(values).any() or (values < 0).any():
                raise ValueError(f"Invalid {name} values")
            if isinstance(result, Estimate) and name in result.arrays:
                minimum = {
                    "ordinary": 1,
                    "connected": 2,
                    "ordinary_se": 2,
                    "connected_se": 3,
                    "plugin": 1,
                }[name]
                if result.retained < minimum and not np.isnan(values).all():
                    raise ValueError(f"Unsupported {name} must be withheld")
