import json
import math
import os
import platform
import re
import struct
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .draws import Generation, Sequence

type Membership = tuple[tuple[int, int, int], ...]
type Environment = tuple[tuple[str, str], ...]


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


@dataclass(frozen=True)
class Plan:
    sequence: Sequence
    experiment: str = "spectra"
    fields: tuple[str, ...] = ("energies",)
    coordinate: str = "raw"

    @property
    def generation(self) -> Generation:
        return self.sequence.generation

    @property
    def dimension(self) -> int:
        return self.generation.dimension

    @property
    def row_bytes(self) -> int:
        return 8 * self.dimension

    @property
    def measurement_id(self) -> str:
        return digest(
            {
                "method": "complete_levels-v1",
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

    @property
    def valid(self) -> bool:
        return self.reason == "ok"

    def __post_init__(self):
        object.__setattr__(self, "energies", readonly(self.energies))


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
    def valid(self) -> np.ndarray:
        return readonly(np.array([row.valid for row in self.rows]))


@dataclass(frozen=True, eq=False, kw_only=True)
class Run(StagedSample):
    id: str
    store: Path


@dataclass(frozen=True, eq=False, kw_only=True)
class PowerResult:
    parent_id: str
    membership: Membership
    generation: Generation
    retained: int
    times: np.ndarray
    ordinary: np.ndarray
    connected: np.ndarray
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
        return self.attempted - self.retained

    def __post_init__(self):
        for name in self.arrays:
            object.__setattr__(self, name, readonly(getattr(self, name)))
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
                "environment": self.computed_with,
                "arrays": {
                    name: sha256(getattr(self, name)).hexdigest() for name in self.arrays
                },
            }
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class Estimate(PowerResult):
    ordinary_se: np.ndarray
    connected_se: np.ndarray
    plugin: np.ndarray
    method = "power-v1"
    uncertainty = "delete_draw"
    arrays = ("times", "ordinary", "connected", "ordinary_se", "connected_se", "plugin")

    def status(self, quantity: str) -> str:
        minimum, reason = {
            "ordinary": (1, "need_1_draw"),
            "connected": (2, "need_2_draws"),
        }[quantity]
        return "ok" if self.retained >= minimum else reason

    def se_status(self, quantity: str) -> str:
        minimum = {"ordinary": 2, "connected": 3}[quantity]
        return "ok" if self.retained >= minimum else f"need_{minimum}_draws"


@dataclass(frozen=True, eq=False, kw_only=True)
class Prediction(PowerResult):
    method = "paired_uniform-v1"
    uncertainty = None
    arrays = ("times", "ordinary", "connected")

    def status(self, quantity: str) -> str:
        return "ok"

    def se_status(self, quantity: str) -> str:
        return "not_applicable"


def validate_result(result: PowerResult) -> None:
    if not isinstance(result, Estimate | Prediction):
        raise TypeError("Expected a power estimate or prediction")
    if not re.fullmatch("[0-9a-f]{64}", result.parent_id) or (
        result.id is not None and not re.fullmatch("[0-9a-f]{64}", result.id)
    ):
        raise ValueError("Invalid record identifier")
    if result._digest() != result.calculation_digest:
        raise ValueError("Result differs from the bound calculation")
    if (
        result.coordinate != "raw"
        or result.unit != "1"
        or result.time_unit != "1/E"
        or result.reference_ids != ()
        or not 0 <= result.retained <= result.attempted
    ):
        raise ValueError("Incompatible units, reference or membership")
    if isinstance(result, Prediction) and result.generation.frame != "GSE":
        raise ValueError("Expected paired uniform levels")
    if (
        result.times.ndim != 1
        or not result.times.size
        or not np.isfinite(result.times).all()
    ):
        raise ValueError("Expected a finite time grid")
    for name in result.arrays:
        values = getattr(result, name)
        if values.dtype != np.float64 or values.shape != result.times.shape:
            raise ValueError(f"Invalid {name} representation")
        if name == "times":
            continue
        if name.endswith("_se"):
            supported = result.se_status(name[:-3]) == "ok"
        elif name == "plugin":
            supported = result.retained > 0
        else:
            supported = result.status(name) == "ok"
        if supported and (not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError(f"Invalid {name} values")
        if not supported and not np.isnan(values).all():
            raise ValueError(f"Unsupported {name} must be withheld")
