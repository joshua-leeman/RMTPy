import math
import struct
from dataclasses import KW_ONLY, asdict, dataclass
from functools import cached_property
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class Generation:
    law: str
    frame: str | None
    num_majoranas: int
    dimension: int
    sector: str
    basis: str
    multiplicity: int
    radius: float
    energy_unit: str
    precision: str
    generator: str
    distribution: str
    ordering: str
    sampler_version: int
    transform_version: int
    format_version: int

    @property
    def canonical(self) -> bytes:
        from .records import canonical

        return canonical(asdict(self))

    @cached_property
    def digest(self) -> bytes:
        return sha256(self.canonical).digest()


def unsigned(value: int, *, bits: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if not 0 <= value < 1 << bits:
        raise ValueError(f"{name} must fit an unsigned {bits}-bit integer")
    return value


def draw_index(index: int) -> int:
    index = unsigned(index, bits=64, name="index")
    if index == 0:
        raise ValueError("Draw indices start at one")
    return index


@dataclass(frozen=True)
class Sequence:
    master_seed: int
    _: KW_ONLY
    stream: int = 0
    generation: Generation | None = None

    def __post_init__(self) -> None:
        for name in ("master_seed", "stream"):
            value = unsigned(getattr(self, name), bits=128, name=name)
            object.__setattr__(self, name, value)
        if self.generation is not None:
            from .plans import validate_generation

            validate_generation(self.generation)

    def key(self, index: int, component: int) -> tuple[int, ...]:
        if self.generation is None:
            raise ValueError("Bind the sequence with plan before drawing")
        index = draw_index(index)
        component = unsigned(component, bits=32, name="component")
        allowed = (1,) if self.generation.law == "GUE" else (3, 4)
        if component not in allowed:
            raise ValueError("Incompatible draw component")
        packed = (
            struct.pack("<I", self.generation.format_version)
            + self.master_seed.to_bytes(16, "little")
            + self.stream.to_bytes(16, "little")
            + self.generation.digest
            + struct.pack("<QI", index, component)
        )
        return struct.unpack("<20I", packed)


@dataclass(frozen=True)
class Draw:
    sequence: Sequence
    index: int
    key: tuple[int, ...]
    fingerprint: str
    matrix: np.ndarray | None = None
    levels: np.ndarray | None = None
    frame_key: tuple[int, ...] | None = None


def component_digest(key: tuple[int, ...]) -> str:
    return sha256(struct.pack("<20I", *key)).hexdigest()


def level_fingerprint(levels: np.ndarray) -> str:
    digest = sha256(b"levels\0<f8\0" + struct.pack("<Q", len(levels)))
    digest.update(levels.astype("<f8", copy=False))
    return digest.hexdigest()


def matrix_fingerprint(matrix: np.ndarray) -> str:
    digest = sha256(b"lower\0<c16\0" + struct.pack("<Q", len(matrix)))
    for column in range(len(matrix)):
        lower = matrix[column:, column]
        if lower[0].imag != 0 or not np.array_equal(
            lower[1:], matrix[column, column + 1 :].conj()
        ):
            raise ValueError("GUE matrix is not Hermitian")
        digest.update(lower.astype("<c16", copy=False))
    return digest.hexdigest()


def _generator(words: tuple[int, ...]) -> np.random.Generator:
    seed = np.random.SeedSequence(entropy=words, pool_size=4)
    return np.random.Generator(np.random.PCG64DXSM(seed))


def draw(sequence: Sequence, *, index: int) -> Draw:
    generation = sequence.generation
    if generation is None:
        raise ValueError("Bind the sequence with plan before drawing")
    index = draw_index(index)
    dimension, radius = generation.dimension, generation.radius

    if generation.law == "GUE":
        from .ensembles.gue import build_gue_matrix

        key = sequence.key(index, 1)
        sigma = radius / 2 / math.sqrt(2 * dimension)
        matrix = np.empty((dimension, dimension), dtype=np.complex128, order="F")
        build_gue_matrix(matrix, np.float64, sigma, _generator(key))
        return Draw(sequence, index, key, matrix_fingerprint(matrix), matrix=matrix)

    key = sequence.key(index, 3)
    uniform = _generator(key).random(dimension // 2)
    pairs = (uniform - 0.5) * (2 * radius)
    pairs.sort()
    levels = np.repeat(pairs, 2)
    return Draw(
        sequence,
        index,
        key,
        level_fingerprint(levels),
        levels=levels,
        frame_key=sequence.key(index, 4),
    )
