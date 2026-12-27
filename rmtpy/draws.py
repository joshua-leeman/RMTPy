import struct
from dataclasses import KW_ONLY, asdict, dataclass, replace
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


@dataclass(frozen=True)
class FixedGeneration(Generation):
    matrix_hex: str

    @cached_property
    def matrix(self):
        return np.frombuffer(bytes.fromhex(self.matrix_hex), dtype="<c16").reshape(
            self.dimension, self.dimension
        )


@dataclass(frozen=True)
class SYKGeneration(Generation):
    q: int
    is_even_parity: bool
    interaction_strength: float

    @cached_property
    def model(self):
        from .ensembles import SYK

        return SYK(
            num_majoranas=self.num_majoranas,
            q=self.q,
            is_even_parity=self.is_even_parity,
            interaction_strength=self.interaction_strength,
            dtype=self.precision,
        )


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
    """Identify an indexed family of random inputs.

    master_seed and stream are unsigned 128-bit integers. Draw from the bound
    sequence on the returned plan. A positive index names one realization. Reusing
    the same inputs across settings pairs the observations.
    """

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
        allowed = {"Poisson": (3, 4), "SYK": (2,)}.get(self.generation.law, (1,))
        if component not in allowed:
            raise ValueError("Incompatible draw component")
        return component_key(
            self.master_seed, self.stream, self.generation.digest, index, component
        )


def component_key(
    seed: int, stream: int, digest: bytes, index: int, component: int
) -> tuple[int, ...]:
    seed = unsigned(seed, bits=128, name="seed")
    stream = unsigned(stream, bits=128, name="stream")
    index = unsigned(index, bits=64, name="index")
    component = unsigned(component, bits=32, name="component")
    if component not in range(1, 6) or (component == 5) != (index == 0):
        raise ValueError("Only fixed preparation uses index zero")
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ValueError("Expected a SHA-256 digest")
    packed = (
        struct.pack("<I", 1)
        + seed.to_bytes(16, "little")
        + stream.to_bytes(16, "little")
        + digest
        + struct.pack("<QI", index, component)
    )
    return struct.unpack("<20I", packed)


class DrawError(RuntimeError):
    def __init__(self, index: int, reason: str):
        self.index = index
        self.reason = reason
        super().__init__(index, reason)


@dataclass(frozen=True)
class Draw:
    sequence: Sequence
    index: int
    key: tuple[int, ...]
    fingerprint: str
    matrix: np.ndarray | None = None
    levels: np.ndarray | None = None
    frame_key: tuple[int, ...] | None = None
    frame_fingerprint: str | None = None
    coefficient_fingerprint: str | None = None


def component_digest(key: tuple[int, ...]) -> str:
    return sha256(struct.pack("<20I", *key)).hexdigest()


def vector_fingerprint(name: bytes, values: np.ndarray) -> str:
    dtype = values.dtype.newbyteorder("<")
    digest = sha256(
        name + b"\0" + dtype.str.encode() + b"\0" + struct.pack("<Q", len(values))
    )
    digest.update(values.astype(dtype, copy=False))
    return digest.hexdigest()


def level_fingerprint(levels: np.ndarray) -> str:
    return vector_fingerprint(b"levels", levels)


def matrix_fingerprint(matrix: np.ndarray) -> str:
    dtype = matrix.dtype.newbyteorder("<")
    digest = sha256(
        b"lower\0" + dtype.str.encode() + b"\0" + struct.pack("<Q", len(matrix))
    )
    for column in range(len(matrix)):
        lower = matrix[column:, column]
        if (
            not np.isfinite(lower).all()
            or lower[0].imag != 0
            or not np.array_equal(lower[1:], matrix[column, column + 1 :].conj())
        ):
            raise ValueError("Expected a finite Hermitian matrix")
        digest.update(np.ascontiguousarray(lower, dtype=dtype))
    return digest.hexdigest()


def _generator(words: tuple[int, ...]) -> np.random.Generator:
    seed = np.random.SeedSequence(entropy=words, pool_size=4)
    return np.random.Generator(np.random.PCG64DXSM(seed))


def draw(
    sequence: Sequence, *, index: int, frame: bool = False, out: np.ndarray | None = None
) -> Draw:
    """Construct one indexed input from a bound sequence.

    Use a positive unsigned 64-bit index. Return a Draw with its input identity.
    For generated matrices, optional out must own writable Fortran-contiguous D ×
    D storage of the required dtype. The Draw references that buffer. Poisson
    returns levels alone or, with frame=True, also an independent matrix whose
    eigenvectors define the frame. Levels alone and a fixed delay matrix forbid
    out. A fixed matrix admits only index 1.

    Reject an unbound sequence, an inappropriate frame or an incompatible buffer.
    """
    from .ensembles import MATRIX_BUILDERS
    from .plans import normal_scale

    generation = sequence.generation
    if generation is None:
        raise ValueError("Bind the sequence before drawing")
    index = draw_index(index)
    dimension, radius = generation.dimension, generation.radius
    precision = np.dtype(generation.precision)
    law = generation.law
    if isinstance(generation, FixedGeneration):
        if (
            index != 1
            or frame
            or out is not None
            or sequence.master_seed
            or sequence.stream
        ):
            raise ValueError(
                "A supplied Hamiltonian has one observation and no random stream"
            )
        matrix = generation.matrix.copy(order="F")
        return Draw(
            sequence, index, sequence.key(index, 1), matrix_fingerprint(matrix), matrix
        )
    if law == "Poisson":
        key = sequence.key(index, 3)
        frame_key = sequence.key(index, 4)
        count = dimension // generation.multiplicity
        uniform = _generator(key).random(count, precision.type)
        energies = (uniform - 0.5) * (2 * radius)
        energies.sort()
        if not np.isfinite(energies).all():
            raise ValueError("Nonfinite Poisson levels")
        levels = np.repeat(energies, generation.multiplicity)
        evidence = Draw(
            sequence,
            index,
            key,
            level_fingerprint(levels),
            levels=levels,
            frame_key=frame_key,
        )
        if not frame:
            if out is not None:
                raise ValueError("Levels alone require no matrix")
            return evidence
        law = generation.frame
        matrix_key = frame_key
    else:
        if frame:
            raise ValueError("Only Poisson has an independent frame")
        matrix_key = sequence.key(index, 2 if law == "SYK" else 1)

    real = law == "GOE" or (
        isinstance(generation, SYKGeneration) and generation.model.dyson_index == 1
    )
    dtype = precision if real else np.dtype(precision.char.upper())
    shape = (dimension, dimension)
    if out is None:
        out = np.empty(shape, dtype, order="F")
    if (
        out.shape != shape
        or out.dtype != dtype
        or not out.flags.f_contiguous
        or not out.flags.writeable
        or not out.flags.owndata
    ):
        raise ValueError("Require owned, writable native column-major matrix storage")

    rng = _generator(matrix_key)
    coefficients = None
    if isinstance(generation, SYKGeneration):
        coefficients = generation.model.fill_matrix(out, rng)
    else:
        sigma = normal_scale(law, radius, dimension)
        MATRIX_BUILDERS[law](out, precision.type, sigma, rng)
    fingerprint = matrix_fingerprint(out)
    if frame:
        return replace(evidence, matrix=out, frame_fingerprint=fingerprint)
    return Draw(
        sequence,
        index,
        matrix_key,
        fingerprint,
        matrix=out,
        coefficient_fingerprint=vector_fingerprint(b"coefficients", coefficients)
        if coefficients is not None
        else None,
    )


def check_input(draw: Draw, plan) -> None:
    if draw.sequence != plan.sequence:
        raise ValueError("Draw does not belong to this plan")
    generation = plan.generation
    dimension = generation.dimension
    law = generation.law
    component = {"Poisson": 3, "SYK": 2}.get(law, 1)
    if draw.key != plan.sequence.key(draw.index, component):
        raise ValueError("Incompatible component key")
    if (law == "SYK") != (draw.coefficient_fingerprint is not None):
        raise ValueError("Missing or unexpected coefficient evidence")
    precision = np.dtype(generation.precision)
    if law == "Poisson":
        levels = draw.levels
        if (
            levels is None
            or levels.shape != (dimension,)
            or levels.dtype != precision
            or draw.frame_key != plan.sequence.key(draw.index, 4)
            or level_fingerprint(levels) != draw.fingerprint
            or not np.isfinite(levels).all()
            or np.any(levels[:-1] > levels[1:])
            or np.max(np.abs(levels)) > generation.radius
            or generation.multiplicity == 2
            and not np.array_equal(levels[::2], levels[1::2])
        ):
            raise ValueError("Missing or changed Poisson levels")
        if plan.experiment == "spectra":
            if draw.matrix is not None or draw.frame_fingerprint is not None:
                raise ValueError("Spectra require Poisson levels only")
            return
    elif any(
        x is not None for x in (draw.levels, draw.frame_key, draw.frame_fingerprint)
    ):
        raise ValueError("Unexpected levels or frame")

    real = (generation.frame or law) == "GOE" or generation.basis == "real-Majorana"
    dtype = precision if real else np.dtype(precision.char.upper())
    matrix = draw.matrix
    fingerprint = draw.frame_fingerprint if law == "Poisson" else draw.fingerprint
    if (
        matrix is None
        or matrix.shape != (dimension, dimension)
        or matrix.dtype != dtype
        or not matrix.flags.f_contiguous
        or not matrix.flags.owndata
        or not matrix.flags.writeable
        or matrix_fingerprint(matrix) != fingerprint
        or isinstance(generation, FixedGeneration)
        and not np.array_equal(matrix, generation.matrix)
    ):
        raise ValueError(f"Missing or changed {law} input")
