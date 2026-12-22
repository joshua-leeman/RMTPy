from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real

import attrs
import numpy as np
from scipy.sparse import csc_array, issparse

from .draws import Generation, SYKGeneration, component_key, unsigned
from .records import canonical


def _generation(ensemble) -> Generation:
    from .plans import generation_for, validate_generation

    if isinstance(ensemble, Generation):
        validate_generation(ensemble)
        return ensemble
    return generation_for(ensemble)


def _labels(values, count: int) -> tuple[str, ...]:
    if values is None:
        return tuple(str(index) for index in range(count))
    if isinstance(values, (str, set, dict)):
        raise TypeError("Expected an ordered sequence of channel labels")
    labels = tuple(values)
    if (
        len(labels) != count
        or any(type(label) is not str or not label.strip() for label in labels)
        or len(set(labels)) != count
    ):
        raise ValueError("Each physical channel requires one unique, nonempty label")
    return labels


def _owned(values: np.ndarray) -> np.ndarray:
    return np.frombuffer(values.tobytes(), values.dtype).reshape(values.shape)


def _symmetry(generation: Generation) -> int:
    if isinstance(generation, SYKGeneration):
        return generation.model.dyson_index
    return {"GOE": 1, "GSE": 4}.get(generation.frame or generation.law, 2)


def _partner(columns, generation: Generation):
    if isinstance(generation, SYKGeneration):
        basis = generation.model.majorana_fermion_basis
        charge = basis.charge_conjugation_unitary[basis.parity_block_slice]
        return charge @ columns.conj()
    upper, lower = np.split(columns.conj(), 2)
    return np.concatenate((-lower, upper))


@dataclass(frozen=True, eq=False, slots=True)
class Contacts:
    labels: tuple[str, ...]
    norms: np.ndarray
    orthogonal: bool
    real: bool
    preserves_antiunitary: bool | None
    _record: str
    _columns: np.ndarray | csc_array
    _rows: np.ndarray | None
    _dimension: int
    _dtype: np.dtype

    @property
    def channels(self) -> int:
        return len(self.labels)

    @property
    def record(self) -> dict:
        return json.loads(self._record)

    def column(self, channel: int) -> np.ndarray:
        index = unsigned(channel, bits=64, name="channel")
        if index >= self.channels:
            raise IndexError("Physical channel index out of range")
        if self._rows is not None:
            column = np.zeros(self._dimension, self._columns.dtype)
            column[self._rows[index]] = self._columns[index]
            return column
        if issparse(self._columns):
            return self._columns[:, index : index + 1].toarray().ravel()
        return self._columns[:, index]

    @property
    def matrix(self) -> np.ndarray:
        if self._rows is not None:
            columns = np.zeros((self._dimension, self.channels), self._dtype)
            columns[self._rows, np.arange(self.channels)] = self._columns
            return columns
        if issparse(self._columns):
            return self._columns.toarray()
        return self._columns


def _orthogonal(columns, norms, tolerance):
    if issparse(columns):
        inverse = np.divide(1, norms, out=np.zeros_like(norms), where=norms > 0)
        unit = columns.multiply(inverse)
        gram = (unit.conj().T @ unit).tocoo()
        return bool(np.all(np.abs(gram.data[gram.row != gram.col]) <= tolerance))
    unit = np.divide(columns, norms, out=np.zeros_like(columns), where=norms > 0)
    for start in range(0, len(norms), 64):
        block = unit[:, start : start + 64]
        gram = block.conj().T @ unit
        row = np.arange(len(gram))
        gram[row, row + start] = 0
        if np.any(np.abs(gram) > tolerance):
            return False
    return True


def _opening_symmetry(columns, rows, generation, tolerance):
    beta = _symmetry(generation)
    if beta == 2:
        return None
    if rows is not None:
        if beta == 1:
            return True
        strengths = np.zeros(generation.dimension)
        strengths[rows] = np.abs(columns)
        upper, lower = np.split(strengths, 2)
        return np.array_equal(upper, lower)
    if beta == 1 and np.isrealobj(columns):
        return True
    data = columns.data if issparse(columns) else columns
    scale = np.max(np.abs(data), initial=0.0)
    if scale == 0:
        return True
    columns = columns / scale
    transformed = columns.conj() if beta == 1 else _partner(columns, generation)
    if issparse(columns):
        opening = columns @ columns.conj().T
        error = opening - transformed @ transformed.conj().T
        scale = np.max(np.abs(opening.data), initial=0.0)
        return bool(np.all(np.abs(error.data) <= tolerance * scale))
    for start in range(0, len(columns), 64):
        block = slice(start, start + 64)
        opening = columns[block] @ columns.conj().T
        rotated = transformed[block] @ transformed.conj().T
        if not np.allclose(opening, rotated, rtol=tolerance, atol=tolerance):
            return False
    return True


def _bind(generation, columns, *, labels, model, rows=None, **metadata) -> Contacts:
    count = columns.shape[-1]
    labels = _labels(labels, count)
    record = {
        "model": model,
        "basis": generation.basis,
        "sector": generation.sector,
        "unit": "sqrt(E)",
        "shape": [generation.dimension, count],
        "labels": list(labels),
        "dtype": columns.dtype.str,
        **metadata,
    }
    dtype = np.dtype(np.dtype(generation.precision).char.upper())
    if rows is not None:
        record.update(basis_rows=rows.tolist(), amplitudes=columns.tolist())
        rows = _owned(rows)
        columns = _owned(columns)
        data = columns
    elif issparse(columns):
        columns = columns.tocsc(copy=True)
        columns.sort_indices()
        record.update(
            column_starts=columns.indptr.tolist(),
            basis_rows=columns.indices.tolist(),
            amplitudes=columns.data.tobytes().hex(),
        )
        columns.data = _owned(columns.data)
        columns.indices = _owned(columns.indices)
        columns.indptr = _owned(columns.indptr)
        data = columns.data
    else:
        columns = _owned(columns)
        data = columns
        record["amplitudes"] = data.tobytes().hex()
    if not np.all(np.isfinite(data)):
        raise ValueError("Contact amplitudes must be finite")
    with np.errstate(over="ignore", under="ignore"):
        effective = data.astype(dtype, copy=False)
    if (
        not np.isfinite(effective).all()
        or np.any((effective.real == 0) & (data.real != 0))
        or np.any((effective.imag == 0) & (data.imag != 0))
    ):
        raise ValueError("Contact amplitudes outside native precision")
    tolerance = 128 * np.finfo(columns.dtype).eps
    promoted = columns.astype(
        np.complex128 if np.iscomplexobj(columns) else np.float64, copy=False
    )
    if rows is not None:
        norms = np.abs(columns)
    elif issparse(columns):
        norms = np.zeros(count)
        occupied = np.diff(columns.indptr) != 0
        starts = columns.indptr[:-1][occupied]
        norms[occupied] = np.hypot.reduceat(np.abs(promoted.data), starts)
    else:
        norms = np.hypot.reduce(np.abs(promoted), axis=0)
    if not np.isfinite(norms).all():
        raise ValueError("Channel norms exceed binary64 range")
    orthogonal = rows is not None or _orthogonal(promoted, norms, tolerance)
    symmetry = _opening_symmetry(promoted, rows, generation, tolerance)
    return Contacts(
        labels,
        _owned(norms),
        orthogonal,
        not np.any(data.imag),
        symmetry,
        json.dumps(record, allow_nan=False),
        columns,
        rows,
        generation.dimension,
        dtype,
    )


def _from_compound(compound, generation, labels):
    from .compounds import SYKCompoundEnsemble

    if _generation(compound.ensemble) != generation:
        raise ValueError("Compound and requested generation differ")
    if compound.normalized_from is not None:
        profile = np.asarray(compound.normalized_from)
        if (
            profile.shape != compound.couplings.shape
            or profile.dtype.kind not in "iuf"
            or not np.isfinite(profile).all()
            or np.any(profile < 0)
            or not np.any(profile > 0)
        ):
            raise ValueError("Invalid original coupling profile")
        expected = profile / np.max(profile)
        if not np.allclose(
            compound.couplings,
            expected * np.max(compound.couplings),
            rtol=8 * np.finfo(float).eps,
            atol=0,
        ):
            raise ValueError("Couplings differ from the recorded profile")
    paired = compound.symmetry_preserving_contacts and _symmetry(generation) == 4
    metadata = dict(
        model=compound.channel_model,
        labels=labels,
        fermions=compound.num_free_complex_fermions,
        strengths=compound.couplings.tolist(),
        normalized_from=compound.normalized_from,
        symmetry_preserving=compound.symmetry_preserving_contacts,
        partners=[i ^ 1 for i in range(compound.num_open_channels)] if paired else None,
    )
    if isinstance(compound, SYKCompoundEnsemble):
        compound.validate_channels()
        masks = compound.channel_occupation_masks.tolist()
        if paired:
            full = (1 << (generation.num_majoranas // 2)) - 1
            seen = set()
            realized = []
            for mask in masks:
                if mask in seen:
                    continue
                seen.update((mask, mask ^ full))
                realized.extend((mask, mask ^ full))
                if len(realized) == len(masks):
                    break
        elif compound.symmetry_preserving_contacts and _symmetry(generation) == 1:
            realized = None
        else:
            realized = masks
        bound = _bind(
            generation,
            compound.conjugated_coupling_matrix.conj().T,
            candidate_occupations=masks,
            occupations=realized,
            **metadata,
        )
    else:
        bound = _bind(
            generation,
            compound.couplings,
            rows=compound._basis_contact_indices,
            **metadata,
        )
    if paired and not bound.preserves_antiunitary:
        raise ValueError("Opening violates requested Kramers symmetry")
    return bound


def _kramers_pairs(columns, generation, partners):
    if _symmetry(generation) != 4:
        raise ValueError("Explicit Kramers partners require a symplectic sector")
    indices = [unsigned(value, bits=64, name="partner") for value in partners]
    if sorted(indices) != list(range(columns.shape[1])):
        raise ValueError("Specify one Kramers partner per channel")
    for index, other in enumerate(indices):
        if other == index or indices[other] != index:
            raise ValueError("Kramers partners must form disjoint pairs")
        if index < other and not np.array_equal(
            _partner(columns[:, index], generation), columns[:, other]
        ):
            raise ValueError("Channel strengths or phases violate the Kramers assignment")
    return indices


def prepare(
    spec, *, ensemble, frame=None, labels=None, partners=None, unit="sqrt(E)"
) -> Contacts:
    from .compounds import CompoundEnsemble

    generation = _generation(ensemble)
    if unit != "sqrt(E)" or frame not in (None, generation.basis):
        raise ValueError("Contacts require sqrt(E) in the Hamiltonian basis")
    if isinstance(spec, CompoundEnsemble):
        if partners is not None:
            raise ValueError("Compound already specifies the physical pairing")
        return _from_compound(spec, generation, labels)
    if isinstance(spec, Contacts):
        spec = spec.record
    if isinstance(spec, dict):
        if labels is not None or partners is not None:
            raise ValueError(
                "A bound contact record already specifies its labels and pairing"
            )
        return _restore(spec, generation)
    columns = np.asarray(spec)
    if (
        columns.ndim != 2
        or columns.shape[0] != generation.dimension
        or not columns.shape[1]
        or columns.dtype.kind not in "fciu"
        or columns.dtype.itemsize > (16 if columns.dtype.kind == "c" else 8)
    ):
        raise ValueError("Expected a nonempty numerical D by C contact matrix")
    if columns.dtype.kind in "iu" or columns.dtype.itemsize < 4:
        columns = columns.astype(np.float64)
    if partners is not None:
        indices = _kramers_pairs(columns, generation, partners)
        return _bind(generation, columns, labels=labels, model="matrix", partners=indices)
    return _bind(generation, columns, labels=labels, model="matrix")


def validate_multipliers(contacts: Contacts, multipliers) -> None:
    for value in multipliers:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("Contact multipliers must be real")
        multiplier = float(value)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            scaled = contacts.norms * abs(multiplier)
            native = scaled.astype(contacts._dtype.type(0).real.dtype)
        if not np.isfinite(native).all() or (
            multiplier != 0 and np.any((native == 0) & (contacts.norms > 0))
        ):
            raise ValueError(
                "Effective coupling amplitudes must be finite in native precision"
            )


def _output(values, out, vectors=None):
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Nonfinite contact calculation")
    if out is None:
        return values
    if (
        out.shape != values.shape
        or out.dtype != values.dtype
        or not out.flags.writeable
        or (vectors is not None and np.shares_memory(out, vectors))
    ):
        raise ValueError("Expected disjoint writable native contact output")
    np.copyto(out, values)
    return out


def project(vectors: np.ndarray, contacts: Contacts, *, out=None) -> np.ndarray:
    if (
        vectors.ndim != 2
        or vectors.shape[0] != contacts._dimension
        or vectors.dtype.kind not in "fc"
    ):
        raise ValueError("Expected eigenvectors in columns of the Hamiltonian basis")
    columns = contacts._columns
    if contacts._rows is not None:
        result = vectors[contacts._rows, :].T.conj()
        result *= columns
    else:
        result = (columns.conj().T @ vectors).conj().T
    return _output(result.astype(contacts._dtype, copy=False), out, vectors)


def opening(contacts: Contacts, *, out=None, dtype=None) -> np.ndarray:
    dtype = contacts._dtype if dtype is None else np.dtype(dtype)
    if dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError("Expected complex single or double precision")
    columns = contacts._columns.astype(dtype, copy=False)
    if contacts._rows is not None:
        result = np.zeros((contacts._dimension, contacts._dimension), dtype)
        result[contacts._rows, contacts._rows] = np.abs(columns) ** 2
    else:
        result = columns @ columns.conj().T
        if issparse(result):
            result = result.toarray()
    return _output(result, out)


def normalize_compound_profile(source):
    from .compounds import CompoundEnsemble

    compound = CompoundEnsemble.create(source)
    maximum = float(np.max(compound.couplings, initial=0.0))
    if maximum == 0:
        raise ValueError("An all-zero coupling profile cannot be mean-normalized.")
    shape = compound.couplings / maximum
    target = math.sqrt(compound.ensemble.spectral_radius)
    target_maximum = target / float(np.mean(shape))
    if math.isclose(maximum, target_maximum, rel_tol=8 * np.finfo(float).eps):
        couplings = compound.couplings.copy()
    else:
        couplings = shape * target_maximum
    original = compound.normalized_from
    if original is None or not np.array_equal(couplings, compound.couplings):
        original = tuple(compound.couplings.tolist())
    return attrs.evolve(compound, couplings=couplings, normalized_from=original)


def _haar_spec(generation, channels, law, seed, stream):
    channels = unsigned(channels, bits=64, name="channels")
    seed = unsigned(seed, bits=128, name="seed")
    stream = unsigned(stream, bits=128, name="stream")
    if not 1 <= channels <= generation.dimension:
        raise ValueError("An orthonormal frame requires 1 <= C <= D")
    if law not in ("orthogonal", "unitary", "symplectic"):
        raise ValueError("Unknown Haar frame law")
    if law == "symplectic" and (channels % 2 or _symmetry(generation) != 4):
        raise ValueError("Symplectic frames require paired channels and a Kramers basis")
    spec = dict(
        law=law,
        channels=channels,
        dimension=generation.dimension,
        basis=generation.basis,
        sector=generation.sector,
        version=1,
    )
    key = component_key(seed, stream, sha256(canonical(spec)).digest(), 0, 5)
    return dict(**spec, seed=seed, stream=stream, key=list(key))


def _frame_contacts(generation, frame, spec, strengths, labels):
    count = spec["channels"]
    strengths = np.ones(count) if strengths is None else np.asarray(strengths)
    if (
        strengths.dtype.kind not in "iuf"
        or strengths.shape != (count,)
        or not np.isfinite(strengths).all()
        or np.any(strengths < 0)
    ):
        raise ValueError("Require one nonnegative finite strength per channel")
    strengths = strengths.astype(np.float64)
    if not np.allclose(
        frame.conj().T @ frame, np.eye(count), rtol=0, atol=128 * np.finfo(float).eps
    ):
        raise ValueError("Expected orthonormal Haar frame")
    partners = None
    if spec["law"] == "orthogonal" and not np.isrealobj(frame):
        raise ValueError("Expected real orthogonal frame")
    if spec["law"] == "symplectic":
        if not np.array_equal(frame[:, 1::2], _partner(frame[:, ::2], generation)):
            raise ValueError("Expected adjacent Kramers partners")
        if not np.array_equal(strengths[::2], strengths[1::2]):
            raise ValueError("Kramers partners require equal strengths")
        partners = [i ^ 1 for i in range(count)]
    return _bind(
        generation,
        frame * strengths,
        labels=labels,
        model="fixed-haar",
        preparation=spec,
        frame=frame.tobytes().hex(),
        strengths=strengths.tolist(),
        partners=partners,
    )


def haar(
    *,
    ensemble,
    channels: int,
    law: str,
    seed: int,
    stream: int = 0,
    strengths=None,
    labels=None,
) -> Contacts:
    generation = _generation(ensemble)
    spec = _haar_spec(generation, channels, law, seed, stream)
    rng = np.random.Generator(
        np.random.PCG64DXSM(np.random.SeedSequence(spec["key"], pool_size=4))
    )
    shape = (generation.dimension, spec["channels"])
    if law == "symplectic":
        frame = np.empty(shape, complex)
        for index in range(0, shape[1], 2):
            column = rng.normal(size=shape[0]) + 1j * rng.normal(size=shape[0])
            earlier = frame[:, :index]
            for _ in range(2):
                column -= earlier @ (earlier.conj().T @ column)
            frame[:, index] = column / np.linalg.norm(column)
            frame[:, index + 1] = _partner(frame[:, index], generation)
    else:
        gaussian = rng.normal(size=shape)
        if law == "unitary":
            gaussian = gaussian + 1j * rng.normal(size=shape)
        frame, triangular = np.linalg.qr(gaussian)
        diagonal = np.diag(triangular)
        frame *= diagonal / np.abs(diagonal)
    return _frame_contacts(generation, frame, spec, strengths, labels)


def _restore(record, generation):
    from .compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
    from .plans import ensemble_for

    try:
        model = record["model"]
        labels = record["labels"]
        count = len(labels)
        shape = (generation.dimension, count)
        if model in ("matrix", "fixed-haar"):
            name = "frame" if model == "fixed-haar" else "amplitudes"
            dtype = record["dtype"]
            if dtype not in {
                "<f2",
                "<f4",
                "<f8",
                "<c8",
                "<c16",
                ">f2",
                ">f4",
                ">f8",
                ">c8",
                ">c16",
            }:
                raise ValueError("Invalid contact dtype")
            columns = np.frombuffer(bytes.fromhex(record[name]), dtype).reshape(shape)
            if model == "matrix":
                bound = prepare(
                    columns,
                    ensemble=generation,
                    labels=labels,
                    partners=record.get("partners"),
                )
            else:
                prep = record["preparation"]
                spec = _haar_spec(
                    generation, count, prep["law"], prep["seed"], prep["stream"]
                )
                bound = _frame_contacts(
                    generation, columns, spec, record["strengths"], labels
                )
        else:
            factory = {
                "SYK": SYKCompoundEnsemble,
                "Poisson": PoissonCompoundEnsemble,
            }.get(generation.law, CompoundEnsemble)
            fermions = record["fermions"]
            compound = factory(
                ensemble=ensemble_for(generation),
                num_open_channels=count if fermions is None else None,
                num_free_complex_fermions=fermions,
                couplings=record["strengths"],
                normalized_from=record["normalized_from"],
                symmetry_preserving_contacts=record["symmetry_preserving"],
                channel_model=model,
            )
            bound = _from_compound(compound, generation, labels)
        if canonical(record) != canonical(bound.record):
            raise ValueError("Inconsistent physical contact evidence")
        return bound
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid physical contact record") from exc
