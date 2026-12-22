import io
import json
import os
import re
import shutil
import stat
import struct
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np

from .draws import Generation, Sequence
from .records import (
    Allocation,
    Estimate,
    Observation,
    Plan,
    PowerResult,
    Prediction,
    Receipt,
    Run,
    StagedSample,
    canonical,
    validate_result,
)
from .sampling import validate_sample


def _validate_for_publication(data: StagedSample) -> None:
    validate_sample(data)
    sequences = {a.attempt: a.plan.sequence for a in data.allocations}
    environments = {}
    for receipt in data.receipts:
        sequence = sequences[receipt.attempt]
        original = environments.setdefault(sequence, receipt.environment)
        if receipt.environment != original:
            raise ValueError(
                f"Seed {sequence.master_seed}, stream {sequence.stream} requires "
                "one numerical environment across all its draws"
            )


def pool(runs) -> StagedSample:
    allocations, receipts, parents, sources = [], [], [], []
    for piece in runs:
        if not isinstance(piece, StagedSample):
            raise TypeError("Pool saved runs or complete staged samples")
        if isinstance(piece, Run):
            _verify_run(piece)
            parents.append(piece.id)
            sources.append(piece.store)
        else:
            validate_sample(piece)
            parents.extend(piece.parents)
            sources.extend(piece.sources)
        allocations.extend(piece.allocations)
        receipts.extend(piece.receipts)

    union = StagedSample(
        allocations=tuple(allocations),
        receipts=tuple(receipts),
        parents=tuple(parents),
        sources=tuple(sources),
    )
    _validate_for_publication(union)
    return union


def _run_record(data: StagedSample):
    generation = data.plan.generation
    membership = data.membership
    sequences = sorted({(seed, stream) for seed, stream, index in membership})
    sequence_id = {key: i for i, key in enumerate(sequences)}
    arrays = {
        "energies": data.energies,
        "sequence": np.array(
            [sequence_id[seed, stream] for seed, stream, index in membership], dtype="<u4"
        ),
        "index": np.array([index for seed, stream, index in membership], dtype="<u8"),
        "valid": data.valid.astype("u1"),
    }
    positions = {key: i for i, key in enumerate(membership)}
    plans = {a.attempt: a.plan for a in data.allocations}
    receipts = []
    for receipt in data.receipts:
        sequence = plans[receipt.attempt].sequence
        observations = []
        for row in receipt.observations:
            key = sequence.master_seed, sequence.stream, row.index
            observations.append(
                dict(
                    position=positions[key],
                    index=row.index,
                    status=row.status,
                    reason=row.reason,
                    fingerprint=row.fingerprint,
                    key_digest=row.key_digest,
                    frame_digest=row.frame_digest,
                    scale=row.scale,
                    residual=row.residual,
                )
            )
        receipts.append(
            dict(
                worker=receipt.worker,
                indices=receipt.indices,
                attempt=receipt.attempt,
                plan_id=receipt.plan_id,
                environment=receipt.environment,
                elapsed_ns=receipt.elapsed_ns,
                checksum=receipt.checksum,
                observations=observations,
            )
        )
    manifest = dict(
        schema="raw-spectrum-v1",
        kind="run",
        parents=data.parents,
        measurement_id=data.plan.measurement_id,
        method="complete_levels-v1",
        solver="zheev-lower-values" if generation.law == "GUE" else None,
        ordering="ascending",
        multiplicity=generation.multiplicity,
        energy_unit=generation.energy_unit,
        precision=generation.precision,
        sequences=sequences,
        membership=membership,
        attempted=len(membership),
        retained=int(arrays["valid"].sum()),
        failed=len(membership) - int(arrays["valid"].sum()),
        allocations=[asdict(a) for a in data.allocations],
        receipts=receipts,
    )
    return manifest, arrays


def _result_record(result: PowerResult):
    arrays = {name: getattr(result, name) for name in result.arrays}
    statuses = {}
    for quantity in ("ordinary", "connected"):
        statuses[quantity] = result.status(quantity)
        statuses[quantity + "_se"] = result.se_status(quantity)
    if isinstance(result, Estimate):
        statuses["plugin"] = result.status("ordinary")
    manifest = dict(
        schema="raw-spectrum-v1",
        kind="estimate" if isinstance(result, Estimate) else "prediction",
        parents=(result.parent_id,),
        reference_ids=result.reference_ids,
        membership=result.membership,
        generation=asdict(result.generation),
        method=result.method,
        environment=result.computed_with,
        calculation_digest=result.calculation_digest,
        uncertainty=result.uncertainty,
        sampling_unit="draw",
        coordinate=result.coordinate,
        window=None,
        widths=None,
        hbar=1,
        normalization=result.generation.dimension**2,
        squared_weight_sum=result.generation.dimension,
        time_unit=result.time_unit,
        unit=result.unit,
        precision="float64",
        attempted=result.attempted,
        eligible=result.retained,
        retained=result.retained,
        failed=result.failed,
        excluded=0,
        statuses=statuses,
    )
    return manifest, arrays


def _check_parent(run: Run, result: PowerResult) -> None:
    validate_result(result)
    if (
        result.parent_id != run.id
        or result.generation != run.plan.generation
        or result.membership != run.membership
        or result.retained != int(run.valid.sum())
    ):
        raise ValueError("Incompatible numerical parent or draw membership")


def _file_record(name: str, array: np.ndarray, payload: bytes) -> dict:
    if name == "energies":
        axes, unit = ("draw", "level"), "E"
    elif name in ("sequence", "index", "valid"):
        axes, unit = ("draw",), "1"
    else:
        axes, unit = ("time",), "1/E" if name == "times" else "1"
    return dict(
        role=name,
        dtype=array.dtype.str,
        shape=array.shape,
        order="C",
        axes=axes,
        unit=unit,
        length=len(payload),
        file_sha256=sha256(payload).hexdigest(),
        data_sha256=sha256(array).hexdigest(),
    )


def _encode_arrays(arrays):
    payloads = {}
    inventory = {}
    for name, array in arrays.items():
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        payloads[name] = buffer.getvalue()
        inventory[name] = _file_record(name, array, payloads[name])
    return inventory, payloads


def _decode_scalar(fields):
    if len(fields) == 1:
        tag, value = next(iter(fields.items()))
        if tag in ("u64", "u128", "i32"):
            return int(value)
        if tag == "f64":
            return struct.unpack("<d", bytes.fromhex(value))[0]
    return fields


def _read_object(directory, object_id):
    payload = (directory / "manifest.json").read_bytes()
    if sha256(payload).hexdigest() != object_id:
        raise ValueError(f"Wrong manifest for {object_id}")
    manifest = json.loads(payload, object_hook=_decode_scalar)
    if canonical(manifest) != payload or manifest["schema"] != "raw-spectrum-v1":
        raise ValueError("Unrecognized manifest encoding")
    roles = {
        "run": ("energies", "index", "sequence", "valid"),
        "prediction": Prediction.arrays,
        "estimate": Estimate.arrays,
    }[manifest["kind"]]
    inventory = manifest.pop("inventory")
    files = {"manifest.json"} | {name + ".npy" for name in roles}
    entries = {path.name for path in directory.iterdir()}
    if directory.name == object_id and ".DS_Store" in entries:
        metadata = directory / ".DS_Store"
        if stat.S_ISREG(metadata.lstat().st_mode):
            entries.remove(".DS_Store")
    if set(inventory) != set(roles) or entries != files:
        raise ValueError(f"Incomplete or foreign files for {object_id}")
    arrays = {}
    for name in roles:
        payload = (directory / (name + ".npy")).read_bytes()
        record = inventory[name]
        if (
            len(payload) != record["length"]
            or sha256(payload).hexdigest() != record["file_sha256"]
        ):
            raise ValueError(f"Damaged {name} for {object_id}")
        array = np.load(io.BytesIO(payload), allow_pickle=False)
        expected = {"index": "<u8", "sequence": "<u4", "valid": "|u1"}.get(name, "<f8")
        if array.dtype.str != expected or not array.flags.c_contiguous:
            raise ValueError(f"Wrong representation of {name}")
        if canonical(_file_record(name, array, payload)) != canonical(record):
            raise ValueError(f"Wrong data or role for {name}")
        arrays[name] = array
    return manifest, arrays


def _allocation(fields) -> Allocation:
    plan = fields["plan"]
    sequence = plan["sequence"]
    generation = Generation(**sequence["generation"])
    bound = Sequence(**(sequence | {"generation": generation}))
    spec = Plan(**(plan | {"sequence": bound, "fields": tuple(plan["fields"])}))
    return Allocation(
        spec, tuple(fields["indices"]), fields["workers"], fields["attempt"]
    )


def _receipt(fields, energies) -> Receipt:
    observations = []
    for item in fields["observations"]:
        data = item.copy()
        position = data.pop("position")
        observations.append(Observation(**data, energies=energies[position]))
    return Receipt(
        **(
            fields
            | {
                "observations": tuple(observations),
                "indices": tuple(fields["indices"]),
                "environment": tuple(map(tuple, fields["environment"])),
            }
        )
    )


def _check_ancestry(data: StagedSample, parents: tuple[Run, ...]) -> None:
    checksums = {(r.attempt, r.worker): r.checksum for r in data.receipts}
    for parent in parents:
        for receipt in parent.receipts:
            if checksums.pop((receipt.attempt, receipt.worker), None) != receipt.checksum:
                raise ValueError("Missing, repeated or altered parent contribution")


def _load(object_id: str, store: Path, ancestors: frozenset[str]):
    if not re.fullmatch("[0-9a-f]{64}", object_id) or object_id in ancestors:
        raise ValueError("Invalid or cyclic object identifier")
    manifest, arrays = _read_object(store / "objects" / object_id, object_id)
    parents = tuple(
        _load(key, store, ancestors | {object_id}) for key in manifest["parents"]
    )
    if not all(isinstance(parent, Run) for parent in parents):
        raise ValueError("Only a numerical run can be a parent")
    if manifest["kind"] == "run":
        data = Run(
            id=object_id,
            store=store,
            parents=tuple(manifest["parents"]),
            sources=tuple(parent.store for parent in parents),
            allocations=tuple(map(_allocation, manifest["allocations"])),
            receipts=tuple(_receipt(r, arrays["energies"]) for r in manifest["receipts"]),
        )
        validate_sample(data)
        _check_ancestry(data, parents)
        expected, observations = _run_record(data)
        for name, values in observations.items():
            stored = arrays[name]
            if values.shape != stored.shape or values.tobytes() != stored.tobytes():
                raise ValueError(f"Invalid row coverage in {name}")
    else:
        (parent,) = parents
        result = Estimate if manifest["kind"] == "estimate" else Prediction
        data = result(
            id=object_id,
            parent_id=parent.id,
            membership=parent.membership,
            generation=parent.plan.generation,
            retained=int(parent.valid.sum()),
            computed_with=tuple(map(tuple, manifest["environment"])),
            calculation_digest=manifest["calculation_digest"],
            **arrays,
        )
        _check_parent(parent, data)
        expected, _ = _result_record(data)
    if canonical(expected) != canonical(manifest):
        raise ValueError(f"Inconsistent manifest for {object_id}")
    return data


def load(id: str, *, store) -> Run | Estimate | Prediction:
    try:
        return _load(id, Path(store).resolve(), frozenset())
    except (KeyError, IndexError, TypeError, struct.error, OverflowError) as error:
        raise ValueError(f"Invalid record for {id}") from error


def _verify_run(run: Run) -> None:
    if not isinstance(run, Run):
        raise TypeError("A committed numerical run is required")
    validate_sample(run)
    saved = load(run.id, store=run.store)
    if (
        not isinstance(saved, Run)
        or run.parents != saved.parents
        or run.allocations != saved.allocations
        or tuple(r.checksum for r in run.receipts)
        != tuple(r.checksum for r in saved.receipts)
    ):
        raise ValueError("Numerical input differs from the saved run")


def _write_file(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _commit(stage: Path, destination: Path) -> None:
    os.rename(stage, destination)
    _sync_directory(destination.parent)


def _publish(store: Path, manifest: dict, arrays: dict) -> str:
    inventory, payloads = _encode_arrays(arrays)
    encoded = canonical(manifest | {"inventory": inventory})
    object_id = sha256(encoded).hexdigest()
    destination = store / "objects" / object_id
    if destination.exists():
        load(object_id, store=store)
        return object_id

    destination.parent.mkdir(parents=True, exist_ok=True)
    attempts = store / "attempts"
    attempts.mkdir(exist_ok=True)
    required = len(encoded) + sum(map(len, payloads.values()))
    if required > shutil.disk_usage(store).free:
        raise OSError("Insufficient storage for this record")
    attempt = attempts / uuid4().hex
    attempt.mkdir()
    stage = attempt / "stage"
    with (attempt / "publication.log").open("x", buffering=1) as log:
        print("Preparing", object_id, file=log)
        try:
            stage.mkdir()
            for name, payload in payloads.items():
                _write_file(stage / (name + ".npy"), payload)
            _write_file(stage / "manifest.json", encoded)
            _read_object(stage, object_id)
            _sync_directory(stage)
            _commit(stage, destination)
            load(object_id, store=store)
            print("Verified", object_id, file=log)
        except BaseException as error:
            print(type(error).__name__, error, file=log)
            raise
    return object_id


def save(data: StagedSample, *, store) -> Run:
    if not isinstance(data, StagedSample):
        raise TypeError("Save a complete numerical sample")
    _validate_for_publication(data)
    store = Path(store).resolve()
    if isinstance(data, Run):
        _verify_run(data)
    parents = []
    for key, source in zip(data.parents, data.sources, strict=True):
        parent = load(key, store=source)
        if not isinstance(parent, Run):
            raise ValueError("Expected a numerical parent")
        if source != store and save(parent, store=store).id != key:
            raise ValueError("Parent identity changed in transit")
        parents.append(parent)
    _check_ancestry(data, tuple(parents))
    object_id = _publish(store, *_run_record(data))
    return load(object_id, store=store)


def attach(run: Run, result: PowerResult) -> str:
    _verify_run(run)
    _check_parent(run, result)
    if result.id is not None:
        committed = load(result.id, store=run.store)
        if (
            not isinstance(committed, PowerResult)
            or committed.calculation_digest != result.calculation_digest
        ):
            raise ValueError("Result does not match its committed ID")
        return result.id
    return _publish(run.store, *_result_record(result))
