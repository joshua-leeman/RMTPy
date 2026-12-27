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

from .draws import FixedGeneration, Generation, Sequence, SYKGeneration
from .records import (
    Allocation,
    AmplitudePlan,
    DelayPlan,
    DelayResult,
    Estimate,
    Observation,
    Plan,
    Prediction,
    Receipt,
    ResonancePlan,
    ResonanceResult,
    Result,
    Run,
    StagedSample,
    StateResult,
    SweepPlan,
    SweepResult,
    TransmissionPlan,
    TransmissionResult,
    WidthPlan,
    WidthResult,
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


def _solver(plan):
    if isinstance(plan, ResonancePlan):
        return plan.solver
    law = plan.generation
    if law.law == "Poisson" and plan.experiment == "spectra":
        return None
    real = (law.frame or law.law) == "GOE" or (
        isinstance(law, SYKGeneration) and law.model.dyson_index == 1
    )
    single = law.precision == "float32"
    solver = (
        ("ssyev" if single else "dsyev") if real else ("cheev" if single else "zheev")
    )
    vectors = plan.experiment != "spectra" and not (
        isinstance(plan, DelayPlan) and plan.route == "open"
    )
    return solver + "-lower-" + ("vectors" if vectors else "values")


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
    if data.plan.experiment == "states":
        for name in ("populations", "norm_error", "leakage"):
            arrays[name] = np.stack([getattr(row, name) for row in data.rows])
    if data.plan.experiment == "widths":
        arrays["intensity"] = data.intensity
    if data.plan.stores_centers:
        arrays["evidence"] = np.stack([row.evidence for row in data.rows])
    if isinstance(data.plan, ResonancePlan):
        arrays["poles"] = data.poles
        arrays["evidence"] = np.stack([row.evidence for row in data.rows])
    if isinstance(data.plan, DelayPlan):
        arrays["packed"] = data.packed
        arrays["evidence"] = np.stack([row.evidence for row in data.rows])
    if isinstance(data.plan, AmplitudePlan):
        arrays["amplitudes"] = data.amplitudes
        arrays["evidence"] = np.stack([row.evidence for row in data.rows])
    if isinstance(data.plan, SweepPlan):
        _, unique = np.unique(data.plan.routes, return_index=True)
        for name in ("amplitudes", "evidence"):
            values = arrays[name]
            arrays[name] = np.ascontiguousarray(
                values.reshape(len(membership), -1, values.shape[-1])[:, unique]
            )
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
                    frame_fingerprint=row.frame_fingerprint,
                    coefficient_fingerprint=row.coefficient_fingerprint,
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
        schema="indexed-v3",
        kind="run",
        parents=data.parents,
        measurement_id=data.plan.measurement_id,
        method=data.plan.experiment,
        solver=_solver(data.plan),
        time_unit="1/E",
        hbar=1,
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
    if data.plan.experiment == "widths":
        manifest.update(
            selection="ascending-energy-indices",
            eigenbasis="native-LAPACK-columns",
            projection="native-vectors-physical-columns",
            intensity_unit="E",
            total="incoherent",
        )
    if data.plan.stores_centers:
        manifest.update(evidence="physical_centers_high_then_low")
    if isinstance(data.plan, ResonancePlan):
        manifest.update(
            closed_multiplicity=generation.multiplicity,
            ordering="algebraic-poles-by-opening",
            storage_precision="complex128,float64",
            energies="first-opening-centers",
            evidence=data.plan.evidence_names,
            valid="all-openings-solved",
            width="-2 Im z",
        )
    else:
        manifest.update(
            storage_precision="float64",
            ordering="ascending",
            multiplicity=generation.multiplicity,
            block_index=tuple(
                j // generation.multiplicity for j in range(generation.dimension)
            ),
        )
    if isinstance(data.plan, DelayPlan):
        from .families.delays import EVIDENCE, REASONS, ROUTES, equation_names

        valid = arrays["evidence"][..., 0] == 0
        manifest.update(
            probes=data.plan.energies,
            probe_unit=generation.energy_unit,
            route=data.plan.route,
            absorption=0.0,
            contact_digest=sha256(data.plan.contact_record.encode()).hexdigest(),
            evidence=EVIDENCE,
            reasons=REASONS,
            routes=ROUTES,
            equations=equation_names(arrays["evidence"]),
            valid="draw eigensystem and projection; point valid iff reason=0",
            attempted_points=valid.size,
            retained_points=valid.sum(axis=0).tolist(),
            packing="real diagonal then upper pairs (real,imaginary) in lexicographic order",
            convention="B=mW, L=EI-H+iBB†/2, Q=X†X",
            basis=data.plan.contacts.labels,
        )
    if isinstance(data.plan, AmplitudePlan):
        from .families.transmission import EVIDENCE, REASONS, RECOVERY, ROUTES

        manifest.update(
            slots=data.plan.slots,
            probes=data.plan.energies
            if isinstance(data.plan, TransmissionPlan)
            else data.plan.binding["energies"],
            evidence=EVIDENCE,
            reasons=REASONS,
            routes=ROUTES,
            contact_digest=sha256(data.plan.contact_record.encode()).hexdigest(),
            recovery=RECOVERY,
            amplitude_axes="outgoing,incoming",
            background="identity",
            absorption=0.0,
            storage_precision="complex128,float64",
            probe_unit=generation.energy_unit,
        )
    if isinstance(data.plan, SweepPlan):
        manifest.update(
            absorption=data.plan.loss,
            shift=data.plan.binding["shift"],
            probe_routes=data.plan.routes.tolist(),
            probe_order="signed request, conjugate second",
            unique_probes=[(m, z.real, z.imag) for m, z in data.plan.probes],
        )
    return manifest, arrays


def _result_record(result: Result):
    manifest = dict(
        schema="indexed-v3",
        kind=result.kind,
        family="delays"
        if isinstance(result, DelayResult)
        else "sweep"
        if isinstance(result, SweepResult)
        else "transmission"
        if isinstance(result, TransmissionResult)
        else "resonances"
        if isinstance(result, ResonanceResult)
        else "widths"
        if isinstance(result, WidthResult)
        else "states"
        if isinstance(result, StateResult)
        else "spectra",
        parents=(result.parent_id, *result.reference_ids),
        reference_ids=result.reference_ids,
        membership=result.membership,
        generation=asdict(result.generation),
        method=result.method,
        environment=result.computed_with,
        calculation_digest=result.calculation_digest,
        uncertainty=result.uncertainty,
        sampling_unit="draw",
        coordinate=result.coordinate,
        details=result.details,
        hbar=1,
        time_unit=result.time_unit,
        unit=result.unit,
        precision="float64",
        attempted=result.attempted,
        retained=result.retained,
        failed=result.failed,
        excluded=result.excluded,
    )
    if isinstance(
        result, DelayResult | ResonanceResult | TransmissionResult | SweepResult
    ):
        manifest["precision"] = "per-field"
    return manifest, result.payload


def check_reference(run, reference):
    p = run.plan
    if (
        not isinstance(reference, Run)
        or reference.store != run.store
        or not isinstance(reference.plan, SweepPlan)
    ):
        raise ValueError("Supply a saved sweep in the same store")
    q = reference.plan
    if (
        p.generation != q.generation
        or p.contact_record != q.contact_record
        or p.center != q.center
        or p.loss != q.loss
        or p.binding["shift"] != q.binding["shift"]
        or p.multipliers != q.multipliers
    ):
        raise ValueError("Incompatible reference preparation, center or loss")


def _check_sweep(run, result):
    from .families.transmission import validate_support
    from .inference.ordered import _independent
    from .plans import require_slots

    plan, details = run.plan, result.details
    enhancement = result.kind.startswith("enhancement")
    prediction = result.kind.endswith("_prediction")
    name = "directions" if enhancement else "pairs"
    selection = tuple(map(tuple, details.get(name, ())))
    require_slots(plan, selection, enhancement)
    if (
        details.get("measurement_id") != plan.measurement_id
        or details.get("center") != plan.center
        or details.get("loss") != plan.loss
        or details.get("gap_unit") != plan.units
        or details.get("channels") != plan.contacts.channels
        or not np.array_equal(
            result.times, details.get("multipliers" if enhancement else "gaps")
        )
        or (not enhancement and tuple(details["multipliers"]) != plan.multipliers)
        or len(result.reference_ids) > 1
    ):
        raise ValueError("Foreign physical sweep or selection")
    if prediction:
        if result.reference_ids or details.get("shift") != plan.binding["shift"]:
            raise ValueError("Unexpected reference or shift")
        return
    if (
        tuple(details["gaps"]) != plan.gaps
        or tuple(details["multipliers"]) != plan.multipliers
        or tuple(map(tuple, details["slots"])) != plan.slots
    ):
        raise ValueError("Changed measured probes or slots")
    source = run
    independent = False
    if result.reference_ids:
        source = load(result.reference_ids[0], store=run.store)
        check_reference(run, source)
        require_slots(source.plan, selection, enhancement)
        independent = _independent(run, source, enhancement)
        if details.get("contrast") is None:
            raise ValueError("Expected a reference contrast")
    if details.get("pairing") != (
        "independent" if independent else "matched"
    ) or details.get("reference_attempted") != len(source.rows):
        raise ValueError("Incompatible reference cohort")
    validate_support(run, result, source)


def _check_parent(run: Run, result: Result) -> None:
    validate_result(result)
    if (
        result.parent_id != run.id
        or result.generation != run.plan.generation
        or result.membership != run.membership
        or isinstance(result, DelayResult) != isinstance(run.plan, DelayPlan)
        or isinstance(result, SweepResult) != isinstance(run.plan, SweepPlan)
        or isinstance(result, TransmissionResult)
        != isinstance(run.plan, TransmissionPlan)
        or isinstance(result, ResonanceResult) != isinstance(run.plan, ResonancePlan)
    ):
        raise ValueError("Incompatible numerical parent or draw membership")
    if isinstance(result, DelayResult):
        from .delay_results import check_parent

        check_parent(run, result)
    if isinstance(result, ResonanceResult) and "opening" in result.details:
        from .families.resonances import opening

        i = result.details["opening"]
        if (
            type(i) is not int
            or not 0 <= i < len(run.plan.multipliers)
            or result.details.get("multiplier") != run.plan.multipliers[i]
            or result.details.get("channel_count") != run.plan.contacts.channels
        ):
            raise ValueError("Incompatible opening or channel count")
        ref = result.details.get("reference_id")
        if ref is not None:
            if not isinstance(ref, str) or not re.fullmatch("[0-9a-f]{64}", ref):
                raise ValueError("Invalid normalization identifier")
            source, _ = _read_object(run.store / "objects" / ref, ref)
            if (
                result.method != "resonance_histogram"
                or result.details.get("observable") != "widths"
                or source["family"] != "resonances"
                or source["kind"] != "resonance_prediction"
                or source["method"] != "weisskopf"
                or tuple(source["parents"]) != (run.id,)
                or source["details"]["opening"] != i
            ):
                raise ValueError("Incompatible normalization source")
        available = sum(opening(row, i).valid for row in run.rows)
    else:
        available = int(run.valid.sum())
    if result.retained + result.excluded != available:
        raise ValueError("Incompatible retained draw count for numerical parent")
    if isinstance(result, SweepResult | TransmissionResult) and not result.kind.endswith(
        "_prediction"
    ):
        from .families.transmission import probe_counts

        if canonical(result.details.get("probe_counts")) != canonical(probe_counts(run)):
            raise ValueError("Inconsistent scattering probe counts")
    if isinstance(result, SweepResult):
        _check_sweep(run, result)
    if isinstance(result, TransmissionResult):
        if result.kind == "transmission":
            from .families.transmission import validate_support
            from .inference.transmission import _independent

            if (
                not np.array_equal(result.times, run.plan.energies)
                or len(result.reference_ids) > 1
            ):
                raise ValueError("Incompatible probe energies or reference")
            source = run
            if result.reference_ids:
                source = load(result.reference_ids[0], store=run.store)
                if not isinstance(source, Run):
                    raise ValueError("Expected a transmission reference")
            independent = source is not run and _independent(run, source)
            if result.details["pairing"] != ("independent" if independent else "matched"):
                raise ValueError("Inconsistent transmission pairing")
            validate_support(run, result, source)
        if result.kind == "transmission_prediction":
            i = result.details["opening"]
            if (
                type(i) is not int
                or not 0 <= i < len(run.plan.multipliers)
                or result.details["multiplier"] != run.plan.multipliers[i]
                or result.values["T"].shape
                != (len(result.times), run.plan.contacts.channels)
            ):
                raise ValueError("Incompatible prediction opening")
        elif result.values["T"].shape != (
            2,
            len(run.plan.multipliers),
            len(result.times),
            run.plan.contacts.channels,
        ):
            raise ValueError("Incompatible transmission shape")
    if isinstance(result, StateResult) and (
        run.plan.experiment != "states"
        or result.details.get("initial") != run.plan.initial
        or not np.array_equal(result.times, run.plan.times)
    ):
        raise ValueError("Incompatible preparation or physical times")
    if isinstance(result, WidthResult):
        from .families.width_statistics import check_selection

        check_selection(run, result)


def _file_record(name: str, array: np.ndarray, payload: bytes, manifest) -> dict:
    if manifest.get("family") in ("delays", "resonances", "transmission", "sweep"):
        details = manifest["details"]
        axes = details.get("axes", {}).get(
            name, tuple(f"axis{i}" for i in range(array.ndim))
        )
        unit = details.get("units", {}).get(name, manifest["unit"])
        if name == "times":
            axes, unit = (
                (
                    (
                        "gap"
                        if manifest["kind"].startswith("correlations")
                        else "multiplier"
                    )
                    if manifest["family"] == "sweep"
                    else "energy"
                    if manifest["family"] in ("transmission", "delays")
                    else "time",
                ),
                manifest["time_unit"],
            )
    elif (
        manifest["kind"] == "run"
        and manifest["method"] in ("correlations", "enhancement")
        and name in ("amplitudes", "evidence")
    ):
        axes = ("draw", "probe", "slot" if name == "amplitudes" else "diagnostic")
        unit = "1" if name == "amplitudes" else "per-field"
    elif (
        manifest["kind"] == "run"
        and manifest["method"] == "transmission"
        and name in ("amplitudes", "evidence")
    ):
        axes = (
            "draw",
            "multiplier",
            "energy",
            "slot" if name == "amplitudes" else "diagnostic",
        )
        unit = "1" if name == "amplitudes" else "per-field"
    elif (
        manifest["kind"] == "run"
        and manifest["method"] == "delays"
        and name in ("packed", "evidence")
    ):
        axes = (
            "draw",
            "multiplier",
            "energy",
            "component" if name == "packed" else "diagnostic",
        )
        unit = "1/E" if name == "packed" else "per-field"
    elif manifest["kind"] == "run" and name == "poles":
        axes, unit = ("draw", "opening", "pole"), "E"
    elif manifest.get("method") == "spectra" and name == "evidence":
        axes, unit = ("draw", "center_component"), "E"
    elif manifest["kind"] == "run" and name == "evidence":
        axes, unit = ("draw", "opening", "pole", "diagnostic"), "per-field"
    elif name == "energies":
        axes, unit = ("draw", "level"), "E"
    elif manifest["kind"] == "run" and name == "intensity":
        axes, unit = ("draw", "strength", "state", "channel"), "E"
    elif manifest["kind"] == "run" and name == "populations":
        axes, unit = ("draw", "basis", "time"), "1"
    elif manifest["kind"] == "run" and name in ("norm_error", "leakage"):
        axes, unit = ("draw", "time"), "1"
    elif manifest.get("family") == "widths":
        if name == "edges":
            axes, unit = ("edge",), manifest["unit"]
        elif name == "counts":
            axes, unit = ("bin",), "1"
        elif "mean" in name or name == "scale_se":
            axes, unit = ("series",), "E"
        else:
            axes, unit = ("bin",), "1/E" if manifest["unit"] == "E" else "1"
    elif array.ndim == 2:
        axes, unit = ("basis", "time"), "1"
    elif name in ("sequence", "index", "valid"):
        axes, unit = ("draw",), "1"
    else:
        axes, unit = ("time",), manifest["time_unit"] if name == "times" else "1"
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


def _encode_arrays(arrays, manifest):
    payloads = {}
    inventory = {}
    for name, array in arrays.items():
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        payloads[name] = buffer.getvalue()
        inventory[name] = _file_record(name, array, payloads[name], manifest)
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
    if not stat.S_ISDIR(directory.lstat().st_mode) or not stat.S_ISREG(
        (directory / "manifest.json").lstat().st_mode
    ):
        raise ValueError("Require a local object directory and regular manifest")
    payload = (directory / "manifest.json").read_bytes()
    if sha256(payload).hexdigest() != object_id:
        raise ValueError(f"Wrong manifest for {object_id}")
    manifest = json.loads(payload, object_hook=_decode_scalar)
    if canonical(manifest) != payload or manifest["schema"] != "indexed-v3":
        raise ValueError("Unrecognized manifest encoding")
    inventory = manifest.pop("inventory")
    roles = set(inventory)
    if not all(re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name) for name in roles):
        raise ValueError("Invalid array role")
    if manifest["kind"] == "run":
        roles = {"energies", "index", "sequence", "valid"}
        if manifest["method"] == "widths":
            roles.add("intensity")
        if (
            manifest["method"] == "spectra"
            and manifest.get("evidence") == "physical_centers_high_then_low"
        ):
            roles.add("evidence")
        if manifest["method"] == "delays":
            roles.update(("packed", "evidence"))
        if manifest["method"] == "resonances":
            roles.update(("poles", "evidence"))
        if manifest["method"] in ("transmission", "correlations", "enhancement"):
            roles.update(("amplitudes", "evidence"))
        if manifest["method"] == "states":
            roles.update(("populations", "norm_error", "leakage"))
    files = {"manifest.json"} | {name + ".npy" for name in roles}
    entries = {path.name for path in directory.iterdir()}
    if directory.name == object_id and ".DS_Store" in entries:
        metadata = directory / ".DS_Store"
        if stat.S_ISREG(metadata.lstat().st_mode):
            entries.remove(".DS_Store")
    if set(inventory) != set(roles) or entries != files:
        raise ValueError(f"Incomplete or foreign files for {object_id}")
    if any(not stat.S_ISREG((directory / name).lstat().st_mode) for name in files):
        raise ValueError("Expected regular object members")
    arrays = {}
    for name in sorted(roles):
        payload = (directory / (name + ".npy")).read_bytes()
        record = inventory[name]
        if (
            len(payload) != record["length"]
            or sha256(payload).hexdigest() != record["file_sha256"]
        ):
            raise ValueError(f"Damaged {name} for {object_id}")
        array = np.load(io.BytesIO(payload), allow_pickle=False)
        expected = {"index": "<u8", "sequence": "<u4", "valid": "|u1"}.get(name, "<f8")
        if manifest.get("family") == "widths" and name == "counts":
            expected = "<i8"
        if manifest.get("family") in ("delays", "resonances", "transmission", "sweep"):
            expected = record["dtype"]
        elif manifest["kind"] == "run" and name in ("poles", "amplitudes"):
            expected = "<c16"
        if array.dtype.str != expected or not array.flags.c_contiguous:
            raise ValueError(f"Wrong representation of {name}")
        if canonical(_file_record(name, array, payload, manifest)) != canonical(record):
            raise ValueError(f"Wrong data or role for {name}")
        arrays[name] = array
    return manifest, arrays


def _allocation(fields) -> Allocation:
    plan = fields["plan"]
    sequence = plan["sequence"]
    kind = {"SYK": SYKGeneration, "fixed": FixedGeneration}.get(
        sequence["generation"]["law"], Generation
    )
    generation = kind(**sequence["generation"])
    bound = Sequence(**(sequence | {"generation": generation}))
    plan_type = Plan
    if plan["experiment"] == "widths":
        plan_type = WidthPlan
        plan = plan | {
            name: tuple(plan[name]) for name in ("states", "channels", "multipliers")
        }
    if plan["experiment"] == "delays":
        plan_type = DelayPlan
        plan = plan | {key: tuple(plan[key]) for key in ("energies", "multipliers")}
    if plan["experiment"] == "resonances":
        plan_type = ResonancePlan
        plan = plan | {"multipliers": tuple(plan["multipliers"])}
    if plan["experiment"] in ("correlations", "enhancement"):
        plan_type = SweepPlan
        plan = (
            plan
            | {k: tuple(plan[k]) for k in ("gaps", "multipliers")}
            | {k: tuple(map(tuple, plan[k])) for k in ("pairs", "directions", "slots")}
        )
    if plan["experiment"] == "transmission":
        plan_type = TransmissionPlan
        plan = (
            plan
            | {key: tuple(plan[key]) for key in ("energies", "multipliers", "columns")}
            | {"pairs": tuple(map(tuple, plan["pairs"]))}
        )
    spec = plan_type(
        **(
            plan
            | {
                "sequence": bound,
                "fields": tuple(plan["fields"]),
                "times": tuple(plan["times"]),
            }
        )
    )
    return Allocation(
        spec, tuple(fields["indices"]), fields["workers"], fields["attempt"]
    )


def _receipt(fields, arrays) -> Receipt:
    observations = []
    for item in fields["observations"]:
        data = item.copy()
        position = data.pop("position")
        payload = {
            name: arrays[name][position]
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
            )
            if name in arrays
        }
        observations.append(Observation(**data, **payload))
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
        allocations = tuple(map(_allocation, manifest["allocations"]))
        if (
            allocations
            and allocations[0].plan.measurement_id != manifest["measurement_id"]
        ):
            raise ValueError(
                "Incompatible measurement. Remeasure verified inputs into a new parent"
            )
        expanded = arrays.copy()
        if allocations and isinstance(allocations[0].plan, SweepPlan):
            routes = allocations[0].plan.routes
            for name in ("amplitudes", "evidence"):
                expanded[name] = arrays[name][:, routes]
        data = Run(
            id=object_id,
            store=store,
            parents=tuple(manifest["parents"]),
            sources=tuple(parent.store for parent in parents),
            allocations=allocations,
            receipts=tuple(_receipt(r, expanded) for r in manifest["receipts"]),
        )
        _validate_for_publication(data)
        _check_ancestry(data, parents)
        expected, observations = _run_record(data)
        for name, values in observations.items():
            stored = arrays[name]
            if values.shape != stored.shape or values.tobytes() != stored.tobytes():
                raise ValueError(f"Invalid row coverage in {name}")
    else:
        parent, *references = parents
        parameters = dict(
            id=object_id,
            parent_id=parent.id,
            reference_ids=tuple(r.id for r in references),
            membership=parent.membership,
            generation=parent.plan.generation,
            retained=manifest["retained"],
            coordinate=manifest["coordinate"],
            time_unit=manifest["time_unit"],
            details=manifest["details"],
            computed_with=tuple(map(tuple, manifest["environment"])),
            calculation_digest=manifest["calculation_digest"],
        )
        if manifest["family"] == "widths":
            data = WidthResult(
                **parameters,
                edges=arrays.pop("edges"),
                unit=manifest["unit"],
                values=arrays,
                method=manifest["method"],
                kind=manifest["kind"],
            )
        elif manifest["family"] in (
            "states",
            "delays",
            "resonances",
            "transmission",
            "sweep",
        ):
            result = {
                "states": StateResult,
                "delays": DelayResult,
                "resonances": ResonanceResult,
                "transmission": TransmissionResult,
                "sweep": SweepResult,
            }[manifest["family"]]
            data = result(
                unit=manifest["unit"],
                **parameters,
                times=arrays.pop("times"),
                values=arrays,
                method=manifest["method"],
                kind=manifest["kind"],
            )
        else:
            result = Estimate if manifest["kind"] == "estimate" else Prediction
            series = {name: arrays.pop(name) for name in result.arrays}
            data = result(**parameters, **series, extra=arrays)
        _check_parent(parent, data)
        expected, _ = _result_record(data)
    if canonical(expected) != canonical(manifest):
        raise ValueError(f"Inconsistent manifest for {object_id}")
    return data


def load(id: str, *, store) -> Run | Result:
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
    inventory, payloads = _encode_arrays(arrays, manifest)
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
    """Publish a validated row sample and reopen it as a Run.

    Verify the allocations, receipts and ancestry. Saving a derived sample may also
    copy its numerical parents into this store. Invalid or conflicting provenance
    stops publication. This operation persists realization data.
    """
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


def attach(run: Run, result: Result) -> str:
    _verify_run(run)
    _check_parent(run, result)
    for key in result.reference_ids:
        reference = load(key, store=run.store)
        if (
            not isinstance(reference, Run)
            or reference.plan.generation != run.plan.generation
        ):
            raise ValueError("Incompatible reference run")
    if result.id is not None:
        committed = load(result.id, store=run.store)
        if (
            not isinstance(committed, Result)
            or committed.calculation_digest != result.calculation_digest
        ):
            raise ValueError("Result does not match its committed ID")
        return result.id
    return _publish(run.store, *_result_record(result))
