from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..draws import Draw, Sequence, draw_index
from ..records import canonical, digest, environment

if TYPE_CHECKING:
    from .base_simulation import Simulation, SimulationManifest


def physical_inputs(value):
    if isinstance(value, dict):
        is_ensemble = "seed" in value and "stream" in value
        return {
            key: physical_inputs(item)
            for key, item in value.items()
            if not (is_ensemble and key in {"seed", "stream"})
        }
    if isinstance(value, list):
        return [physical_inputs(item) for item in value]
    return value


def array_identity(values: np.ndarray) -> dict:
    return {
        "shape": list(values.shape),
        "dtype": values.dtype.str,
        "sha256": sha256(np.ascontiguousarray(values)).hexdigest(),
    }


def measurement(simulation: Simulation, manifest: SimulationManifest) -> dict:
    generation = simulation._rmg.sequence.generation
    settings = {
        "method": "family-summary-v2",
        "energy_unit": generation.energy_unit,
        "generation": asdict(generation),
        "configuration": manifest.aggregation_configuration,
        "precision": manifest.dtype,
    }
    compound = getattr(simulation, "compound", None)
    if compound is not None:
        settings["contacts"] = compound.physical_contacts
    return settings


def probes(simulation: Simulation) -> dict:
    fields = {}
    for data in simulation:
        axes = {}
        for name in (
            "times",
            "energies",
            "physical_separations",
            "epsilon_over_d",
            "reference_energies",
            "form_factors",
            "form_factor_standard_errors",
            "bin_edges",
            "first_indices",
            "second_indices",
        ):
            values = getattr(data, name, None)
            if isinstance(values, np.ndarray):
                axes[name] = array_identity(values)
        if hasattr(data, "normalization_reference_digest"):
            axes["normalization"] = data.normalization_reference_digest
        if hasattr(data, "energy_index") and hasattr(data, "transmission_coefficients"):
            axes["transmissions"] = array_identity(data.transmission_coefficients)
        if axes:
            fields[data.to_path.as_posix()] = axes
    if hasattr(simulation, "energies"):
        fields["energies"] = array_identity(simulation.energies)
    if hasattr(simulation, "energy_routes"):
        fields["routes"] = [array_identity(route) for route in simulation.energy_routes]
    reference = getattr(simulation, "resonance_reference", None)
    if reference is not None:
        fields["reference"] = digest(reference.manifest.rng)
    return fields


def origin(sequence: Sequence) -> dict:
    return {
        "seed": sequence.master_seed,
        "stream": sequence.stream,
        "generation": asdict(sequence.generation),
        "environment": dict(environment()),
        "draws": [],
    }


def record_draw(draw: Draw) -> dict:
    row = {
        "index": draw.index,
        "key": list(draw.key),
        "fingerprint": draw.fingerprint,
    }
    if draw.frame_key is not None:
        row["frame_key"] = list(draw.frame_key)
        row["frame_fingerprint"] = draw.frame_fingerprint
    if draw.coefficient_fingerprint is not None:
        row["coefficient_fingerprint"] = draw.coefficient_fingerprint
    return row


def _fingerprint(value: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
        raise ValueError("Invalid component fingerprint")


def validate_membership(manifest: SimulationManifest, first: Sequence) -> None:
    records = manifest.rng["sequences"]
    if not records or manifest.rng["failures"]:
        raise ValueError("Only completed samples can contribute")
    previous = None
    total = 0
    generation = first.generation
    context_keys = dict(environment()).keys()
    component = {"Poisson": 3, "SYK": 2}.get(generation.law, 1)
    for record in records:
        sequence = Sequence(
            record["seed"], stream=record["stream"], generation=generation
        )
        name = sequence.master_seed, sequence.stream
        if previous is None and sequence != first:
            raise ValueError("The first sequence does not match the configuration")
        if previous is not None and name <= previous:
            raise ValueError("Repeated or unordered sequence")
        previous = name
        if canonical(record["generation"]) != generation.canonical:
            raise ValueError("Wrong generation law")
        context = record["environment"]
        if context.keys() != context_keys or not all(
            isinstance(v, str) for v in context.values()
        ):
            raise ValueError("Missing numerical environment")
        last = 0
        for row in record["draws"]:
            index = draw_index(row["index"])
            if index <= last or canonical(row["key"]) != canonical(
                sequence.key(index, component)
            ):
                raise ValueError("Overlapping, out-of-order or foreign observation")
            _fingerprint(row["fingerprint"])
            if component == 2:
                _fingerprint(row["coefficient_fingerprint"])
            if component == 3:
                if canonical(row["frame_key"]) != canonical(sequence.key(index, 4)):
                    raise ValueError("Wrong Poisson frame key")
                if (
                    manifest.simulation_class.__name__ != "SpectralStatisticsSimulation"
                    or row["frame_fingerprint"] is not None
                ):
                    _fingerprint(row["frame_fingerprint"])
            last = index
            total += 1
        if not last:
            raise ValueError("A bound sequence requires observations")
    parameters = manifest.configuration["parameters"]
    if total != parameters["realizs"]:
        raise ValueError("Incomplete realization coverage")
    assigned = (
        [row["index"] for row in records[0]["draws"]] if len(records) == 1 else None
    )
    if canonical(assigned) != canonical(parameters["indices"]):
        raise ValueError("Observed draws do not match the assigned indices")


def validate_counts(data, count: int) -> None:
    if data.realizs != count:
        raise ValueError(f"`{data.file_name}` has wrong realization count.")
    if hasattr(data, "group_counts"):
        q, r = divmod(count, data.jackknife_blocks)
        expected = q + (np.arange(data.jackknife_blocks) < r)
        if not np.array_equal(data.group_counts, expected):
            raise ValueError("Inconsistent jackknife group counts")


def merge_membership(manifests) -> tuple[list[dict], list[tuple[int, int]]]:
    groups = {}
    measurement_id = None
    for source, manifest in enumerate(manifests):
        identity = manifest.rng["measurement"], manifest.rng["probes"]
        if measurement_id is not None and identity != measurement_id:
            raise ValueError("Incompatible measurement, preparation or probe values")
        measurement_id = identity
        for position, record in enumerate(manifest.rng["sequences"]):
            key = (record["seed"], record["stream"])
            groups.setdefault(key, []).append(
                (record["draws"][0]["index"], source, position, record)
            )

    order = []
    merged = []
    for name in sorted(groups):
        pieces = sorted(groups[name])
        combined = dict(pieces[0][3], draws=[])
        for start, source, position, record in pieces:
            if record["environment"] != combined["environment"]:
                raise ValueError("Conflicting environments for one sequence")
            if combined["draws"] and start <= combined["draws"][-1]["index"]:
                raise ValueError("Overlapping or interleaved realization ranges")
            combined["draws"].extend(record["draws"])
            order.append((source, position))
        merged.append(deepcopy(combined))
    return merged, order


def payload_hash(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or invalid payload {path.name}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sample_digest(manifest: SimulationManifest) -> str:
    return digest(
        {
            "settings": manifest.configuration,
            "dtype": manifest.dtype,
            "inputs": manifest.rng,
            "payloads": manifest.execution["payloads"],
            "distributed": manifest.execution.get("distributed"),
            "aggregation": manifest.execution.get("aggregation"),
        }
    )


def verify_payloads(manifest: SimulationManifest, directory: Path) -> None:
    if not manifest.execution.get("payloads") or manifest.execution.get(
        "sample_digest"
    ) != sample_digest(manifest):
        raise ValueError("The measurement or input evidence changed")
    for name, expected in manifest.execution["payloads"].items():
        path = directory / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or path.resolve() != directory.resolve() / name
        ):
            raise ValueError("Unexpected payload path")
        if payload_hash(path) != expected:
            raise ValueError(f"Foreign or changed payload {name}")
