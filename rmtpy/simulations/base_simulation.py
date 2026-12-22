import json
import os
import re
from collections.abc import Callable, Iterator
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import SupportsIndex, cast, override

import attrs
import numpy as np

from ..conversion import (
    AttrsFields,
    SourceDict,
    canonicalize_source_dict,
    is_source_dict,
    to_key_of_registry,
)
from ..draws import Draw, Sequence, draw_index
from ..ensembles import RandomMatrixEnsemble
from ..ensembles.base_ensemble import ENSEMBLE_REGISTRY
from ..naming import insert_underscores, to_path
from ..records import digest, environment
from ..sampling import ordered_indices
from ..serialization import import_rmtpy_object, json_value, unwrap_json_value
from .base_data import Data
from .enums import ExecutionState
from .realizations import (
    measurement,
    merge_membership,
    origin,
    payload_hash,
    physical_inputs,
    probes,
    record_draw,
    sample_digest,
    validate_counts,
    validate_membership,
    verify_payloads,
)
from .theory_lifecycle import (
    finalize_theory,
    prepare_transmission_theory,
    supports_theory,
    theory_is_complete,
    validate_transmission_contribution,
)

REALIZATIONS_METADATA: dict[str, str] = {"dir_name": "realizs", "latex_name": "R"}

DEFAULT_OUTPUT_ROOT: Path = Path("outputs")

MANIFEST_FILE_NAME: str = "manifest.json"

JOB_OUTPUT_DIRECTORY_PATTERN: re.Pattern[str] = re.compile(r"job_(?P<index>\d+)_outputs")


def read_utc_time() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class SimulationManifest:
    configuration: SourceDict = attrs.field(
        converter=deepcopy,
        validator=is_source_dict,
        repr=False,
    )
    rng: dict[str, object] = attrs.field(
        converter=deepcopy,
        validator=attrs.validators.deep_mapping(
            key_validator=attrs.validators.instance_of(str),
            mapping_validator=attrs.validators.instance_of(dict),
        ),
        repr=False,
    )
    dtype: dict[str, str] = attrs.field(
        converter=deepcopy,
        validator=attrs.validators.deep_mapping(
            key_validator=attrs.validators.instance_of(str),
            value_validator=attrs.validators.instance_of(str),
            mapping_validator=attrs.validators.instance_of(dict),
        ),
        repr=False,
    )
    execution: dict[str, object] = attrs.field(
        factory=cast(Callable[..., dict[str, object]], dict),
        converter=deepcopy,
        validator=attrs.validators.deep_mapping(
            key_validator=attrs.validators.instance_of(str),
            mapping_validator=attrs.validators.instance_of(dict),
        ),
        repr=False,
    )

    @classmethod
    def create_manifest_from_path(cls, path: str | Path) -> SimulationManifest:
        manifest_text = Path(path).read_text(encoding="utf-8")
        manifest = cast(dict[str, object], json.loads(manifest_text))
        if set(manifest) != {"configuration", "rng", "dtype", "execution"}:
            raise ValueError("Manifest fields do not match the required structure.")

        return SimulationManifest(
            configuration=cast(SourceDict, manifest["configuration"]),
            rng=cast(dict[str, object], manifest["rng"]),
            dtype=cast(dict[str, str], manifest["dtype"]),
            execution=cast(dict[str, object], manifest["execution"]),
        )

    @property
    def aggregation_configuration(self) -> SourceDict:
        from ..compounds.base_compound import COMPOUND_REGISTRY

        configuration = deepcopy(self.configuration)
        parameters = cast(dict[str, object], configuration["parameters"])
        if isinstance(parameters.get("compound"), dict):
            parameters["compound"] = canonicalize_source_dict(
                cast(SourceDict, parameters["compound"]), registry=COMPOUND_REGISTRY
            )
        normalized_parameters = cast(dict[str, object], physical_inputs(parameters))
        del normalized_parameters["realizs"], normalized_parameters["indices"]
        normalized_parameters.pop("compute_theory", None)

        return {
            "module": cast(str, configuration["module"]),
            "type": cast(str, configuration["type"]),
            "parameters": normalized_parameters,
        }

    @property
    def simulation_class(self) -> type[Simulation]:
        module_name = cast(str, self.configuration["module"])
        class_name = cast(str, self.configuration["type"])
        simulation_class = import_rmtpy_object(class_name, module_name=module_name)
        if not isinstance(simulation_class, type):
            raise ValueError("Imported object is not a type.")
        if not issubclass(simulation_class, Simulation):
            raise ValueError("Imported class is not a Simulation.")

        return simulation_class

    def create_simulation(
        self,
        *,
        realizs: int | None = None,
        indices: tuple[int, ...] | None = None,
        compute_theory: bool | None = None,
        sequence: Sequence | None = None,
    ) -> Simulation:
        parameters = deepcopy(cast(dict[str, object], self.configuration["parameters"]))
        simulation_fields = cast(AttrsFields, attrs.fields(self.simulation_class))

        allowed_inputs = {field.name for field in simulation_fields if field.init}
        missing_inputs = allowed_inputs - set(parameters)
        unexpected_parameters = set(parameters) - allowed_inputs
        if missing_inputs:
            raise ValueError(f"Missing parameters: `{tuple(sorted(missing_inputs))}`")
        if unexpected_parameters:
            raise ValueError(
                "Saved simulation configuration contains unexpected fields "
                + f"{tuple(sorted(unexpected_parameters))}.",
            )

        if realizs is not None:
            parameters["realizs"] = realizs

        if indices is not None or realizs is not None:
            parameters["indices"] = list(indices) if indices is not None else None
        if compute_theory is not None and "compute_theory" in parameters:
            parameters["compute_theory"] = compute_theory
        if sequence is not None:
            ensemble = parameters.get("ensemble")
            if ensemble is None:
                ensemble = parameters["compound"]["parameters"]["ensemble"]
            ensemble["parameters"].update(
                seed=sequence.master_seed, stream=sequence.stream
            )

        simulation_arguments = {}
        for field in simulation_fields:
            if not field.init:
                continue

            unwrapped_parameter = unwrap_json_value(parameters[field.name])
            if not isinstance(unwrapped_parameter, dict):
                simulation_arguments[field.name] = unwrapped_parameter
                continue

            source = cast(SourceDict, unwrapped_parameter)
            type_name = source.get("type")
            if (
                set(source) == {"type", "parameters"}
                and isinstance(type_name, str)
                and (to_key_of_registry(type_name) in ENSEMBLE_REGISTRY)
            ):
                simulation_arguments[field.name] = RandomMatrixEnsemble.create(source)
                continue

            simulation_arguments[field.name] = unwrapped_parameter

        simulation_factory = cast(Callable[..., Simulation], self.simulation_class)
        return simulation_factory(**simulation_arguments)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class Simulation:
    realizs: int = attrs.field(
        converter=draw_index,
        metadata=REALIZATIONS_METADATA,
    )

    indices: tuple[int, ...] | None = attrs.field(default=None, repr=False)
    _summaries: dict[tuple[int, int], tuple[Data, ...]] = attrs.field(
        factory=dict, init=False, repr=False
    )
    manifest: SimulationManifest = attrs.field(
        init=False,
        repr=False,
    )

    _execution_state: ExecutionState = attrs.field(
        default=ExecutionState.NEW,
        init=False,
        repr=False,
    )

    def __attrs_post_init__(self) -> None:
        indices = (
            tuple(range(1, self.realizs + 1))
            if self.indices is None
            else ordered_indices(self.indices)
        )
        if len(indices) != self.realizs:
            raise ValueError("The requested count must equal the number of indices")
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "manifest", self._create_manifest())

    def _observe_draw(self, draw: Draw) -> None:
        rng = self.manifest.rng
        rows = rng["sequences"][0]["draws"]
        if not rows:
            rng["probes"] = probes(self)
        if (
            draw.sequence != self._rmg.sequence
            or len(rows) >= self.realizs
            or draw.index != self.indices[len(rows)]
        ):
            raise ValueError("Unexpected sequence or global index")
        rows.append(record_draw(draw))

    def continue_sequence(self, *, sequence: Sequence, count: int) -> Simulation:
        if self.execution_state != ExecutionState.COMPLETE:
            raise ValueError("Continuation requires a completed sample")
        validate_membership(self.manifest, self._rmg.sequence)
        settings = measurement(self, self.manifest)
        if (
            self.manifest.rng["measurement"] != digest(settings)
            or self.manifest.rng.get("contacts") != settings.get("contacts")
            or self.manifest.rng["probes"] != probes(self)
            or self.manifest.dtype != self._dtype()
        ):
            raise ValueError("Continuation requires the original measurement")
        if "sample_digest" in self.manifest.execution and self.manifest.execution[
            "sample_digest"
        ] != sample_digest(self.manifest):
            raise ValueError("The recorded sample identity changed")
        if (
            sequence.generation is not None
            and sequence.generation != self._rmg.sequence.generation
        ):
            raise ValueError("Wrong generation for continuation")
        count = draw_index(count)
        for record in self.manifest.rng["sequences"]:
            if (record["seed"], record["stream"]) != (
                sequence.master_seed,
                sequence.stream,
            ):
                continue
            if record["environment"] != dict(environment()):
                raise ValueError(
                    "Continuation requires the original numerical environment"
                )
            draws = record["draws"]
            if draws[-1]["index"] != len(draws):
                raise ValueError("Continuation requires a complete prefix")
            stop = draw_index(len(draws) + count)
            return self.manifest.create_simulation(
                realizs=count,
                indices=tuple(range(len(draws) + 1, stop + 1)),
                sequence=sequence,
            )
        raise ValueError("Name a sequence present in this sample")

    @classmethod
    def aggregate[SimulationType: Simulation](
        cls: type[SimulationType],
        superfolder: str | Path,
        /,
        *,
        compute_theory: bool | None = None,
    ) -> SimulationType:
        if compute_theory is not None and not isinstance(compute_theory, bool):
            raise TypeError("The aggregation theory policy must be a boolean.")
        superfolder = Path(superfolder)
        source_records = cls._discover_aggregation_sources(superfolder)
        source_realizs = cls._validate_aggregation_sources(source_records, compute_theory)
        for record in source_records:
            verify_payloads(record.manifest, record.directory)
            validate_membership(
                record.manifest, record.manifest.create_simulation()._rmg.sequence
            )
        sequences, order = merge_membership(record.manifest for record in source_records)
        first_manifest = source_records[order[0][0]].manifest
        total_realizs = sum(source_realizs)
        indices = (
            tuple(row["index"] for row in sequences[0]["draws"])
            if len(sequences) == 1
            else None
        )
        aggregate_simulation = first_manifest.create_simulation(
            realizs=total_realizs, indices=indices
        )

        if compute_theory is not None:
            if not supports_theory(aggregate_simulation):
                raise TypeError(
                    "This simulation does not support a theory policy override."
                )
            if "compute_theory" not in attrs.fields_dict(type(aggregate_simulation)):
                if not compute_theory:
                    raise ValueError("This simulation requires theory for normalization.")
            else:
                aggregate_simulation = attrs.evolve(
                    aggregate_simulation, compute_theory=compute_theory
                )
        theory_source, transmission_source = (
            aggregate_simulation._merge_aggregation_sources(
                source_records, source_realizs, order, len(sequences) > 1
            )
        )

        if supports_theory(aggregate_simulation):
            start = perf_counter()
            Simulation._finalize(aggregate_simulation)
            aggregate_simulation.manifest.execution["statistics_seconds"] = (
                perf_counter() - start
            )
            prepare_transmission_theory(aggregate_simulation, source=transmission_source)
            finalize_theory(aggregate_simulation, source=theory_source)
        else:
            aggregate_simulation._finalize()

        if indices is None:
            object.__setattr__(aggregate_simulation, "indices", None)
            aggregate_simulation.manifest.configuration["parameters"]["indices"] = None
        aggregate_simulation.manifest.rng.update(
            sequences=sequences, probes=deepcopy(first_manifest.rng["probes"])
        )
        validate_membership(
            aggregate_simulation.manifest, aggregate_simulation._rmg.sequence
        )

        completion_time = read_utc_time()
        finalization_timings = {
            key: aggregate_simulation.manifest.execution[key]
            for key in aggregate_simulation.manifest.execution
            if key == "statistics_seconds"
            or key.startswith(("theory_", "transmission_theory_"))
        }
        aggregate_simulation.manifest.execution.clear()
        aggregate_simulation.manifest.execution.update(
            {
                "execution_state": ExecutionState.COMPLETE,
                "execution_time": completion_time,
                "aggregation": {
                    "source_directories": [
                        str(record.directory.relative_to(superfolder))
                        for record in source_records
                    ],
                    "job_indices": [record.job_index for record in source_records],
                    "source_realizs": source_realizs,
                    "unfolding_policy": "raw_only"
                    if all(data.unfolding == "raw" for data in aggregate_simulation)
                    else "weight_and_variate",
                    "source_completion_times": [
                        record.manifest.execution.get("execution_time")
                        for record in source_records
                    ],
                },
            },
        )

        aggregate_simulation.manifest.execution.update(finalization_timings)

        object.__setattr__(
            aggregate_simulation, "_execution_state", ExecutionState.COMPLETE
        )

        return cast(SimulationType, aggregate_simulation)

    @classmethod
    def _discover_aggregation_sources(
        cls, superfolder: Path
    ) -> tuple[_AggregationSource, ...]:
        if not superfolder.is_dir():
            raise ValueError(f"Aggregation superfolder `{superfolder}` is malformed.")

        indexed_job_directories: list[tuple[int, Path]] = []
        for child_path in superfolder.iterdir():
            match = JOB_OUTPUT_DIRECTORY_PATTERN.fullmatch(child_path.name)
            if child_path.is_dir() and match is not None:
                indexed_job_directories.append((int(match.group("index")), child_path))

        if not indexed_job_directories:
            raise ValueError(f"Aggregation superfolder `{superfolder}` has no outputs.")

        indexed_job_directories.sort(key=lambda item: (item[0], item[1].name))
        job_indices = [index for index, _ in indexed_job_directories]
        if len(job_indices) != len(set(job_indices)):
            raise ValueError("Job output directory indices must be unique.")

        source_records: list[_AggregationSource] = []
        for job_index, job_directory in indexed_job_directories:
            candidates: list[_AggregationSource] = []
            for manifest_path in sorted(job_directory.rglob(MANIFEST_FILE_NAME)):
                manifest = SimulationManifest.create_manifest_from_path(manifest_path)
                simulation_cls = manifest.simulation_class
                if cls is Simulation or cls in simulation_cls.__mro__:
                    candidates.append(
                        _AggregationSource(
                            job_index=job_index,
                            directory=manifest_path.parent,
                            manifest=manifest,
                            simulation_class=simulation_cls,
                        )
                    )

            if len(candidates) != 1:
                raise ValueError(
                    f"Job directory `{job_directory}` must contain exactly "
                    + f"one {cls.__name__}; found {len(candidates)}.",
                )

            source_records.append(candidates[0])

        return tuple(source_records)

    @staticmethod
    def _validate_aggregation_sources(
        source_records: tuple[_AggregationSource, ...], compute_theory: bool | None
    ) -> list[int]:
        first_manifest = source_records[0].manifest
        first_simulation_cls = source_records[0].simulation_class
        normalized_configuration = first_manifest.aggregation_configuration
        expected_dtype = first_manifest.dtype

        source_realizs: list[int] = []
        for record in source_records:
            manifest = record.manifest
            execution_state = manifest.execution.get("execution_state")
            if execution_state != ExecutionState.COMPLETE:
                raise ValueError(f"Incomplete `{record.directory}` cannot be aggregated.")
            if record.simulation_class is not first_simulation_cls:
                raise ValueError("Job outputs contain different simulation classes.")
            if manifest.aggregation_configuration != normalized_configuration:
                raise ValueError(f"`{record.directory}` has incompatible configuration.")
            if manifest.dtype != expected_dtype:
                raise ValueError(f"`{record.directory}` has incompatible dtypes.")
            completion_time = manifest.execution.get("execution_time")
            if not isinstance(completion_time, str) or completion_time == "":
                raise ValueError(f"`{record.directory}` has a malformed completion time.")
            parameters = cast(dict[str, object], manifest.configuration["parameters"])
            if record.simulation_class.__name__ == "ResonanceStatisticsSimulation" and (
                "epsilon_over_d" not in parameters
                or any(name.startswith("dsff_") for name in parameters)
            ):
                raise ValueError(
                    "Incompatible resonance archive layout; rerun the simulation for "
                    "physical Wigner delay and its correlations."
                )
            realizs = parameters.get("realizs")
            if not isinstance(realizs, int) or isinstance(realizs, bool) or realizs < 1:
                raise ValueError(f"`{record.directory}` has invalid realization count.")

            source_realizs.append(realizs)

        policies = {
            cast(dict[str, object], record.manifest.configuration["parameters"]).get(
                "compute_theory"
            )
            for record in source_records
        }
        if compute_theory is None and len(policies) != 1:
            raise ValueError(
                "Mixed theory policies require an explicit compute_theory override."
            )
        return source_realizs

    def _merge_aggregation_sources(
        self,
        source_records: tuple[_AggregationSource, ...],
        source_realizs: list[int],
        order: list[tuple[int, int]],
        mixed: bool,
    ) -> tuple[Simulation | None, Simulation | None]:
        theory_source = None
        transmission_source = None
        aggregate_data = {data.to_path: data for data in self}
        if len(aggregate_data) != len(tuple(self)):
            raise ValueError("Aggregate simulation contains duplicate data names.")

        partial_sources = {}
        for source_index, position in order:
            record = source_records[source_index]
            sequence = record.manifest.rng["sequences"][position]
            name = sequence["seed"], sequence["stream"]
            expected_realizs = len(sequence["draws"])
            source = partial_sources.pop(source_index, None)
            if source is None:
                source = Simulation.load(record.directory)
            if position + 1 < len(record.manifest.rng["sequences"]):
                partial_sources[source_index] = source
            if transmission_source is None:
                transmission_source = source
            else:
                validate_transmission_contribution(transmission_source, source)
            if (
                supports_theory(source)
                and theory_source is None
                and theory_is_complete(source)
            ):
                theory_source = source
            items = source._summaries[name] if source._summaries else tuple(source)
            source_data = {data.to_path: data for data in items}
            if len(source_data) != len(tuple(source)):
                raise ValueError(
                    f"Simulation `{record.directory}` contains duplicate data names.",
                )
            if set(source_data) != set(aggregate_data):
                raise ValueError(
                    f"Simulation `{record.directory}` has an incompatible data layout.",
                )
            for data in source_data.values():
                if data.realizs != expected_realizs:
                    raise ValueError(
                        f"Saved data `{data.file_name}` has {data.realizs} "
                        + f"realizations; expected {expected_realizs}.",
                    )
            for relative_path, data in aggregate_data.items():
                data.add_data_contribution(source_data[relative_path])
            if mixed:
                if name not in self._summaries:
                    self._summaries[name] = deepcopy(items)
                else:
                    for subtotal in self._summaries[name]:
                        subtotal.add_data_contribution(source_data[subtotal.to_path])
            if position == 0:
                self._merge_auxiliary(source)

        total_realizs = sum(source_realizs)
        for data in aggregate_data.values():
            if data.realizs != total_realizs:
                raise ValueError(
                    f"Aggregated data `{data.file_name}` has {data.realizs} "
                    + f"realizations; expected {total_realizs}.",
                )

        return theory_source, transmission_source

    @classmethod
    def load[SimulationType: Simulation](
        cls: type[SimulationType],
        directory: str | Path,
        /,
    ) -> SimulationType:
        directory = Path(directory)
        manifest_path = directory / MANIFEST_FILE_NAME
        if not directory.is_dir() or not manifest_path.is_file():
            raise ValueError(f"Simulation directory `{directory}` is malformed.")

        manifest = SimulationManifest.create_manifest_from_path(manifest_path)
        if manifest.simulation_class.__name__ == "ResonanceStatisticsSimulation" and (
            "epsilon_over_d" not in manifest.configuration["parameters"]
            or any(
                name.startswith("dsff_") for name in manifest.configuration["parameters"]
            )
        ):
            raise ValueError(
                "Legacy resonance archives use an incompatible form-factor layout or width units; "
                "rerun the simulation for physical Wigner delay and its correlations. "
                "Historical standalone form-factor data remain readable."
            )
        simulation = manifest.create_simulation()
        if cls is not Simulation and (not isinstance(simulation, cls)):
            raise TypeError(f"Saved simulation is not a {cls.__name__}.")

        expected_data = {data.to_path: data for data in simulation}
        if manifest.simulation_class.__name__ == "ResonanceStatisticsSimulation":
            for name in ("wigner_time_delay", "wigner_time_delay_correlations"):
                if not (directory / name / f"{name}_data.npz").is_file():
                    raise ValueError(
                        "Saved resonance layout lacks physical Wigner delay or its correlations; "
                        "rerun the simulation. Previous spectrum averages cannot recover delay correlations."
                    )
        if len(expected_data) != len(tuple(simulation)):
            raise ValueError("Simulation contains duplicate data paths.")
        parameters = cast(dict[str, object], manifest.configuration["parameters"])
        restored_data_paths: set[Path] = set()
        for path in sorted(directory.rglob("*_data.npz")):
            saved_data = Data.load(path)
            relative_path = saved_data.to_path
            if relative_path in restored_data_paths:
                raise ValueError(f"`{relative_path}` is duplicated.")
            if path.relative_to(directory) != relative_path:
                raise ValueError(f"Saved data `{relative_path}` is misplaced.")
            if relative_path not in expected_data:
                raise ValueError("Saved data does not match the simulation layout.")
            validate_counts(saved_data, parameters["realizs"])
            expected_data.pop(relative_path).restore(saved_data)
            restored_data_paths.add(relative_path)

        if expected_data:
            raise ValueError("Saved data does not match the simulation layout.")

        object.__setattr__(simulation, "manifest", manifest)
        simulation._load_auxiliary(directory)

        execution_state = manifest.execution.get("execution_state")
        if not isinstance(execution_state, str):
            raise ValueError("Saved execution state is not of type str.")
        if not ExecutionState.has_value(execution_state):
            raise ValueError("Saved execution state is not valid.")
        object.__setattr__(
            simulation, "_execution_state", ExecutionState(execution_state)
        )

        verify_payloads(manifest, directory)
        validate_membership(manifest, simulation._rmg.sequence)
        if manifest.dtype != simulation._dtype() or manifest.rng["measurement"] != digest(
            measurement(simulation, manifest)
        ):
            raise ValueError("Incompatible saved measurement or precision")
        if manifest.rng["probes"] != probes(simulation):
            raise ValueError("Incompatible saved probe values or references")
        if len(manifest.rng["sequences"]) > 1:
            object.__setattr__(simulation, "indices", None)
            for position, record in enumerate(manifest.rng["sequences"]):
                summaries = tuple(
                    Data.load(directory / "sequences" / str(position) / f"{i}.npz")
                    for i, _ in enumerate(simulation)
                )
                for data, summary in zip(simulation, summaries, strict=True):
                    validate_counts(summary, len(record["draws"]))
                    if data.to_path != summary.to_path:
                        raise ValueError("Mismatched sequence summary")
                    data.validate_contribution(summary)
                simulation._summaries[record["seed"], record["stream"]] = summaries

        from .theory_lifecycle import validate_theory_state

        validate_theory_state(simulation)
        return cast(SimulationType, simulation)

    @property
    def execution_state(self) -> ExecutionState:
        return self._execution_state

    @property
    def token_name(self) -> str:
        return insert_underscores(type(self).__name__).lower()

    @property
    def to_path(self) -> Path:
        return to_path(self, root=self._root_for_outputs)

    @property
    def _rmg(self) -> RandomMatrixEnsemble:
        raise NotImplementedError()

    @property
    def _root_for_outputs(self) -> Path:
        return Path(self.token_name)

    def __iter__(self) -> Iterator[Data]:
        raise NotImplementedError()

    def __deepcopy__(self, memo: dict[int, object]) -> Simulation:
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for field in cast(AttrsFields, attrs.fields(type(self))):
            value = cast(object, getattr(self, field.name))
            cloned = deepcopy(value, memo)
            if isinstance(value, np.ndarray):
                cast(np.ndarray, cloned).flags.writeable = value.flags.writeable
            object.__setattr__(copied, field.name, cloned)

        return copied

    @override
    def __reduce_ex__(
        self,
        _protocol: SupportsIndex,
    ) -> tuple[object, tuple[object, ...]]:
        state = {
            field.name: cast(object, getattr(self, field.name))
            for field in cast(AttrsFields, attrs.fields(type(self)))
        }
        read_only_arrays = tuple(
            name
            for name, value in state.items()
            if isinstance(value, np.ndarray) and not value.flags.writeable
        )

        pickling_metadata = (type(self), state, read_only_arrays)
        return restore_pickled_simulation, pickling_metadata

    def execute(self) -> None:
        if self.execution_state is not ExecutionState.NEW:
            raise RuntimeError("A simulation instance may be executed only once.")

        object.__setattr__(self, "_execution_state", ExecutionState.RUNNING)
        try:
            if self.manifest.rng["sequences"][0]["environment"] != dict(environment()):
                raise ValueError("Numerical environment changed before execution")
            self._execute()
            validate_membership(self.manifest, self._rmg.sequence)
            if self.manifest.rng["probes"] != probes(self):
                raise ValueError("Probe values changed during sampling")
        except BaseException as error:
            rows = self.manifest.rng["sequences"][0]["draws"]
            index = rows[-1]["index"] if rows else None
            self.manifest.rng["failures"].append(
                {
                    "index": getattr(error, "index", index),
                    "reason": getattr(
                        error, "reason", str(error) or type(error).__name__
                    ),
                    "status": getattr(error, "status", None),
                }
            )
            self.manifest.execution["execution_state"] = ExecutionState.FAILED
            object.__setattr__(self, "_execution_state", ExecutionState.FAILED)
            raise

        self._complete_execution()

    def save(self, directory: str | Path = DEFAULT_OUTPUT_ROOT, /) -> Path:
        destination = self._save(directory)
        self._after_persist(destination)
        return destination

    def _save(self, directory: str | Path, /) -> Path:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be saved only after execution.")

        completion_time = self.manifest.execution.get("execution_time")
        if not isinstance(completion_time, str) or completion_time == "":
            raise ValueError("Execution completion time is malformed.")

        timestamp = datetime.strptime(completion_time, "%Y-%m-%dT%H:%M:%S.%fZ")
        timestamp_label = timestamp.strftime("%Y%m%dT%H%M%S%fZ")
        destination_directory = Path(directory) / self.to_path / timestamp_label
        manifest_path = destination_directory / MANIFEST_FILE_NAME
        if manifest_path.exists():
            raise FileExistsError(f"`{manifest_path}` already exists.")

        validate_membership(self.manifest, self._rmg.sequence)
        if self.manifest.rng["measurement"] != digest(measurement(self, self.manifest)):
            raise ValueError("The measurement changed after sampling")
        if self.manifest.rng["probes"] != probes(self):
            raise ValueError("The measured probes changed after sampling")
        data_items = tuple(self)
        for data in data_items:
            validate_counts(data, self.realizs)
        if len({data.to_path for data in data_items}) != len(data_items):
            raise ValueError("Simulation contains duplicate data paths.")

        destination_directory.mkdir(parents=True, exist_ok=True)
        for finalized_data in data_items:
            finalized_data.save(directory=destination_directory)
        paths = [data.to_path for data in data_items]
        paths.extend(self._save_auxiliary(destination_directory))
        for position, name in enumerate(sorted(self._summaries)):
            for i, data in enumerate(self._summaries[name]):
                path = Path("sequences") / str(position) / f"{i}.npz"
                data._save_archive(destination_directory / path)
                paths.append(path)
        self._bind_payloads(destination_directory, paths)

        self._write_manifest(path=manifest_path)

        return destination_directory

    def plot(self, _directory: str | Path, /) -> None:
        raise NotImplementedError()

    def _complete_execution(self, *, completion_time: str | None = None) -> None:
        object.__setattr__(self, "_execution_state", ExecutionState.COMPLETE)

        to_json = {key: json_value(val) for key, val in self.manifest.execution.items()}
        self.manifest.execution.update(to_json)
        self.manifest.execution["execution_state"] = self._execution_state
        self.manifest.execution["execution_time"] = completion_time or read_utc_time()

    def _auxiliary_data(self) -> tuple[Data, ...]:
        return ()

    def _theory_data(self) -> tuple[Data, ...]:
        return tuple(self)

    def _transmission_theory_data(self) -> tuple[Data, ...]:
        return ()

    def _save_auxiliary(self, directory: Path) -> tuple[Path, ...]:
        data = self._auxiliary_data()
        for item in data:
            item.save(directory=directory)
        return tuple(item.to_path for item in data)

    def _load_auxiliary(self, directory: Path) -> None:
        for item in self._auxiliary_data():
            item.restore(Data.load(directory / item.to_path))

    def _merge_auxiliary(self, source: Simulation) -> None:
        pass

    def _after_persist(
        self,
        directory: Path,
        *,
        replot: bool = False,
        show_uncertainty: bool = True,
    ) -> None:
        pass

    def _execute(self) -> None:
        raise NotImplementedError()

    def _finalize(self) -> None:
        statistics_methods: dict[str, str] = {}
        for data in self:
            data.compute_statistics()
            method = getattr(data, "statistics_method_identifier", None)
            if isinstance(method, str):
                statistics_methods[str(data.to_path)] = method
        if statistics_methods:
            self.manifest.execution["statistics_methods"] = statistics_methods

    def _build_configuration(self) -> SourceDict:
        return {
            "module": type(self).__module__,
            "type": type(self).__name__,
            "parameters": {
                field.name: list(self.indices)
                if field.name == "indices"
                else json_value(cast(object, getattr(self, field.name)))
                for field in cast(AttrsFields, attrs.fields(type(self)))
                if field.init
            },
        }

    def _dtype(self) -> dict[str, str]:
        return {
            "real": self._rmg.real_dtype.name,
            "complex": self._rmg.complex_dtype.name,
        }

    def _create_manifest(self) -> SimulationManifest:
        manifest = SimulationManifest(
            configuration=self._build_configuration(),
            rng={"sequences": [origin(self._rmg.sequence)], "failures": []},
            dtype=self._dtype(),
            execution={"execution_state": self._execution_state},
        )
        settings = measurement(self, manifest)
        manifest.rng["measurement"] = digest(settings)
        if "contacts" in settings:
            manifest.rng["contacts"] = settings["contacts"]
        return manifest

    def _bind_payloads(self, directory: Path, paths: list[Path]) -> None:
        payloads = self.manifest.execution.setdefault("payloads", {})
        for path in paths:
            payloads[path.as_posix()] = payload_hash(directory / path)
        self.manifest.execution["sample_digest"] = sample_digest(self.manifest)

    def _write_manifest(self, *, path: Path) -> None:
        encoded_manifest = json.dumps(
            attrs.asdict(self.manifest),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
        )
        with path.open("x", encoding="utf-8") as file:
            _ = file.write(encoded_manifest)
            _ = file.write("\n")
            file.flush()
            os.fsync(file.fileno())


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class _AggregationSource:
    job_index: int
    directory: Path
    manifest: SimulationManifest
    simulation_class: type[Simulation]


def restore_pickled_simulation(
    simulation_type: type[Simulation],
    state: dict[str, object],
    read_only_arrays: tuple[str, ...],
) -> Simulation:
    simulation = simulation_type.__new__(simulation_type)
    for name, value in state.items():
        object.__setattr__(simulation, name, value)
    for name in read_only_arrays:
        cast(np.ndarray, getattr(simulation, name)).flags.writeable = False
    return simulation
