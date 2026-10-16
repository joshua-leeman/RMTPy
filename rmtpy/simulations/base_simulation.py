import json
import os
import re
from collections.abc import Callable, Iterator
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import SupportsIndex, cast, override

import attrs
import numpy as np

from ..conversion import AttrsFields, SourceDict, is_source_dict, to_key_of_registry
from ..ensembles import RandomMatrixEnsemble
from ..ensembles.base_ensemble import ENSEMBLE_REGISTRY
from ..naming import insert_underscores, to_path
from ..serialization import import_rmtpy_object, json_value, unwrap_json_value
from .base_data import Data
from .enums import ExecutionState


def read_utc_time() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def replace_nested_seeds(value: object, *, replacement: object = None) -> object:
    if isinstance(value, dict):
        altered_dict: dict[str, object] = {}
        for key, item in cast(dict[str, object], value).items():
            if key == "seed":
                altered_dict[key] = deepcopy(replacement)
            else:
                altered_dict[key] = replace_nested_seeds(item, replacement=replacement)

        return altered_dict

    if isinstance(value, list):
        altered_list: list[object] = []
        for item in cast(list[object], value):
            altered_list.append(replace_nested_seeds(item, replacement=replacement))

        return altered_list

    return deepcopy(value)


REALIZATIONS_METADATA: dict[str, str] = {"dir_name": "realizs", "latex_name": "R"}


DEFAULT_OUTPUT_ROOT: Path = Path("outputs")

MANIFEST_FILE_NAME: str = "manifest.json"

JOB_OUTPUT_DIRECTORY_PATTERN: re.Pattern[str] = re.compile(r"job_(?P<index>\d+)_outputs")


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
        configuration = deepcopy(self.configuration)
        parameters = cast(dict[str, object], configuration["parameters"])
        normalized_parameters = cast(dict[str, object], replace_nested_seeds(parameters))
        del normalized_parameters["realizs"]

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
        reset_seed: bool = False,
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

        if reset_seed:
            parameters = cast(dict[str, object], replace_nested_seeds(parameters))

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
        converter=int,
        validator=attrs.validators.gt(0),
        metadata=REALIZATIONS_METADATA,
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
        object.__setattr__(self, "manifest", self._create_manifest())

    @classmethod
    def aggregate[SimulationType: Simulation](
        cls: type[SimulationType],
        superfolder: str | Path,
        /,
    ) -> SimulationType:
        superfolder = Path(superfolder)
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

        source_records: list[tuple[int, Path, SimulationManifest, type[Simulation]]] = []
        for job_index, job_directory in indexed_job_directories:
            candidates: list[tuple[Path, SimulationManifest, type[Simulation]]] = []
            for manifest_path in sorted(job_directory.rglob(MANIFEST_FILE_NAME)):
                manifest = SimulationManifest.create_manifest_from_path(manifest_path)
                simulation_cls = manifest.simulation_class
                if cls is Simulation or cls in simulation_cls.__mro__:
                    candidates.append((manifest_path.parent, manifest, simulation_cls))

            if len(candidates) != 1:
                raise ValueError(
                    f"Job directory `{job_directory}` must contain exactly "
                    + f"one {cls.__name__}; found {len(candidates)}.",
                )

            source_directory, manifest, simulation_cls = candidates[0]
            source_records.append((job_index, source_directory, manifest, simulation_cls))

        first_manifest = source_records[0][2]
        first_simulation_cls = source_records[0][3]
        normalized_configuration = first_manifest.aggregation_configuration
        expected_dtype = first_manifest.dtype

        source_realizs: list[int] = []
        for _, source_directory, manifest, simulation_cls in source_records:
            execution_state = manifest.execution.get("execution_state")
            if execution_state != ExecutionState.COMPLETE:
                raise ValueError(f"Incomplete `{source_directory}` cannot be aggregated.")
            if simulation_cls is not first_simulation_cls:
                raise ValueError("Job outputs contain different simulation classes.")
            if manifest.aggregation_configuration != normalized_configuration:
                raise ValueError(f"`{source_directory}` has incompatible configuration.")
            if manifest.dtype != expected_dtype:
                raise ValueError(f"`{source_directory}` has incompatible dtypes.")
            completion_time = manifest.execution.get("execution_time")
            if not isinstance(completion_time, str) or completion_time == "":
                raise ValueError(f"`{source_directory}` has a malformed completion time.")
            parameters = cast(dict[str, object], manifest.configuration["parameters"])
            realizs = parameters.get("realizs")
            if not isinstance(realizs, int) or isinstance(realizs, bool) or realizs < 1:
                raise ValueError(f"`{source_directory}` has invalid realization count.")

            source_realizs.append(realizs)

        total_realizs = sum(source_realizs)
        aggregate_simulation = first_manifest.create_simulation(
            realizs=total_realizs,
            reset_seed=True,
        )

        aggregate_data = {data.file_name: data for data in aggregate_simulation}
        if len(aggregate_data) != len(tuple(aggregate_simulation)):
            raise ValueError("Aggregate simulation contains duplicate data names.")

        for record, expected_realizs in zip(source_records, source_realizs, strict=True):
            _, source_directory, _, _ = record
            source = Simulation.load(source_directory)
            source_data = {data.file_name: data for data in source}
            if len(source_data) != len(tuple(source)):
                raise ValueError(
                    f"Simulation `{source_directory}` contains duplicate data names.",
                )
            if set(source_data) != set(aggregate_data):
                raise ValueError(
                    f"Simulation `{source_directory}` has an incompatible data layout.",
                )
            for data in source_data.values():
                if data.realizs != expected_realizs:
                    raise ValueError(
                        f"Saved data `{data.file_name}` has {data.realizs} "
                        + f"realizations; expected {expected_realizs}.",
                    )
            for file_name, data in aggregate_data.items():
                data.add_data_contribution(source_data[file_name])

        for data in aggregate_data.values():
            if data.realizs != total_realizs:
                raise ValueError(
                    f"Aggregated data `{data.file_name}` has {data.realizs} "
                    + f"realizations; expected {total_realizs}.",
                )

        aggregate_simulation._finalize()

        source_seeds = [
            deepcopy(manifest.rng.get("seed")) for _, _, manifest, _ in source_records
        ]
        aggregate_simulation.manifest.rng.update(
            {
                "policy": "aggregate",
                "seed": {"type": "aggregate", "source_seeds": source_seeds},
                "final_state": json_value(aggregate_simulation._rmg.rng_state),
            },
        )

        completion_time = read_utc_time()
        aggregate_simulation.manifest.execution.clear()
        aggregate_simulation.manifest.execution.update(
            {
                "execution_state": ExecutionState.COMPLETE,
                "execution_time": completion_time,
                "aggregation": {
                    "source_directories": [
                        str(source_directory.relative_to(superfolder))
                        for _, source_directory, _, _ in source_records
                    ],
                    "job_indices": [job_index for job_index, _, _, _ in source_records],
                    "source_realizs": source_realizs,
                    "unfolding_policy": "weight_and_variate",
                    "source_completion_times": [
                        manifest.execution.get("execution_time")
                        for _, _, manifest, _ in source_records
                    ],
                },
            },
        )

        object.__setattr__(
            aggregate_simulation, "_execution_state", ExecutionState.COMPLETE
        )

        return cast(SimulationType, aggregate_simulation)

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
        simulation = manifest.create_simulation()
        if cls is not Simulation and (not isinstance(simulation, cls)):
            raise TypeError(f"Saved simulation is not a {cls.__name__}.")

        expected_data = {data.file_name: data for data in simulation}
        parameters = cast(dict[str, object], manifest.configuration["parameters"])
        restored_data_file_names: set[str] = set()
        for path in sorted(directory.rglob("*_data.npz")):
            saved_data = Data.load(path)
            if saved_data.file_name in restored_data_file_names:
                raise ValueError(f"`{saved_data.file_name}` is duplicated.")
            if saved_data.file_name not in expected_data:
                raise ValueError("Saved data does not match the simulation layout.")
            if saved_data.realizs != parameters["realizs"]:
                raise ValueError(f"`{saved_data.file_name}` has wrong realization count.")
            expected_data.pop(saved_data.file_name).restore(saved_data)
            restored_data_file_names.add(saved_data.file_name)

        if expected_data:
            raise ValueError("Saved data does not match the simulation layout.")

        object.__setattr__(simulation, "manifest", manifest)

        execution_state = manifest.execution.get("execution_state")
        if not isinstance(execution_state, str):
            raise ValueError("Saved execution state is not of type str.")
        if not ExecutionState.has_value(execution_state):
            raise ValueError("Saved execution state is not valid.")
        object.__setattr__(
            simulation, "_execution_state", ExecutionState(execution_state)
        )

        rng_final_state = unwrap_json_value(manifest.rng.get("final_state"))
        if not isinstance(rng_final_state, dict):
            raise ValueError("RNG final state is malformed.")
        simulation._rmg.rng.bit_generator.state = rng_final_state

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

    def execute(self) -> None:
        if self.execution_state is not ExecutionState.NEW:
            raise RuntimeError("A simulation instance may be executed only once.")

        object.__setattr__(self, "_execution_state", ExecutionState.RUNNING)
        try:
            self._execute()
        except BaseException:
            object.__setattr__(self, "_execution_state", ExecutionState.FAILED)
            raise

        object.__setattr__(self, "_execution_state", ExecutionState.COMPLETE)

        self.manifest.rng["final_state"] = json_value(self._rmg.rng_state)

        to_json = {key: json_value(val) for key, val in self.manifest.execution.items()}
        self.manifest.execution.update(to_json)
        self.manifest.execution["execution_state"] = self._execution_state
        self.manifest.execution["execution_time"] = read_utc_time()

    def save(self, directory: str | Path = DEFAULT_OUTPUT_ROOT, /) -> Path:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be saved only after execution.")

        completion_time = self.manifest.execution.get("execution_time")
        if not isinstance(completion_time, str) or completion_time == "":
            raise ValueError("Execution completion time is malformed.")

        destination_directory = Path(directory) / self.to_path / completion_time
        manifest_path = destination_directory / MANIFEST_FILE_NAME
        if manifest_path.exists():
            raise FileExistsError(f"`{manifest_path}` already exists.")

        destination_directory.mkdir(parents=True, exist_ok=True)
        for finalized_data in self:
            finalized_data.save(directory=destination_directory)

        self._write_manifest(path=manifest_path)

        return destination_directory

    def plot(self, _directory: str | Path, /) -> None:
        raise NotImplementedError()

    def _execute(self) -> None:
        raise NotImplementedError()

    def _finalize(self) -> None:
        for data in self:
            data.compute_statistics()

    def _build_configuration(self) -> SourceDict:
        return {
            "module": type(self).__module__,
            "type": type(self).__name__,
            "parameters": {
                field.name: json_value(cast(object, getattr(self, field.name)))
                for field in cast(AttrsFields, attrs.fields(type(self)))
                if field.init
            },
        }

    def _create_manifest(self) -> SimulationManifest:
        return SimulationManifest(
            configuration=self._build_configuration(),
            rng={
                "policy": "numpy.random.default_rng",
                "bit_generator": type(self._rmg.rng.bit_generator).__name__,
                "seed": json_value(self._rmg.seed),
                "state_policy": "capture_initial_and_final",
                "initial_state": json_value(self._rmg.rng_state),
            },
            dtype={
                "real": self._rmg.real_dtype.name,
                "complex": self._rmg.complex_dtype.name,
            },
            execution={"execution_state": self._execution_state},
        )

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

        object.__setattr__(copied._rmg, "rng", deepcopy(self._rmg.rng, memo))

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

        def restore_pickled_simulation(
            simulation_type: type[Simulation],
            state: dict[str, object],
            read_only_arrays: tuple[str, ...],
            rng: np.random.Generator,
        ) -> Simulation:
            simulation = simulation_type.__new__(simulation_type)
            for name, value in state.items():
                object.__setattr__(simulation, name, value)
            for name in read_only_arrays:
                cast(np.ndarray, getattr(simulation, name)).flags.writeable = False
            object.__setattr__(simulation._rmg, "rng", rng)
            return simulation

        pickling_metadata = (type(self), state, read_only_arrays, self._rmg.rng)
        return restore_pickled_simulation, pickling_metadata
