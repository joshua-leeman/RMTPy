import os
import re
import tomllib
from collections.abc import Callable, Mapping
from functools import cached_property
from pathlib import Path
from typing import cast, override

import attrs

from .validation import reject_unknown_keys, validate_mapping, validate_positive_integer

PROFILE_ENVIRONMENT_VARIABLE: str = "RMTPY_SLURM_PROFILE_FILE"
PROFILE_SCHEMA_VERSION: int = 1

DEFAULT_JOB_NAME: str = "rmtpy"

_MAIL_TYPES: set[str] = {
    "NONE",
    "BEGIN",
    "END",
    "FAIL",
    "REQUEUE",
    "ALL",
    "INVALID_DEPEND",
    "STAGE_OUT",
    "TIME_LIMIT",
    "TIME_LIMIT_90",
    "TIME_LIMIT_80",
    "TIME_LIMIT_50",
    "ARRAY_TASKS",
}


def wall_time_seconds(value: str, /) -> int:
    if not isinstance(cast(object, value), str):
        raise TypeError("Wall time must be a string.")
    match = re.fullmatch(r"(?:(\d+)-)?(\d{1,3}):(\d{2}):(\d{2})", value)
    if match is None:
        raise ValueError("Wall time must use `[days-]hours:minutes:seconds` format.")

    days = 0 if match[1] is None else int(match[1])
    hours, minutes, seconds = (int(match[index]) for index in (2, 3, 4))
    if minutes >= 60 or seconds >= 60 or (match[1] is not None and hours >= 24):
        raise ValueError("Wall time contains an out-of-range component.")
    total_seconds = (((days * 24) + hours) * 60 + minutes) * 60 + seconds
    if total_seconds <= 0:
        raise ValueError("Wall time must be positive.")

    return total_seconds


def _validate_token(value: object, /, *, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string.")
    if not re.fullmatch(r"[A-Za-z0-9_.+,/:-]+", value):
        raise ValueError(f"{label} contains unsupported shell or Slurm characters.")


def _convert_modules(value: list[str] | tuple[str, ...], /) -> tuple[str, ...]:
    if not isinstance(cast(object, value), list | tuple):
        raise TypeError("Modules must be a list or tuple of strings.")
    for module in value:
        _validate_token(module, label="Module name")

    return tuple(value)


def _reject_mail_user(value: object, /) -> None:
    if isinstance(value, dict):
        for key, item in cast(dict[object, object], value).items():
            if str(key).lower().replace("-", "_") == "mail_user":
                raise ValueError(
                    "Cluster profiles may not contain `mail_user`; pass a private "
                    + "environment variable to `sbatch --mail-user` instead."
                )
            _reject_mail_user(item)
    elif isinstance(value, list):
        for item in cast(list[object], value):
            _reject_mail_user(item)


def _validate_partitions(partitions: Mapping[str, PartitionLimits], /) -> None:
    for name, limits in partitions.items():
        _validate_token(name, label="Partition name")
        if not isinstance(cast(object, limits), PartitionLimits):
            raise TypeError("Partition definitions must be `PartitionLimits` objects.")


def load_selected_profile(
    cli_path: str | Path | None,
    /,
    *,
    environment: Mapping[str, str] | None = None,
) -> ClusterProfile:
    values = os.environ if environment is None else environment
    path = cli_path if cli_path is not None else values.get(PROFILE_ENVIRONMENT_VARIABLE)

    return (
        GENERIC_PROFILE if path is None or path == "" else ClusterProfile.from_path(path)
    )


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class PartitionLimits:
    cores_per_node: int | None = None
    max_nodes: int | None = None
    max_seconds: int | None = None
    requires_memory: bool = attrs.field(
        default=False, validator=attrs.validators.instance_of(bool)
    )
    use_numactl: bool | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.instance_of(bool)),
    )

    def __attrs_post_init__(self) -> None:
        for name in ("cores_per_node", "max_nodes", "max_seconds"):
            value = cast(object, getattr(self, name))
            if value is not None:
                validate_positive_integer(value, label=name)

    @classmethod
    def from_dict(cls, value: object, /, *, name: str) -> PartitionLimits:
        mapping = validate_mapping(value, label=f"Partition {name!r}")
        aliases = {"max_time": "max_seconds", "numactl": "use_numactl"}
        allowed = (set(attrs.fields_dict(cls)) - set(aliases.values())) | set(aliases)
        reject_unknown_keys(mapping, allowed, label=f"partition {name!r}")
        arguments = {aliases.get(key, key): item for key, item in mapping.items()}
        if "max_time" in mapping:
            arguments["max_seconds"] = wall_time_seconds(cast(str, mapping["max_time"]))

        return cast(Callable[..., PartitionLimits], cls)(**arguments)


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class ProfileDefaults:
    nodes: int = 1
    tasks_per_node: int = 1
    cpus_per_task: int = 1
    wall_time: str = "01:00:00"
    partition: str | None = None
    memory: str | None = None
    distribution: str = "cyclic"
    mail_type: str | None = None
    log_directory: Path = attrs.field(default=Path("logs"), converter=Path)
    modules: tuple[str, ...] = attrs.field(default=(), converter=_convert_modules)
    module_purge: bool = attrs.field(
        default=False, validator=attrs.validators.instance_of(bool)
    )
    conda_env: str | None = None
    cpu_bind: str | None = None
    use_numactl: bool = attrs.field(
        default=False, validator=attrs.validators.instance_of(bool)
    )
    numa_policy: str | None = None

    def __attrs_post_init__(self) -> None:
        for name in ("nodes", "tasks_per_node", "cpus_per_task"):
            validate_positive_integer(cast(object, getattr(self, name)), label=name)
        _ = self.seconds
        for name, label in (
            ("partition", "Partition"),
            ("conda_env", "Conda environment"),
            ("cpu_bind", "CPU binding"),
            ("numa_policy", "NUMA policy"),
        ):
            value = cast(str | None, getattr(self, name))
            if value is not None:
                _validate_token(value, label=label)

        if self.memory is not None and (
            not isinstance(cast(object, self.memory), str)
            or not re.fullmatch(r"\d+(?:\.\d+)?[KMGTP]?[Bb]?", self.memory)
        ):
            raise ValueError("Memory must look like `64G` or `128GB`.")
        if self.distribution not in {"block", "cyclic"}:
            raise ValueError("Distribution must be `block` or `cyclic`.")
        if self.mail_type is not None and (
            not isinstance(cast(object, self.mail_type), str)
            or not set(self.mail_type.split(",")) <= _MAIL_TYPES
        ):
            raise ValueError("Mail type contains an unsupported notification event.")
        _validate_token(self.log_directory.as_posix(), label="Log directory")

    @classmethod
    def from_dict(cls, value: object, /) -> ProfileDefaults:
        mapping = validate_mapping(value, label="Profile defaults")
        aliases = {"time": "wall_time", "numactl": "use_numactl"}
        allowed = (set(attrs.fields_dict(cls)) - set(aliases.values())) | set(aliases)
        reject_unknown_keys(mapping, allowed, label="profile default")
        arguments = {aliases.get(key, key): item for key, item in mapping.items()}

        return cast(Callable[..., ProfileDefaults], cls)(**arguments)

    @cached_property
    def seconds(self) -> int:
        return wall_time_seconds(self.wall_time)

    @property
    def tasks(self) -> int:
        return self.nodes * self.tasks_per_node


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class SlurmConfig(ProfileDefaults):
    profile_name: str = "generic"
    partition_limits: dict[str, PartitionLimits] = attrs.field(
        factory=dict, converter=dict, repr=False
    )
    job_name: str = DEFAULT_JOB_NAME

    @override
    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        _validate_token(self.profile_name, label="Profile name")
        _validate_token(self.job_name, label="Job name")
        _validate_partitions(self.partition_limits)
        if self.use_numactl and self.numa_policy is None:
            raise ValueError("NUMA preference requires a `--numa-policy` value.")

        limits = self.partition_details
        if limits is None:
            return
        if limits.max_nodes is not None and self.nodes > limits.max_nodes:
            raise ValueError(
                f"{self.partition} permits at most {limits.max_nodes} nodes."
            )
        if (
            limits.cores_per_node is not None
            and self.tasks_per_node * self.cpus_per_task > limits.cores_per_node
        ):
            raise ValueError(
                "tasks-per-node times CPUs-per-task exceeds the partition's "
                + f"{limits.cores_per_node} cores per node."
            )
        if limits.max_seconds is not None and self.seconds > limits.max_seconds:
            raise ValueError(
                f"{self.partition} permits at most {limits.max_seconds} seconds."
            )
        if limits.requires_memory and self.memory is None:
            raise ValueError(
                f"Partition {self.partition!r} requires an explicit `--memory`."
            )

    @cached_property
    def partition_details(self) -> PartitionLimits | None:
        if self.partition is None or not self.partition_limits:
            return None
        try:
            return self.partition_limits[self.partition]
        except KeyError as exc:
            raise ValueError(
                f"Partition {self.partition!r} is not defined by profile "
                + f"{self.profile_name!r}."
            ) from exc


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class ClusterProfile:
    name: str = "generic"
    defaults: ProfileDefaults = attrs.field(factory=ProfileDefaults)
    partitions: dict[str, PartitionLimits] = attrs.field(factory=dict, converter=dict)

    def __attrs_post_init__(self) -> None:
        _validate_token(self.name, label="Profile name")
        if not isinstance(cast(object, self.defaults), ProfileDefaults):
            raise TypeError("Profile defaults must be a `ProfileDefaults` object.")
        _validate_partitions(self.partitions)
        _ = self.create_config(job_name=DEFAULT_JOB_NAME)

    @classmethod
    def from_dict(cls, value: object, /) -> ClusterProfile:
        mapping = validate_mapping(value, label="Profile")
        _reject_mail_user(mapping)
        reject_unknown_keys(
            mapping, {"schema_version", "name", "defaults", "partitions"}, label="profile"
        )
        version = mapping.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError("Cluster profile `schema_version` must be an integer.")
        if version != PROFILE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported cluster profile schema version {version!r}; "
                + f"expected {PROFILE_SCHEMA_VERSION}."
            )
        name = mapping.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Cluster profile requires a nonempty `name`.")
        partitions = validate_mapping(
            mapping.get("partitions", {}), label="Profile partitions"
        )

        return cls(
            name=name,
            defaults=ProfileDefaults.from_dict(mapping.get("defaults", {})),
            partitions={
                key: PartitionLimits.from_dict(item, name=key)
                for key, item in partitions.items()
            },
        )

    @classmethod
    def from_path(cls, path: str | Path, /) -> ClusterProfile:
        source = Path(path)
        try:
            with source.open("rb") as file:
                decoded = cast(dict[str, object], tomllib.load(file))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Cluster profile does not exist: `{source}`."
            ) from exc
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Cluster profile is not valid TOML: {exc}") from exc

        return cls.from_dict(decoded)

    def create_config(
        self,
        *,
        job_name: str,
        nodes: int | None = None,
        tasks_per_node: int | None = None,
        cpus_per_task: int | None = None,
        wall_time: str | None = None,
        partition: str | None = None,
        clear_partition: bool = False,
        memory: str | None = None,
        distribution: str | None = None,
        mail_type: str | None = None,
        log_directory: Path | None = None,
        modules: list[str] | tuple[str, ...] | None = None,
        module_purge: bool | None = None,
        conda_env: str | None = None,
        clear_conda: bool = False,
        cpu_bind: str | None = None,
        clear_cpu_bind: bool = False,
        use_numactl: bool | None = None,
        numa_policy: str | None = None,
    ) -> SlurmConfig:
        overrides: dict[str, object] = {
            "nodes": nodes,
            "tasks_per_node": tasks_per_node,
            "cpus_per_task": cpus_per_task,
            "wall_time": wall_time,
            "partition": partition,
            "memory": memory,
            "distribution": distribution,
            "mail_type": mail_type,
            "log_directory": log_directory,
            "modules": modules,
            "module_purge": module_purge,
            "conda_env": conda_env,
            "cpu_bind": cpu_bind,
            "use_numactl": use_numactl,
            "numa_policy": numa_policy,
        }
        arguments = cast(dict[str, object], attrs.asdict(self.defaults, recurse=False))
        arguments.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
        for key, clear in (
            ("partition", clear_partition),
            ("conda_env", clear_conda),
            ("cpu_bind", clear_cpu_bind),
        ):
            if not isinstance(cast(object, clear), bool):
                raise TypeError(f"`clear_{key}` must be boolean.")
            if clear:
                arguments[key] = None

        partition = cast(str | None, arguments["partition"])
        limits = None if partition is None else self.partitions.get(partition)
        if use_numactl is None and limits is not None and limits.use_numactl is not None:
            arguments["use_numactl"] = limits.use_numactl

        return cast(Callable[..., SlurmConfig], SlurmConfig)(
            profile_name=self.name,
            partition_limits=self.partitions,
            job_name=job_name,
            **arguments,
        )


GENERIC_PROFILE: ClusterProfile = ClusterProfile()
