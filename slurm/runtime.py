import argparse
import fcntl
import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import cast

from rmtpy.serialization import json_value
from rmtpy.simulations import (
    ResonanceStatisticsSimulation,
    Simulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.base_simulation import MANIFEST_FILE_NAME, SimulationManifest
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference

from .configuration import ScientificSpec

SPEC_FILE_NAME: str = "spec.json"
WORKSPACE_MARKER: str = ".rmtpy-slurm-workspace"
PRODUCTION_DIRECTORY_NAME: str = "production"
COMPLETE_MARKER: str = "complete"


class RuntimeArguments(argparse.Namespace):
    command: str = ""
    work_dir: Path = Path(".")
    spec_json: str = ""


def prepare_workspace(work_directory: str | Path, spec: ScientificSpec, /) -> Path:
    work_directory = Path(work_directory)
    try:
        work_directory.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"Workspace `{work_directory}` already exists.") from exc
    (work_directory / WORKSPACE_MARKER).touch(exist_ok=False)
    with (work_directory / SPEC_FILE_NAME).open("x", encoding="utf-8") as file:
        _ = file.write(
            json.dumps(spec.to_dict(), allow_nan=False, ensure_ascii=False, indent=2)
        )
        _ = file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    (work_directory / PRODUCTION_DIRECTORY_NAME).mkdir()

    return work_directory


def load_spec(work_directory: str | Path, /) -> ScientificSpec:
    work_directory = Path(work_directory)
    if not (work_directory / WORKSPACE_MARKER).is_file():
        raise ValueError(f"`{work_directory}` is not an RMTPy Slurm workspace.")

    return ScientificSpec.from_json(
        (work_directory / SPEC_FILE_NAME).read_text(encoding="utf-8")
    )


def run_production_rank(work_directory: str | Path, /) -> Path:
    work_directory = Path(work_directory)
    spec = load_spec(work_directory)
    try:
        rank = int(os.environ["SLURM_PROCID"])
        tasks = int(os.environ["SLURM_NTASKS"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError(
            "Distributed runtime commands must be launched by `srun`."
        ) from exc
    if tasks != spec.tasks:
        raise ValueError(f"Slurm launched {tasks} tasks; the job expects {spec.tasks}.")
    if not 0 <= rank < tasks:
        raise ValueError(f"Invalid Slurm process rank {rank} for {tasks} tasks.")

    rank_directory = work_directory / PRODUCTION_DIRECTORY_NAME / f"job_{rank}_outputs"
    rank_directory.mkdir()
    simulation = spec.create_simulation(rank=rank)
    if isinstance(simulation, ResonanceStatisticsSimulation):
        _share_weisskopf_reference(work_directory, simulation)
    simulation.execute()

    destination = simulation.save(rank_directory)
    (rank_directory / COMPLETE_MARKER).touch(exist_ok=False)
    return destination


def _share_weisskopf_reference(
    directory: Path, simulation: ResonanceStatisticsSimulation
) -> None:
    target = directory / "weisskopf_reference.npz"
    with (directory / ".weisskopf.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            reference = WeisskopfReference.load(target)
        else:
            reference = WeisskopfReference.compute(simulation.compound)
            with tempfile.TemporaryDirectory(
                prefix=".weisskopf-", dir=directory
            ) as temporary:
                staged = Path(temporary)
                reference.save(directory=staged)
                os.replace(staged / reference.to_path, target)
        simulation.use_weisskopf_reference(reference)


def merge_production(work_directory: str | Path, /) -> Path:
    work_directory = Path(work_directory)
    spec = load_spec(work_directory)
    production_directory = work_directory / PRODUCTION_DIRECTORY_NAME
    _validate_production_ranks(production_directory, spec)

    parameters = cast(dict[str, object], spec.manifest.configuration["parameters"])
    theory_policy = parameters.get("compute_theory")
    if theory_policy is not None and not isinstance(theory_policy, bool):
        raise TypeError("The aggregation theory policy must be a boolean.")
    aggregate = Simulation.aggregate(production_directory, compute_theory=theory_policy)
    if aggregate.execution_state is not ExecutionState.COMPLETE:
        raise RuntimeError("Aggregated simulation is not complete.")
    aggregate.manifest.configuration.clear()
    aggregate.manifest.configuration.update(deepcopy(spec.manifest.configuration))
    final_state = aggregate.manifest.rng["final_state"]
    bit_generator = aggregate.manifest.rng["bit_generator"]
    aggregate.manifest.rng.clear()
    aggregate.manifest.rng.update(
        {
            "policy": "numpy.random.SeedSequence",
            "bit_generator": bit_generator,
            "seed": json_value(spec.master_seed),
            "state_policy": "deterministic_child_streams",
            "spawn_policy": {"production": "spawn_key=(rank,)"},
            "final_state": final_state,
        }
    )
    aggregate.manifest.execution["distributed"] = {
        "scheduler": "slurm",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "tasks": spec.tasks,
        "realizs_per_task": spec.realizs_per_task,
        "total_realizs": spec.total_realizs,
        "workspace_policy": "remove_on_success_retain_on_failure",
    }
    destination = aggregate.save(spec.directory)
    if spec.plot:
        if isinstance(aggregate, TimeDelayStatisticsSimulation):
            spectral_directory = spec.plot_arguments.get("spectral_statistics_directory")
            if spectral_directory is not None and not isinstance(spectral_directory, str):
                raise TypeError(
                    "Spectral statistics directory must be a nonempty string."
                )
            aggregate.plot(destination, spectral_statistics_directory=spectral_directory)
        else:
            aggregate.plot(destination)

    if not (work_directory / WORKSPACE_MARKER).is_file():
        raise ValueError(f"Refusing to remove unmarked workspace `{work_directory}`.")
    shutil.rmtree(work_directory)

    return destination


def _validate_production_ranks(production_directory: Path, spec: ScientificSpec) -> None:
    for rank in range(spec.tasks):
        rank_directory = production_directory / f"job_{rank}_outputs"
        if not (rank_directory / COMPLETE_MARKER).is_file():
            raise ValueError(f"Production rank {rank} did not complete.")
        manifests = tuple(rank_directory.rglob(MANIFEST_FILE_NAME))
        if len(manifests) != 1:
            raise ValueError(f"Production rank {rank} must contain exactly one manifest.")
        manifest = SimulationManifest.create_manifest_from_path(manifests[0])
        if manifest.configuration != spec.configuration_for_rank(rank):
            raise ValueError(f"Production rank {rank} has an incompatible configuration.")
        if manifest.rng["seed"] != json_value(spec.child_seed(rank)):
            raise ValueError(f"Production rank {rank} has an incompatible seed.")
        if manifest.dtype != spec.manifest.dtype:
            raise ValueError(f"Production rank {rank} has incompatible dtypes.")

    expected = {f"job_{rank}_outputs" for rank in range(spec.tasks)}
    if {path.name for path in production_directory.iterdir()} != expected:
        raise ValueError("Production directory contains unexpected contributions.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m slurm.runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    _ = prepare.add_argument("--work-dir", type=Path, required=True)
    _ = prepare.add_argument("--spec-json", required=True)

    for command in ("worker", "merge"):
        subparser = subparsers.add_parser(command)
        _ = subparser.add_argument("--work-dir", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv, namespace=RuntimeArguments())
    if arguments.command == "prepare":
        destination = prepare_workspace(
            arguments.work_dir,
            ScientificSpec.from_json(arguments.spec_json),
        )
    elif arguments.command == "worker":
        destination = run_production_rank(arguments.work_dir)
    elif arguments.command == "merge":
        destination = merge_production(arguments.work_dir)
    else:
        raise AssertionError(f"Unknown runtime command {arguments.command!r}.")

    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
