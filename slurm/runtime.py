import argparse
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

import attrs

from rmtpy.plans import capacity, validate_capacity
from rmtpy.records import Receipt, canonical, digest, environment
from rmtpy.simulations import (
    ResonanceStatisticsSimulation,
    Simulation,
)
from rmtpy.simulations.base_simulation import MANIFEST_FILE_NAME, SimulationManifest
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.realizations import payload_hash, sample_digest, verify_payloads
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference

from . import spectra
from .configuration import ScientificSpec, SpectralRequest, StateRequest, WidthRequest

SPEC_FILE_NAME = "spec.json"
WORKSPACE_MARKER = ".rmtpy-slurm-workspace"
PRODUCTION_DIRECTORY_NAME = "production"
EMPTY_DIRECTORY_NAME = "empty"
COMPLETE_MARKER = "receipt.json"
REFERENCE_FILE = "weisskopf_reference.npz"


def _write(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, allow_nan=False, ensure_ascii=False, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def _sequence(manifest: SimulationManifest) -> dict:
    (sequence,) = manifest.rng["sequences"]
    return {
        "generation": sequence["generation"],
        "seed": sequence["seed"],
        "stream": sequence["stream"],
    }


def _plan(manifest: SimulationManifest) -> dict:
    return {
        "sequence": _sequence(manifest),
        "measurement": manifest.rng["measurement"],
        "dtype": manifest.dtype,
        "contacts": manifest.rng.get("contacts"),
    }


def prepare_workspace(
    work_directory: str | Path, spec: ScientificSpec, /, *, scheduler: str = "slurm"
) -> Path:
    if scheduler not in ("local", "slurm"):
        raise ValueError("Unknown worker scheduler.")
    workspace = Path(work_directory)
    if Path(spec.directory).resolve().is_relative_to(workspace.resolve()):
        raise ValueError("The result must be outside the disposable workspace.")
    simulation = None
    if isinstance(spec.manifest, SpectralRequest):
        plan = spec.manifest.plan()
        plan_id = plan.id
        if isinstance(spec.manifest, (StateRequest, WidthRequest)):
            spec.manifest.validate_prefix(spec.directory)
        if scheduler == "local":
            validate_capacity(plan, workers=spec.tasks, count=spec.total_realizs)
        reserve = (
            capacity(plan, workers=1, count=spec.total_realizs)["storage"]
            + 8192 * spec.tasks
        )
        for root in (workspace, Path(spec.directory)):
            while not root.exists():
                root = root.parent
            if reserve > shutil.disk_usage(root).free:
                raise OSError("Insufficient space for staged and published rows.")
    else:
        simulation = spec.create_simulation()
        plan = _plan(spec.manifest)
        requested = canonical(spec.manifest.configuration)
        reproduced = canonical(simulation.manifest.configuration)
        if requested != reproduced or canonical(plan) != canonical(
            _plan(simulation.manifest)
        ):
            raise ValueError(
                "Job description does not reproduce the requested measurement."
            )
        plan_id = digest(plan)
    workspace.mkdir(parents=True)
    _write(workspace / SPEC_FILE_NAME, spec.to_dict())
    reference = None
    if isinstance(simulation, ResonanceStatisticsSimulation):
        normalization = WeisskopfReference.compute(simulation.compound)
        normalization._save_archive(workspace / REFERENCE_FILE)
        reference = payload_hash(workspace / REFERENCE_FILE)
    (workspace / PRODUCTION_DIRECTORY_NAME).mkdir()
    (workspace / EMPTY_DIRECTORY_NAME).mkdir()
    _write(
        workspace / WORKSPACE_MARKER,
        {
            "attempt": uuid4().hex,
            "scheduler": scheduler,
            "job_id": os.environ.get("SLURM_JOB_ID") if scheduler == "slurm" else None,
            "workspace": str(workspace.resolve()),
            "allocation": payload_hash(workspace / SPEC_FILE_NAME),
            "plan": plan_id,
            "sequence": None if simulation is None else digest(_sequence(spec.manifest)),
            "environment": dict(environment()),
            "reference": reference,
            "prefix": spec.manifest.prefix
            if isinstance(spec.manifest, (StateRequest, WidthRequest))
            else None,
        },
    )
    return workspace


def _load_job(workspace: Path) -> tuple[ScientificSpec, dict]:
    marker = workspace / WORKSPACE_MARKER
    if workspace.is_symlink() or marker.is_symlink() or not marker.is_file():
        raise ValueError(f"`{workspace}` is not an RMTPy Slurm workspace.")
    job = json.loads(marker.read_text(encoding="utf-8"))
    path = workspace / SPEC_FILE_NAME
    if (
        job["workspace"] != str(workspace.resolve())
        or job["scheduler"] not in ("local", "slurm")
        or job["job_id"]
        != (os.environ.get("SLURM_JOB_ID") if job["scheduler"] == "slurm" else None)
        or job["allocation"] != payload_hash(path)
    ):
        raise ValueError("Workspace, job or allocation changed after preparation.")
    spec = ScientificSpec.from_json(path.read_text(encoding="utf-8"))
    prefix = (
        spec.manifest.prefix
        if isinstance(spec.manifest, (StateRequest, WidthRequest))
        else None
    )
    if job["prefix"] != prefix:
        raise ValueError("Named prefix changed after preparation.")
    if isinstance(spec.manifest, SpectralRequest):
        if (
            job["plan"] != spec.manifest.plan().id
            or job["sequence"] is not None
            or job["reference"] is not None
        ):
            raise ValueError("Indexed plan changed after preparation.")
    elif job["plan"] != digest(_plan(spec.manifest)) or job["sequence"] != digest(
        _sequence(spec.manifest)
    ):
        raise ValueError("Scientific plan changed after preparation.")
    if Path(spec.directory).resolve().is_relative_to(workspace.resolve()):
        raise ValueError("The result must be outside the disposable workspace.")
    directories = {PRODUCTION_DIRECTORY_NAME, EMPTY_DIRECTORY_NAME}
    allowed = {SPEC_FILE_NAME, WORKSPACE_MARKER, "merge-errors.log"} | directories
    if (
        isinstance(spec.manifest, SimulationManifest)
        and spec.manifest.simulation_class is ResonanceStatisticsSimulation
    ):
        if job["reference"] != payload_hash(workspace / REFERENCE_FILE):
            raise ValueError("Shared Weisskopf reference changed after preparation.")
        allowed.add(REFERENCE_FILE)
    for entry in workspace.iterdir():
        if (
            entry.is_symlink()
            or entry.name not in allowed
            or (entry.name not in directories and not entry.is_file())
        ):
            raise ValueError(f"Unexpected workspace entry `{entry.name}`.")
    for name in directories:
        if not (workspace / name).is_dir():
            raise ValueError(f"Invalid workspace directory `{name}`.")
    return spec, job


def load_spec(work_directory: str | Path, /) -> ScientificSpec:
    spec, _ = _load_job(Path(work_directory))
    return spec


def _files(directory: Path) -> dict[str, str]:
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in `{directory}`.")
        if path != directory / COMPLETE_MARKER and not path.is_dir():
            files[str(path.relative_to(directory))] = payload_hash(path)
    return files


def _receipt(
    job: dict,
    rank: int,
    assigned: tuple[int, ...],
    payloads: dict[str, str],
    manifest: SimulationManifest | None,
) -> dict:
    draws = []
    failures = []
    if manifest is not None:
        (sequence,) = manifest.rng["sequences"]
        if (
            digest(_plan(manifest)) != job["plan"]
            or sequence["environment"] != job["environment"]
            or manifest.execution["execution_state"] != ExecutionState.COMPLETE
        ):
            raise ValueError(f"Rank {rank} has inconsistent measurement or environment.")
        draws = sequence["draws"]
        failures = manifest.rng["failures"]
    observed = [draw["index"] for draw in draws]
    if canonical(observed) != canonical(assigned) or failures:
        raise ValueError(f"Rank {rank} did not measure its exact assignment.")
    return {
        "attempt": job["attempt"],
        "scheduler": job["scheduler"],
        "job_id": job["job_id"],
        "allocation": job["allocation"],
        "plan": job["plan"],
        "sequence": job["sequence"],
        "reference": job["reference"],
        "rank": rank,
        "assigned": list(assigned),
        "observed": observed,
        "inputs": digest(draws),
        "probes": digest(manifest.rng["probes"]) if manifest else None,
        "environment": job["environment"],
        "count": len(observed),
        "failures": failures,
        "payloads": payloads,
    }


def run_production_rank(work_directory: str | Path, /) -> Path:
    try:
        rank = int(os.environ["SLURM_PROCID"])
        tasks = int(os.environ["SLURM_NTASKS"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Missing or invalid Slurm rank or task count.") from exc
    return _run_rank(Path(work_directory), rank, tasks, scheduler="slurm")


def run_local(spec: ScientificSpec, *, workspace: Path) -> Path:
    prepare_workspace(workspace, spec, scheduler="local")
    with ProcessPoolExecutor(
        max_workers=spec.tasks, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        futures = [
            workers.submit(_run_rank, workspace, rank, spec.tasks, scheduler="local")
            for rank in reversed(range(spec.tasks))
        ]
        for future in as_completed(futures):
            future.result()
    return merge_production(workspace)


def _run_rank(workspace: Path, rank: int, tasks: int, *, scheduler: str) -> Path:
    spec, job = _load_job(workspace)
    if scheduler != job["scheduler"] or tasks != spec.tasks:
        raise ValueError("Worker launch differs from the prepared task layout.")
    assigned = spec.assigned_indices(rank)
    parent = PRODUCTION_DIRECTORY_NAME if assigned else EMPTY_DIRECTORY_NAME
    directory = workspace / parent / f"job_{rank}_outputs"
    directory.mkdir()
    simulation = None
    destination = directory
    try:
        if dict(environment()) != job["environment"]:
            raise ValueError("Worker numerical environment changed after preparation.")
        if isinstance(spec.manifest, SpectralRequest):
            receipt = spectra.measure_rank(spec.manifest, directory, job, rank, assigned)
            _write(directory / COMPLETE_MARKER, receipt)
            return directory
        if assigned:
            simulation = spec.create_simulation(rank=rank)
            if digest(_plan(simulation.manifest)) != job["plan"]:
                raise ValueError("Worker measurement differs from the prepared job.")
            if isinstance(simulation, ResonanceStatisticsSimulation):
                simulation.use_weisskopf_reference(
                    WeisskopfReference.load(workspace / REFERENCE_FILE)
                )
            simulation.execute()
            destination = simulation._save(directory)
        receipt = _receipt(
            job,
            rank,
            assigned,
            _files(directory),
            simulation.manifest if simulation else None,
        )
        _write(directory / COMPLETE_MARKER, receipt)
    except Exception as error:
        _write(
            directory / "failure.json",
            {
                "attempt": job["attempt"],
                "rank": rank,
                "assigned": list(assigned),
                "reason": str(error),
                "evidence": simulation.manifest.rng if simulation else None,
            },
        )
        raise
    return destination


def _validate_production_ranks(
    workspace: Path, spec: ScientificSpec, job: dict
) -> list[Receipt] | list[dict]:
    expected = {PRODUCTION_DIRECTORY_NAME: set(), EMPTY_DIRECTORY_NAME: set()}
    receipts = []
    plan = spec.manifest.plan() if isinstance(spec.manifest, SpectralRequest) else None
    for rank in range(spec.tasks):
        assigned = spec.assigned_indices(rank)
        parent = PRODUCTION_DIRECTORY_NAME if assigned else EMPTY_DIRECTORY_NAME
        directory = workspace / parent / f"job_{rank}_outputs"
        expected[parent].add(directory)
        marker = directory / COMPLETE_MARKER
        if directory.is_symlink() or marker.is_symlink() or not marker.is_file():
            raise ValueError(f"Production rank {rank} did not complete.")
        receipt = json.loads(marker.read_text(encoding="utf-8"))
        payloads = _files(directory)
        if not isinstance(receipt, dict) or receipt.get("payloads") != payloads:
            raise ValueError(f"Rank {rank} payloads changed after worker completion.")
        if plan is not None:
            receipts.append(
                spectra.read_receipt(
                    directory,
                    job,
                    rank,
                    assigned,
                    payloads,
                    receipt,
                    plan,
                )
            )
            continue
        manifest = None
        if assigned:
            manifests = list(directory.rglob(MANIFEST_FILE_NAME))
            if len(manifests) != 1:
                raise ValueError(f"Rank {rank} must contain exactly one manifest.")
            manifest = SimulationManifest.create_manifest_from_path(manifests[0])
            if manifest.execution.get("sample_digest") != sample_digest(manifest):
                raise ValueError(f"Rank {rank} sample identity changed.")
            expected_configuration = spec.create_simulation(
                rank=rank
            ).manifest.configuration
            if canonical(manifest.configuration) != canonical(expected_configuration):
                raise ValueError(f"Rank {rank} has an incompatible configuration.")
        elif receipt["payloads"]:
            raise ValueError(f"Empty rank {rank} supplied a payload.")
        verified = _receipt(job, rank, assigned, payloads, manifest)
        if canonical(receipt) != canonical(verified):
            raise ValueError(f"Invalid receipt for rank {rank}.")
        receipts.append(verified)
    for name, directories in expected.items():
        if set((workspace / name).iterdir()) != directories:
            raise ValueError("Workspace contains unexpected contributions.")
    return receipts


def _publish(aggregate: Simulation, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".publishing-") as temporary:
        staged = aggregate._save(Path(temporary))
        destination = root / staged.relative_to(temporary)
        if destination.exists():
            raise FileExistsError(destination)
        reopened = Simulation.load(staged)
        if canonical(attrs.asdict(reopened.manifest)) != canonical(
            attrs.asdict(aggregate.manifest)
        ):
            raise ValueError("Saved aggregate metadata changed during publication.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(destination)
    aggregate._after_persist(destination)
    return destination


def merge_production(work_directory: str | Path, /) -> Path:
    workspace = Path(work_directory)
    spec, job = _load_job(workspace)
    try:
        if isinstance(spec.manifest, (StateRequest, WidthRequest)):
            spec.manifest.validate_prefix(spec.directory)
        receipts = _validate_production_ranks(workspace, spec, job)
        if isinstance(spec.manifest, SpectralRequest):
            destination = spectra.merge(workspace, spec, job, receipts)
        else:
            destination = _merge_summaries(workspace, spec, job, receipts)
        if _load_job(workspace)[1] != job:
            raise ValueError("Workspace changed before cleanup.")
    except Exception as error:
        with (workspace / "merge-errors.log").open("a", encoding="utf-8") as log:
            print(type(error).__name__, str(error), file=log)
        raise
    shutil.rmtree(workspace)
    return destination


def _merge_summaries(
    workspace: Path, spec: ScientificSpec, job: dict, receipts: list[dict]
) -> Path:
    parameters = spec.manifest.configuration["parameters"]
    theory_policy = parameters.get("compute_theory")
    if theory_policy is not None and not isinstance(theory_policy, bool):
        raise TypeError("The aggregation theory policy must be a boolean.")
    aggregate = Simulation.aggregate(
        workspace / PRODUCTION_DIRECTORY_NAME, compute_theory=theory_policy
    )
    (sequence,) = aggregate.manifest.rng["sequences"]
    if (
        aggregate.execution_state is not ExecutionState.COMPLETE
        or canonical(aggregate.manifest.configuration)
        != canonical(spec.manifest.configuration)
        or digest(_plan(aggregate.manifest)) != job["plan"]
        or sequence["environment"] != job["environment"]
    ):
        raise ValueError("Aggregate differs from the prepared job.")
    draws = sequence["draws"]
    probes = digest(aggregate.manifest.rng["probes"])
    start = 0
    for receipt in receipts:
        if receipt["count"] and receipt["probes"] != probes:
            raise ValueError("Aggregate probe values differ from the workers.")
        end = start + receipt["count"]
        if digest(draws[start:end]) != receipt["inputs"]:
            raise ValueError("Aggregate evidence differs from the workers.")
        start = end
    if start != len(draws):
        raise ValueError("Unexpected aggregate membership.")
    aggregate.manifest.execution["distributed"] = {
        "scheduler": job["scheduler"],
        "job_id": job["job_id"],
        "attempt": job["attempt"],
        "tasks": spec.tasks,
        "total_realizs": spec.total_realizs,
        "receipts": receipts,
    }
    destination = _publish(aggregate, Path(spec.directory))
    if spec.plot:
        aggregate.plot(destination, **spec.plot_arguments)
    verify_payloads(aggregate.manifest, destination)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m slurm.runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "worker", "merge"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "prepare":
        destination = prepare_workspace(
            arguments.work_dir,
            ScientificSpec.from_json(sys.stdin.read()),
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
