import argparse
import json
import multiprocessing
import os
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

from rmtpy.plans import capacity, validate_capacity
from rmtpy.records import Receipt, environment
from rmtpy.simulations.realizations import payload_hash

from . import spectra
from .configuration import ContactRequest, ScientificSpec, StateRequest

SPEC_FILE_NAME = "spec.json"
WORKSPACE_MARKER = ".rmtpy-slurm-workspace"
PRODUCTION_DIRECTORY_NAME = "production"
EMPTY_DIRECTORY_NAME = "empty"
COMPLETE_MARKER = "receipt.json"


def _write(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, allow_nan=False, ensure_ascii=False, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def prepare_workspace(
    work_directory: str | Path, spec: ScientificSpec, /, *, scheduler: str = "slurm"
) -> Path:
    if scheduler not in ("local", "slurm"):
        raise ValueError("Unknown worker scheduler.")
    workspace = Path(work_directory)
    if Path(spec.directory).resolve().is_relative_to(workspace.resolve()):
        raise ValueError("The result must be outside the disposable workspace.")
    plan = spec.manifest.plan()
    plan_id = plan.id
    if isinstance(spec.manifest, (StateRequest, ContactRequest)):
        spec.manifest.validate_prefix(spec.directory)
    if scheduler == "local":
        validate_capacity(plan, workers=spec.tasks, count=spec.total_realizs)
    reserve = (
        capacity(plan, workers=1, count=spec.total_realizs)["storage"] + 8192 * spec.tasks
    )
    for root in (workspace, Path(spec.directory)):
        while not root.exists():
            root = root.parent
        if reserve > shutil.disk_usage(root).free:
            raise OSError("Insufficient space for staged and published rows.")
    workspace.mkdir(parents=True)
    _write(workspace / SPEC_FILE_NAME, spec.to_dict())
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
            "environment": dict(environment()),
            "prefix": spec.manifest.prefix
            if isinstance(spec.manifest, (StateRequest, ContactRequest))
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
        not isinstance(job, dict)
        or set(job)
        != {
            "attempt",
            "scheduler",
            "job_id",
            "workspace",
            "allocation",
            "plan",
            "environment",
            "prefix",
        }
        or job["workspace"] != str(workspace.resolve())
        or job["scheduler"] not in ("local", "slurm")
        or job["job_id"]
        != (os.environ.get("SLURM_JOB_ID") if job["scheduler"] == "slurm" else None)
        or job["allocation"] != payload_hash(path)
    ):
        raise ValueError("Workspace, job or allocation changed after preparation.")
    spec = ScientificSpec.from_json(path.read_text(encoding="utf-8"))
    prefix = (
        spec.manifest.prefix
        if isinstance(spec.manifest, (StateRequest, ContactRequest))
        else None
    )
    if job["prefix"] != prefix:
        raise ValueError("Named prefix changed after preparation.")
    if job["plan"] != spec.manifest.plan().id:
        raise ValueError("Indexed plan changed after preparation.")
    if Path(spec.directory).resolve().is_relative_to(workspace.resolve()):
        raise ValueError("The result must be outside the disposable workspace.")
    directories = {PRODUCTION_DIRECTORY_NAME, EMPTY_DIRECTORY_NAME}
    allowed = {SPEC_FILE_NAME, WORKSPACE_MARKER, "merge-errors.log"} | directories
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
    try:
        if dict(environment()) != job["environment"]:
            raise ValueError("Worker numerical environment changed after preparation.")
        receipt = spectra.measure_rank(spec.manifest, directory, job, rank, assigned)
        _write(directory / COMPLETE_MARKER, receipt)
        return directory
    except Exception as error:
        _write(
            directory / "failure.json",
            {
                "attempt": job["attempt"],
                "rank": rank,
                "assigned": list(assigned),
                "reason": str(error),
            },
        )
        raise


def _validate_production_ranks(
    workspace: Path, spec: ScientificSpec, job: dict
) -> list[Receipt]:
    expected = {PRODUCTION_DIRECTORY_NAME: set(), EMPTY_DIRECTORY_NAME: set()}
    receipts = []
    plan = spec.manifest.plan()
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
    for name, directories in expected.items():
        if set((workspace / name).iterdir()) != directories:
            raise ValueError("Workspace contains unexpected contributions.")
    return receipts


def merge_production(work_directory: str | Path, /) -> Path:
    workspace = Path(work_directory)
    spec, job = _load_job(workspace)
    try:
        if isinstance(spec.manifest, (StateRequest, ContactRequest)):
            spec.manifest.validate_prefix(spec.directory)
        receipts = _validate_production_ranks(workspace, spec, job)
        destination = spectra.merge(workspace, spec, job, receipts)
        if _load_job(workspace)[1] != job:
            raise ValueError("Workspace changed before cleanup.")
    except Exception as error:
        with (workspace / "merge-errors.log").open("a", encoding="utf-8") as log:
            print(type(error).__name__, str(error), file=log)
        raise
    shutil.rmtree(workspace)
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
