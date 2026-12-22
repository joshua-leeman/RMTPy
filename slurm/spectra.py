import json
import os
import tempfile
from pathlib import Path

import numpy as np

from rmtpy import api, sampling
from rmtpy.records import Observation, Receipt, canonical, digest
from rmtpy.simulations.realizations import payload_hash

from .configuration import ScientificSpec, SpectralRequest


def assignment_id(job: dict) -> str:
    return json.dumps(
        {name: job[name] for name in ("scheduler", "job_id", "allocation", "attempt")},
        sort_keys=True,
        separators=(",", ":"),
    )


def _metadata(receipt: Receipt, payloads: dict) -> dict:
    draws = []
    for row in receipt.observations:
        fields = vars(row).copy()
        del fields["energies"]
        draws.append(fields)
    return {
        "attempt": receipt.attempt,
        "rank": receipt.worker,
        "plan": receipt.plan_id,
        "assigned": receipt.indices,
        "observed": [row.index for row in receipt.observations],
        "inputs": digest(draws),
        "environment": dict(receipt.environment),
        "count": len(draws),
        "failures": [item for item in draws if item["reason"] != "ok"],
        "payloads": payloads,
        "rows": draws,
        "elapsed_ns": receipt.elapsed_ns,
        "checksum": receipt.checksum,
    }


def _read_levels(path: Path, count: int, dimension: int) -> np.ndarray:
    with path.open("rb") as stream:
        levels = np.load(stream, allow_pickle=False)
        if (
            levels.shape != (count, dimension)
            or levels.dtype != np.float64
            or stream.read(1)
        ):
            raise ValueError("Invalid spectral payload.")
        return levels


def measure_rank(
    request: SpectralRequest, directory: Path, job: dict, rank: int, assigned: tuple
) -> dict:
    plan = request.plan()
    if job["plan"] != plan.id:
        raise ValueError("Worker measurement differs from the prepared job.")
    task = sampling.Assignment(rank, assigned, assignment_id(job))
    receipt = sampling._worker(plan, task)
    payloads = {}
    if assigned:
        levels = np.stack([row.energies for row in receipt.observations])
        path = directory / "energies.npy"
        with path.open("xb") as output:
            np.save(output, levels, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())
        reopened = _read_levels(path, len(assigned), plan.dimension)
        if reopened.tobytes() != levels.tobytes():
            raise ValueError("Worker levels changed during staging.")
        payloads[path.name] = payload_hash(path)
    return _metadata(receipt, payloads)


def read_receipt(directory, job, rank, assigned, payloads, record, dimension):
    expected = {"receipt.json", "energies.npy"} if assigned else {"receipt.json"}
    if {path.name for path in directory.iterdir()} != expected:
        raise ValueError("Unexpected spectral contribution.")
    if record.get("environment") != job["environment"]:
        raise ValueError("Worker environment differs from the prepared job.")
    if assigned:
        levels = _read_levels(directory / "energies.npy", len(assigned), dimension)
    else:
        levels = ()
    try:
        receipt = Receipt(
            worker=rank,
            indices=assigned,
            observations=tuple(
                Observation(**data, energies=row)
                for data, row in zip(record["rows"], levels, strict=True)
            ),
            attempt=assignment_id(job),
            plan_id=job["plan"],
            environment=tuple(sorted(job["environment"].items())),
            elapsed_ns=record["elapsed_ns"],
            checksum=record["checksum"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed spectral receipt.") from error
    if canonical(record) != canonical(_metadata(receipt, payloads)):
        raise ValueError(f"Invalid spectral receipt for rank {rank}.")
    return receipt


def _save_power(run, arguments: dict, *, plot: bool) -> None:

    statistic = {"kind": "power", "coordinate": "raw", "window": None, **arguments}
    power = api.estimate(run, statistic=statistic, uncertainty="delete_draw")
    identifier = api.attach(run, power)
    print("Power estimate", identifier)
    if not plot:
        return
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots()
    try:
        api.plot(api.load(identifier, store=run.store), axes=axis, predictions=())
        with (run.store / f"{identifier}.png").open("xb") as file:
            figure.savefig(file, format="png")
    finally:
        plt.close(figure)


def merge(
    workspace: Path, spec: ScientificSpec, job: dict, receipts: list[Receipt]
) -> Path:
    plan = spec.manifest.plan()
    tasks = sampling._assignments(spec.indices, spec.tasks, attempt=assignment_id(job))
    sample = sampling._collect(plan, tasks, receipts)
    run = api.save(sample, store=spec.directory)
    private = Path(tempfile.mkdtemp(dir=workspace.parent))
    offline = workspace.rename(private / "offline")
    try:
        reopened = api.load(run.id, store=spec.directory)
        if reopened.allocations != sample.allocations or [
            r.checksum for r in reopened.receipts
        ] != [r.checksum for r in sample.receipts]:
            raise ValueError("Published spectrum differs from worker contributions.")
    finally:
        offline.rename(workspace)
        private.rmdir()
    if spec.plot_arguments:
        _save_power(reopened, spec.plot_arguments, plot=spec.plot)
    return run.store / "objects" / run.id
