import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rmtpy import api, sampling
from rmtpy.records import Observation, Plan, Receipt, canonical, digest
from rmtpy.simulations.realizations import payload_hash

from .configuration import SWEEPS, ScientificSpec, SpectralRequest


def assignment_id(job: dict) -> str:
    fields = {
        name: job[name] for name in ("scheduler", "job_id", "allocation", "attempt")
    }
    if job.get("prefix") is not None:
        fields["prefix"] = job["prefix"]
    return json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
    )


def _layout(plan: Plan, count: int) -> dict:
    if not count:
        return {}
    d, t = plan.dimension, len(plan.times)
    axes = {"energies": ("draw", "level")}
    if plan.experiment == "states":
        axes.update(
            populations=("draw", "basis", "time"),
            norm_error=("draw", "time"),
            leakage=("draw", "time"),
        )
    sizes = dict(draw=count, level=d, basis=d, time=t)
    if plan.stores_centers:
        axes["evidence"] = ("draw", "center_component")
        sizes["center_component"] = d
    if plan.experiment == "delays":
        axes["packed"] = ("draw", "multiplier", "energy", "component")
        axes["evidence"] = ("draw", "multiplier", "energy", "diagnostic")
        sizes.update(zip(axes["packed"][1:], plan.packed_shape, strict=True))
        sizes["diagnostic"] = plan.evidence_shape[-1]
    if plan.experiment in ("transmission", *SWEEPS):
        grid = ("energy",) if plan.experiment == "transmission" else ("gap", "endpoint")
        axes["amplitudes"] = ("draw", "multiplier", *grid, "slot")
        axes["evidence"] = ("draw", "multiplier", *grid, "diagnostic")
        sizes.update(zip(axes["amplitudes"][1:], plan.amplitude_shape, strict=True))
        sizes["diagnostic"] = plan.evidence_shape[-1]
    if plan.experiment == "resonances":
        axes["poles"] = ("draw", "opening", "pole")
        axes["evidence"] = ("draw", "opening", "pole", "diagnostic")
        sizes.update(zip(axes["evidence"][1:], plan.evidence_shape, strict=True))
    if plan.experiment == "widths":
        axes["intensity"] = ("draw", "strength", "state", "channel")
        sizes.update(zip(axes["intensity"][1:], plan.intensity_shape, strict=True))
    return {
        name: dict(
            axes=labels,
            shape=tuple(sizes[label] for label in labels),
            dtype=np.dtype(
                np.complex128 if name in ("poles", "amplitudes") else np.float64
            ).str,
            order="C",
        )
        for name, labels in axes.items()
    }


def _metadata(receipt: Receipt, layout: dict, payloads: dict) -> dict:
    draws = []
    for row in receipt.observations:
        fields = vars(row).copy()
        for name in layout:
            del fields[name]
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
        "layout": layout,
        "payloads": payloads,
        "rows": draws,
        "elapsed_ns": receipt.elapsed_ns,
        "checksum": receipt.checksum,
    }


def _read_array(path: Path, layout: dict) -> np.ndarray:
    with path.open("rb") as stream:
        values = np.load(stream, allow_pickle=False)
        if (
            not isinstance(values, np.ndarray)
            or values.shape != layout["shape"]
            or values.dtype.str != layout["dtype"]
            or not values.flags.c_contiguous
            or stream.read(1)
        ):
            raise ValueError(f"Invalid worker payload {path.name}.")
        return values


def measure_rank(
    request: SpectralRequest, directory: Path, job: dict, rank: int, assigned: tuple
) -> dict:
    plan = request.plan()
    if job["plan"] != plan.id:
        raise ValueError("Worker measurement differs from the prepared job.")
    task = sampling.Assignment(rank, assigned, assignment_id(job))
    receipt = sampling._worker(plan, task)
    layout = _layout(plan, len(assigned))
    payloads = {}
    for name, description in layout.items():
        values = np.stack([getattr(row, name) for row in receipt.observations])
        path = directory / f"{name}.npy"
        with path.open("xb") as output:
            np.save(output, values, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())
        reopened = _read_array(path, description)
        if reopened.tobytes() != values.tobytes():
            raise ValueError(f"Worker {name} changed during staging.")
        payloads[path.name] = payload_hash(path)
    return _metadata(receipt, layout, payloads)


def read_receipt(directory, job, rank, assigned, payloads, record, plan):
    layout = _layout(plan, len(assigned))
    expected = {"receipt.json"} | {f"{name}.npy" for name in layout}
    if {path.name for path in directory.iterdir()} != expected:
        raise ValueError("Unexpected worker contribution.")
    if record.get("environment") != job["environment"]:
        raise ValueError("Worker environment differs from the prepared job.")
    arrays = {
        name: _read_array(directory / f"{name}.npy", description)
        for name, description in layout.items()
    }
    try:
        observations = []
        for position, (index, fields) in enumerate(
            zip(assigned, record["rows"], strict=True)
        ):
            if type(fields["index"]) is not int or fields["index"] != index:
                raise ValueError("Observation outside the assigned position.")
            values = {name: array[position] for name, array in arrays.items()}
            observations.append(Observation(**fields, **values))
        receipt = Receipt(
            worker=rank,
            indices=assigned,
            observations=tuple(observations),
            attempt=assignment_id(job),
            plan_id=job["plan"],
            environment=tuple(sorted(job["environment"].items())),
            elapsed_ns=record["elapsed_ns"],
            checksum=record["checksum"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed worker receipt.") from error
    if (
        type(receipt.elapsed_ns) is not int
        or canonical(record) != canonical(_metadata(receipt, layout, payloads))
        or sampling._checksum(receipt) != receipt.checksum
    ):
        raise ValueError(f"Invalid worker receipt for rank {rank}.")
    return receipt


def _plot(run, identifier, quantity, **settings):
    from matplotlib import pyplot as plt

    if run.plan.experiment == "delays":
        figure, axis = plt.subplots(2, sharex=True, figsize=(9, 8), layout="constrained")
    elif run.plan.experiment == "correlations":
        figure, axis = plt.subplots(2, sharex=True, figsize=(8, 8), layout="constrained")
    elif run.plan.experiment == "resonances":
        figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    else:
        figure, axis = plt.subplots()
    try:
        estimate = api.load(identifier, store=run.store)
        api.plot(estimate, axes=axis, predictions=(), quantity=quantity, **settings)
        destination = run.store / f"{identifier}.png"
        with tempfile.NamedTemporaryFile(dir=run.store) as file:
            figure.savefig(file, format="png")
            file.flush()
            try:
                os.link(file.name, destination)
            except FileExistsError:
                if destination.is_symlink() or payload_hash(destination) != payload_hash(
                    Path(file.name)
                ):
                    raise
    finally:
        plt.close(figure)


def _save_estimate(run, spec: ScientificSpec) -> None:
    uncertainty = "delete_draw"
    settings = {}
    if run.plan.experiment == "delays":
        if not spec.plot_arguments:
            return
        statistic = {"kind": "delays", **spec.plot_arguments}
        settings["overlay"] = statistic.pop("overlay", None)
        quantity = None
    elif run.plan.experiment in SWEEPS:
        if not spec.plot:
            return
        uncertainty = "delete_group"
        statistic = {"kind": run.plan.experiment, "groups": 3}
        quantity = None
    elif run.plan.experiment == "widths":
        if not spec.plot_arguments:
            return
        statistic = {"kind": "widths", **spec.plot_arguments}
        quantity = None
    elif run.plan.experiment == "transmission":
        if not spec.plot:
            return
        statistic = {"kind": "transmission"}
        quantity = "T"
    elif run.plan.experiment == "states":
        if not spec.plot:
            return
        statistic = {"kind": "populations"}
        quantity = "survival"
    else:
        if not spec.plot_arguments:
            return
        statistic = {
            "kind": "open_powers" if run.plan.experiment == "resonances" else "power",
            "coordinate": "raw",
            "window": None,
            **spec.plot_arguments,
        }
        quantity = None
    estimate = api.estimate(run, statistic=statistic, uncertainty=uncertainty)
    identifier = api.attach(run, estimate)
    print(statistic["kind"].capitalize(), "estimate", identifier)
    if spec.plot:
        _plot(run, identifier, quantity, **settings)


def _contributions(sample) -> str:
    return digest(
        {
            "allocations": [asdict(a) for a in sample.allocations],
            "parents": sample.parents,
            "checksums": [r.checksum for r in sample.receipts],
        }
    )


def _verify_publication(run, sample) -> None:
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "slurm.spectra",
            str(run.store),
            run.id,
            _contributions(sample),
        ],
        check=True,
    )


def merge(
    workspace: Path, spec: ScientificSpec, job: dict, receipts: list[Receipt]
) -> Path:
    plan = spec.manifest.plan()
    tasks = sampling._assignments(spec.indices, spec.tasks, attempt=assignment_id(job))
    sample = sampling._collect(plan, tasks, receipts)
    run = api.save(sample, store=spec.directory)
    private = Path(tempfile.mkdtemp(prefix=f".{workspace.name}.", dir=workspace.parent))
    offline = workspace.rename(private / "offline")
    try:
        _verify_publication(run, sample)
        reopened = api.load(run.id, store=spec.directory)
        if _contributions(reopened) != _contributions(sample):
            raise ValueError("Published run differs from worker contributions.")
    finally:
        offline.rename(workspace)
        private.rmdir()
    _save_estimate(reopened, spec)
    return run.store / "objects" / run.id


if __name__ == "__main__":
    store, identifier, expected = sys.argv[1:]
    saved = api.load(identifier, store=store)
    if _contributions(saved) != expected:
        raise ValueError("Independent reopen differs from worker contributions.")
    print("Verified", identifier, "pid", os.getpid(), "contributions", expected)
