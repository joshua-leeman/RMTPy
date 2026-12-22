import multiprocessing
from collections.abc import Sized
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter_ns
from uuid import uuid4

import numpy as np

from .draws import (
    Sequence,
    component_digest,
    draw,
    draw_index,
    level_fingerprint,
    unsigned,
)
from .plans import validate_capacity, validate_plan
from .records import (
    Allocation,
    Observation,
    Plan,
    Receipt,
    Run,
    StagedSample,
    digest,
    environment,
)


@dataclass(frozen=True)
class Assignment:
    worker: int
    indices: tuple[int, ...]
    attempt: str


def ordered_indices(indices) -> tuple[int, ...]:
    ordered = tuple(sorted(draw_index(index) for index in indices))
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("Request a nonempty set of distinct draw indices")
    return ordered


def _slice(indices: tuple[int, ...], tasks: int, rank: int) -> tuple[int, ...]:
    length, remainder = divmod(len(indices), tasks)
    start = rank * length + min(rank, remainder)
    stop = start + length + (rank < remainder)
    return indices[start:stop]


def partition(indices, *, tasks: int, rank: int) -> tuple[int, ...]:
    tasks = unsigned(tasks, bits=32, name="tasks")
    rank = unsigned(rank, bits=32, name="rank")
    if rank >= tasks:
        raise ValueError("A rank must be smaller than the positive task count")
    return _slice(ordered_indices(indices), tasks, rank)


def _assignments(
    indices, workers: int, *, attempt: str | None = None
) -> tuple[Assignment, ...]:
    workers = unsigned(workers, bits=32, name="workers")
    if not workers:
        raise ValueError("At least one worker is required")
    indices = ordered_indices(indices)
    attempt = attempt or uuid4().hex
    return tuple(
        Assignment(worker, _slice(indices, workers, worker), attempt)
        for worker in range(workers)
    )


def _checksum(receipt: Receipt) -> str:
    return digest(
        {
            "attempt": receipt.attempt,
            "worker": receipt.worker,
            "plan": receipt.plan_id,
            "environment": receipt.environment,
            "elapsed_ns": receipt.elapsed_ns,
            "indices": receipt.indices,
            "observations": [
                (
                    row.index,
                    row.fingerprint,
                    row.key_digest,
                    row.frame_digest,
                    row.status,
                    row.reason,
                    row.scale,
                    row.residual,
                    sha256(row.energies.tobytes()).hexdigest(),
                )
                for row in receipt.observations
            ],
        }
    )


def _worker(plan: Plan, assignment: Assignment) -> Receipt:
    from .families.spectra import measure

    start = perf_counter_ns()
    observations = []
    for index in assignment.indices:
        observations.append(
            measure(draw(plan.sequence, index=index), plan=plan, workspace=None)
        )
    receipt = Receipt(
        worker=assignment.worker,
        indices=assignment.indices,
        observations=tuple(observations),
        attempt=assignment.attempt,
        plan_id=plan.id,
        environment=environment(),
        elapsed_ns=perf_counter_ns() - start,
        checksum="",
    )
    return replace(receipt, checksum=_checksum(receipt))


def _validate_observation(plan: Plan, row: Observation) -> None:
    energies = row.energies
    if energies.shape != (plan.dimension,) or energies.dtype != np.float64:
        raise ValueError("Expected one complete binary64 energy row")
    if (
        len(bytes.fromhex(row.fingerprint)) != 32
        or not np.isfinite(row.scale)
        or row.scale < 0
    ):
        raise ValueError("Invalid input fingerprint or scale")
    component = 3 if plan.generation.law == "Poisson" else 1
    if row.key_digest != component_digest(plan.sequence.key(row.index, component)):
        raise ValueError("Observation does not belong to this draw key")
    if row.valid:
        if not np.all(np.isfinite(energies)) or np.any(energies[1:] < energies[:-1]):
            raise ValueError("Levels must be finite and ordered")
    elif not np.isnan(energies).all():
        raise ValueError("Failed observations cannot contribute energies")
    if plan.generation.law == "Poisson":
        if (
            not row.valid
            or row.status is not None
            or not np.array_equal(energies[::2], energies[1::2])
        ):
            raise ValueError("Expected exact Poisson doublets without a solve")
        if row.frame_digest != component_digest(plan.sequence.key(row.index, 4)):
            raise ValueError("Wrong frame key")
        if row.fingerprint != level_fingerprint(energies) or np.any(
            np.abs(energies) > plan.generation.radius
        ):
            raise ValueError("Wrong level fingerprint or support")
    else:
        if (
            row.frame_digest is not None
            or type(row.status) is not int
            or not -(2**31) <= row.status < 2**31
        ):
            raise ValueError("Expected a GUE solve status")
        if row.reason not in {"ok", "solver_status", "nonfinite", "unsorted"} or (
            row.status != 0
        ) != (row.reason == "solver_status"):
            raise ValueError("Inconsistent solver diagnostics")


def validate_sample(data: StagedSample) -> None:
    if not data.allocations or len(set(data.parents)) != len(data.parents):
        raise ValueError("Missing allocation or repeated parent")
    by_worker = {(r.attempt, r.worker): r for r in data.receipts}
    if len(by_worker) != len(data.receipts):
        raise ValueError("Duplicate worker receipt")

    attempts = set()
    membership = set()
    for allocation in data.allocations:
        plan = allocation.plan
        validate_plan(plan)
        if plan.measurement_id != data.plan.measurement_id:
            raise ValueError("Incompatible spectrum measurements")
        if not allocation.attempt or allocation.attempt in attempts:
            raise ValueError("Duplicate or missing sampling attempt")
        attempts.add(allocation.attempt)
        if allocation.workers > len(by_worker):
            raise ValueError("Incomplete allocation")
        assignments = _assignments(
            allocation.indices, allocation.workers, attempt=allocation.attempt
        )
        if tuple(i for task in assignments for i in task.indices) != allocation.indices:
            raise ValueError("Allocation must be in increasing index order")
        for task in assignments:
            receipt = by_worker.pop((task.attempt, task.worker), None)
            if (
                receipt is None
                or receipt.plan_id != plan.id
                or receipt.indices != task.indices
            ):
                raise ValueError("Missing or foreign worker receipt")
            if tuple(row.index for row in receipt.observations) != task.indices:
                raise ValueError("Worker did not return its exact assignment")
            if not receipt.environment or receipt.elapsed_ns < 0:
                raise ValueError("Missing worker environment or invalid timing")
            if receipt.checksum != _checksum(receipt):
                raise ValueError("Receipt checksum mismatch")
            for row in receipt.observations:
                key = (plan.sequence, row.index)
                if key in membership:
                    raise ValueError("Overlapping draw membership")
                membership.add(key)
                _validate_observation(plan, row)
    if by_worker:
        raise ValueError("Unexpected worker receipts")


def _collect(plan: Plan, assignments, receipts) -> StagedSample:
    indices = tuple(sorted(index for task in assignments for index in task.indices))
    allocation = Allocation(plan, indices, len(assignments), assignments[0].attempt)
    ordered = sorted(receipts, key=lambda receipt: receipt.worker)
    owned = tuple(
        replace(receipt, observations=tuple(replace(row) for row in receipt.observations))
        for receipt in ordered
    )
    data = StagedSample(allocations=(allocation,), receipts=owned)
    validate_sample(data)
    return data


def sample(plan: Plan, *, indices, workers: int) -> StagedSample:
    validate_plan(plan)
    workers = unsigned(workers, bits=32, name="workers")
    if not isinstance(indices, Sized):
        indices = tuple(indices)
    validate_capacity(plan, workers=workers, count=len(indices))
    tasks = _assignments(indices, workers)
    if workers == 1:
        return _collect(plan, tasks, [_worker(plan, tasks[0])])
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(_worker, plan, task) for task in tasks]
        receipts = [future.result() for future in as_completed(futures)]
    return _collect(plan, tasks, receipts)


def continue_sequence(run: Run, *, sequence: Sequence, count: int) -> StagedSample:
    if not isinstance(run, Run) or not isinstance(sequence, Sequence):
        raise TypeError("Name a sequence from a saved run")
    validate_sample(run)
    count = unsigned(count, bits=64, name="count")
    if not count:
        raise ValueError("Request at least one additional draw")
    if sequence.generation is None:
        sequence = replace(sequence, generation=run.plan.generation)
    attempts = {a.attempt for a in run.allocations if a.plan.sequence == sequence}
    prefix = sorted(
        i for a in run.allocations if a.attempt in attempts for i in a.indices
    )
    if not prefix or prefix != list(range(1, len(prefix) + 1)):
        raise ValueError("Continuation requires a complete named prefix")
    current = environment()
    if any(r.environment != current for r in run.receipts if r.attempt in attempts):
        raise ValueError("Continuation requires the original numerical environment")
    stop = draw_index(len(prefix) + count)
    plan = replace(run.plan, sequence=sequence)
    validate_capacity(plan, workers=1, count=count)
    return sample(plan, indices=range(len(prefix) + 1, stop + 1), workers=1)
