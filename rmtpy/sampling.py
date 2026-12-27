import multiprocessing
import re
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
    coupled: str | None = None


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
                    row.frame_fingerprint,
                    row.coefficient_fingerprint,
                    [
                        (v.shape, v.dtype.str, sha256(v).hexdigest())
                        if v is not None
                        else None
                        for v in (
                            row.energies,
                            row.populations,
                            row.norm_error,
                            row.leakage,
                            *(
                                array
                                for array in (
                                    row.intensity,
                                    row.amplitudes,
                                    row.poles,
                                    row.packed,
                                    row.evidence,
                                )
                                if array is not None
                            ),
                        )
                    ],
                )
                for row in receipt.observations
            ],
        }
    )


def _worker(plan: Plan, assignment: Assignment) -> Receipt:
    work = None
    if assignment.coupled:
        from .delay_adjustment import measure_pair
    elif plan.experiment == "delays":
        from .families.delays import measure, workspace

        work = workspace(plan) if assignment.indices else None
    elif plan.experiment in ("transmission", "correlations", "enhancement"):
        from .families.transmission import measure, workspace

        work = workspace(plan) if assignment.indices else None
    elif plan.experiment == "states":
        from .families.states import measure
    elif plan.experiment == "resonances":
        from .families.resonances import measure
    elif plan.experiment == "widths":
        from .families.widths import measure
    else:
        from .families.spectra import measure
    frame = plan.experiment != "spectra" and plan.generation.law == "Poisson"

    start = perf_counter_ns()
    observations = []
    for index in assignment.indices:
        sample = draw(plan.sequence, index=index, frame=frame)
        if assignment.coupled:
            observations.extend(measure_pair(plan, assignment.coupled, sample))
        else:
            observations.append(measure(sample, plan=plan, workspace=work))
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
        not re.fullmatch("[0-9a-f]{64}", row.fingerprint)
        or not np.isfinite(row.scale)
        or row.scale < 0
    ):
        raise ValueError("Invalid input fingerprint or scale")
    law = plan.generation.law
    state = plan.experiment == "states"
    vectors = plan.experiment != "spectra"
    component = {"Poisson": 3, "SYK": 2}.get(law, 1)
    for value, needed in (
        (row.frame_fingerprint, vectors and law == "Poisson"),
        (row.coefficient_fingerprint, law == "SYK"),
    ):
        if (value is not None) != needed or (
            needed and not re.fullmatch("[0-9a-f]{64}", value)
        ):
            raise ValueError("Wrong frame or coefficient evidence")
    if row.key_digest != component_digest(plan.sequence.key(row.index, component)):
        raise ValueError("Observation does not belong to this draw key")
    if law == "Poisson":
        if row.frame_digest != component_digest(plan.sequence.key(row.index, 4)):
            raise ValueError("Wrong frame key")
    elif row.frame_digest is not None:
        raise ValueError("Unexpected frame")
    transmission = plan.experiment in ("transmission", "correlations", "enhancement")
    delay = plan.experiment == "delays"
    if law == "fixed":
        from .draws import matrix_fingerprint

        if row.index != 1 or row.fingerprint != matrix_fingerprint(plan.fixed_matrix):
            raise ValueError("Inconsistent fixed Hamiltonian")
    if not delay and row.packed is not None:
        raise ValueError("Unexpected delay payload")
    if not transmission and row.amplitudes is not None:
        raise ValueError("Unexpected transmission payload")
    if plan.experiment == "resonances":
        from .families.resonances import validate

        if (
            type(row.status) is not int
            or not -(2**31) <= row.status < 2**31
            or any(
                value is not None
                for value in (
                    row.populations,
                    row.intensity,
                    row.leakage,
                    row.norm_error,
                    row.residual,
                )
            )
        ):
            raise ValueError("Invalid opening payload or diagnostics")
        validate(row, plan)
        return
    if plan.stores_centers:
        from .multiplets import validate

        validate(row, plan.generation)
    elif row.evidence is not None and not transmission and not delay:
        raise ValueError("Unexpected measurement evidence")
    if row.poles is not None:
        raise ValueError("Unexpected opening payload")
    if row.valid:
        if not np.all(np.isfinite(energies)) or np.any(energies[1:] < energies[:-1]):
            raise ValueError("Levels must be finite and ordered")
    elif not np.isnan(energies).all():
        raise ValueError("Failed observations cannot contribute energies")
    if law == "Poisson" and row.valid:
        native = energies.astype(plan.generation.precision)
        if (
            not np.array_equal(native, energies)
            or row.fingerprint != level_fingerprint(native)
            or np.any(np.abs(native) > plan.generation.radius)
            or (
                plan.generation.multiplicity == 2
                and not np.array_equal(energies[::2], energies[1::2])
            )
        ):
            raise ValueError("Wrong Poisson levels, fingerprint, support or multiplicity")
    if law == "Poisson" and not vectors:
        if not row.valid or row.status is not None:
            raise ValueError("Direct levels must have no solver")
    elif (
        type(row.status) is not int
        or not -(2**31) <= row.status < 2**31
        or row.reason
        not in {
            "ok",
            "solver_status",
            "shape",
            "precision",
            "nonfinite",
            "unsorted",
            *(("evolution", "nonfinite_phase", "nonfinite_population") if state else ()),
            *(
                ("projection",)
                if plan.experiment
                in ("delays", "widths", "transmission", "correlations", "enhancement")
                else ()
            ),
        }
        or (row.status != 0) != (row.reason == "solver_status")
    ):
        raise ValueError("Inconsistent solver diagnostics")
    if row.residual is not None and (not np.isfinite(row.residual) or row.residual < 0):
        raise ValueError("Invalid residual")
    t = len(plan.times)
    for array, shape in (
        (row.populations, (plan.dimension, t)),
        (row.norm_error, (t,)),
        (row.leakage, (t,)),
    ):
        if not state:
            if array is not None:
                raise ValueError("State payload on a spectrum")
            continue
        if array is None or array.shape != shape or array.dtype != np.float64:
            raise ValueError("Missing state tile or wrong representation")
        if not (np.isfinite(array).all() if row.valid else np.isnan(array).all()):
            raise ValueError("Incomplete state evolution")
    if delay:
        from .families.delays import validate

        validate(row, plan)
    if transmission:
        from .families.transmission import validate

        validate(row, plan)
    if plan.experiment == "widths":
        from .families.widths import validate

        validate(row, plan)
    elif row.intensity is not None:
        raise ValueError("Unexpected intensity payload")
    if state and row.valid:
        from .families.states import _partner, _precision

        p = row.populations
        partner = _partner(plan)
        raw = (np.asarray(plan.times) != 0) & (energies[0] != energies[-1])
        precision = plan.generation.precision
        epsilon = max(
            np.finfo(precision).eps, np.finfo(_precision(precision, plan.evolution)).eps
        )
        if (
            row.residual is None
            or (p < 0).any()
            or (row.leakage < 0).any()
            or (abs(row.norm_error) > 64 * plan.dimension * epsilon).any()
            or not np.array_equal((p.sum(axis=0) - 1)[raw], row.norm_error[raw])
            or (p[plan.initial, ~raw] != 1).any()
            or (p[: plan.initial, ~raw] != 0).any()
            or (p[plan.initial + 1 :, ~raw] != 0).any()
            or (partner is None and row.leakage.any())
            or (
                partner is not None
                and not np.array_equal(p[partner, raw], row.leakage[raw])
            )
        ):
            raise ValueError("Invalid population or leakage diagnostics")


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


def sample(plan: Plan, *, indices, workers: int, store=None) -> StagedSample:
    """Stage observations and failure records for the requested draw indices.

    Pass a validated plan, distinct positive indices and a positive worker count.
    store participates in the capacity check. Return a StagedSample with
    allocations and receipts. Use save for durable rows. Invalid indices or
    insufficient resources stop sampling.
    """
    validate_plan(plan)
    workers = unsigned(workers, bits=32, name="workers")
    if not isinstance(indices, Sized):
        indices = tuple(indices)
    validate_capacity(plan, workers=workers, count=len(indices), store=store)
    tasks = _assignments(indices, workers)
    if workers == 1:
        return _collect(plan, tasks, [_worker(plan, tasks[0])])
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(_worker, plan, task) for task in tasks]
        receipts = [future.result() for future in as_completed(futures)]
    return _collect(plan, tasks, receipts)


def continuation_indices(run: Run, *, sequence: Sequence, count: int) -> range:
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
    return range(len(prefix) + 1, stop + 1)


def continue_sequence(run: Run, *, sequence: Sequence, count: int) -> StagedSample:
    indices = continuation_indices(run, sequence=sequence, count=count)
    bound = replace(sequence, generation=run.plan.generation)
    return sample(replace(run.plan, sequence=bound), indices=indices, workers=1)
