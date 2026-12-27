import json
import math
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from time import monotonic

from . import ensemble_store as storage
from . import plans, reduction, sampling, transmission_moments
from .draws import DrawError, draw_index, unsigned
from .ensemble_store import encode, identity
from .families import delays, transmission
from .records import DelayPlan, SweepPlan, TransmissionPlan, environment
from .store import _allocation


def _specification(plan, count, direction, groups, system, channel=None, contrast=None):
    plans.validate_plan(plan)
    if type(count) is not int or draw_index(count) != count:
        raise ValueError("Specify a positive realization count")
    selection = {}
    if not isinstance(plan, TransmissionPlan) and (
        channel is not None or contrast is not None
    ):
        raise ValueError("Channel selection requires a transmission plan")
    if isinstance(plan, TransmissionPlan):
        if (
            len(plan.energies) != 1
            or direction is not None
            or groups is not None
            or type(channel) is not int
            or (channel, channel) not in plan.slots
        ):
            raise ValueError("Specify one energy and a measured diagonal channel")
        if len(plan.multipliers) == 1:
            if contrast is not None:
                raise ValueError("One opening has no contrast")
            selection = dict(channel=channel, contrast=None, observable="T")
            method = "channel transmission, distinct Hamiltonians and plug-in, delete one Hamiltonian"
        else:
            if (
                plan.multipliers != (0.5, 1.0)
                or type(contrast) not in (tuple, list)
                or tuple(contrast) not in ((1, 0), (0, 1))
                or any(type(i) is not int for i in contrast)
            ):
                raise ValueError("Specify ordered positions for openings (0.5, 1)")
            selection = dict(channel=channel, contrast=contrast, observable="delta_T")
            method = "paired channel transmission, distinct Hamiltonians and plug-in, delete one Hamiltonian"
    elif isinstance(plan, DelayPlan):
        if (
            plan.generation.law == "fixed"
            or len(plan.energies) != 1
            or len(plan.multipliers) != 1
            or direction is not None
            or groups is not None
        ):
            raise ValueError("Use one energy and one opening for an indexed mean delay")
        method = "mean tr(Q)/C, Q=X†X, hbar=1, lossless"
    elif isinstance(plan, SweepPlan) and plan.experiment == "enhancement":
        if (
            plan.multipliers != (0.5, 1.0)
            or plan.loss
            or any(type(i) is not int for i in direction)
            or direction not in plan.directions
            or type(groups) is not int
            or groups < 3
        ):
            raise ValueError(
                "Specify a measured direction, lossless openings (0.5, 1) and at least three groups"
            )
        plans.require_slots(plan, (direction,), True)
        method = "paired centered F_ab(1)-F_ab(0.5), weighted delete-group"
    else:
        raise ValueError("Select mean delay, paired enhancement or channel transmission")
    return json.loads(
        encode(
            dict(
                version=1,
                plan=asdict(plan),
                measurement_id=plan.measurement_id,
                count=count,
                direction=direction,
                groups=groups,
                method=method,
                grouping="(index-1)%groups" if groups else None,
                units="1/E" if isinstance(plan, DelayPlan) else "1",
                **selection,
                uncertainty="descriptive SE",
                environment=system,
            )
        )
    )


def _setting_counts(count, failures, settings):
    return [
        count - sum(reasons[i] != "ok" for _, reasons in failures)
        for i in range(settings)
    ]


def _support(completed, groups, failures, *, channel_settings):
    names = transmission.REASONS if channel_settings or groups else delays.REASONS
    settings = 2 if groups else channel_settings or 1
    sizes = (
        [(completed + groups - j - 1) // groups for j in range(groups)]
        if groups
        else [completed]
    )
    previous = 0
    for index, reasons in failures:
        if type(index) is not int or not previous < index <= completed:
            raise ValueError("Invalid excluded index")
        if (
            type(reasons) is not list
            or len(reasons) != settings
            or any(x not in names for x in reasons)
            or all(x == "ok" for x in reasons)
        ):
            raise ValueError("Invalid exclusion reasons")
        previous = index
        sizes[(index - 1) % len(sizes)] -= 1
    return sizes


def _availability(values, status, sizes, paired):
    n = sum(sizes)
    if status == "range":
        return None in values.values()
    if not paired:
        expected = "no_support" if n == 0 else "one_observation" if n == 1 else "ok"
        return (
            status == expected
            and (values["estimate"] is not None) == (n > 0)
            and (values["se"] is not None) == (n > 1)
        )
    if n < 2:
        return status == "insufficient_support" and all(
            x is None for x in values.values()
        )
    if values["plugin"] is None:
        return status == "zero_denominator" and values["estimate"] is values["se"] is None
    if sum(size > 0 for size in sizes) < 3:
        return (
            status == "insufficient_groups" and values["estimate"] is values["se"] is None
        )
    return (status == "ok" and None not in values.values()) or (
        status == "lost_deletion" and values["estimate"] is values["se"] is None
    )


def validate_record(record):
    m, v = record["metadata"], record["values"]
    plan = _allocation(dict(plan=m["plan"], indices=[], workers=1, attempt="")).plan
    groups, count = m["groups"], m["count"]
    direction = None if m["direction"] is None else tuple(m["direction"])
    spec = _specification(
        plan,
        count,
        direction,
        groups,
        m["environment"],
        m.get("channel"),
        m.get("contrast"),
    )
    channel_settings = len(plan.multipliers) if isinstance(plan, TransmissionPlan) else 0
    sizes = _support(count, groups, m["failures"], channel_settings=channel_settings)
    fields = {"estimate", "se"}
    if channel_settings:
        spec["setting_retained"] = _setting_counts(count, m["failures"], channel_settings)
        fields.update(("plugin", "plugin_se"))
    elif groups:
        fields.add("plugin")
    if (
        set(record) != {"metadata", "values"}
        or set(m) != spec.keys() | {"sizes", "retained", "failures", "retries", "status"}
        or encode({k: m[k] for k in spec}) != encode(spec)
        or set(m["environment"]) != dict(environment()).keys()
        or any(type(x) is not str for x in m["environment"].values())
        or type(m["retained"]) is not int
        or m["retained"] != sum(sizes)
        or m["sizes"] != (sizes if groups else [])
        or set(v) != fields
        or any(
            x is not None and (type(x) is not float or not math.isfinite(x))
            for x in v.values()
        )
        or (v["se"] is not None and v["se"] < 0)
        or not (
            m["status"]
            == transmission_moments.status(v, m["retained"], single=channel_settings == 1)
            if channel_settings
            else _availability(v, m["status"], sizes, bool(groups))
        )
        or any(
            stage not in ("draw", "checkpoint", "publication")
            or type(index) is not int
            or not int(stage == "draw") <= index <= count
            for stage, index in m["retries"]
        )
    ):
        raise ValueError("Invalid ensemble record")


@dataclass(frozen=True)
class Contribution:
    work: str
    index: int
    slots: tuple
    reasons: tuple

    def digest(self):
        return identity(
            [self.work, self.index, [x.record() for x in self.slots], self.reasons]
        )


def _measure(plan, selection, work, index, system):
    assignment = sampling.Assignment(0, (index,), work)
    receipt = sampling._worker(plan, assignment)
    (row,) = receipt.observations
    if (
        receipt.plan_id != plan.id
        or receipt.attempt != work
        or receipt.indices != (index,)
        or row.index != index
        or receipt.environment != system
        or receipt.checksum != sampling._checksum(receipt)
    ):
        raise ValueError("Mismatched worker receipt")
    sampling._validate_observation(plan, row)
    return Contribution(work, index, *reduction.observation(plan, selection, row))


class Reduction:
    def __init__(self, spec):
        self.work = identity(spec)
        self.count = spec["count"]
        self.completed = 0
        self.failures = []
        self.retries = []
        self.groups = spec["groups"]
        self.channel_settings = (
            len(spec["plan"]["multipliers"]) if "channel" in spec else 0
        )
        self.accumulator = (
            transmission_moments.TransmissionMoments
            if self.channel_settings
            else reduction.Moment
        )
        self.moments = [(self.accumulator(),) * (6 if self.groups else 1)] * (
            self.groups or 1
        )
        self.last = None

    def accept(self, receipt):
        i = receipt.index
        if receipt.work != self.work or not 1 <= i <= self.count:
            raise ValueError("Foreign contribution")
        signature = receipt.digest()
        if i == self.completed and self.last == signature:
            return
        if i != self.completed + 1:
            raise ValueError("Conflicting or out-of-order receipt")
        j = reduction.label(i, self.groups) if self.groups else 0
        if receipt.reasons:
            if receipt.slots:
                raise ValueError("Failed measurement supplied values")
            self.failures.append([i, list(receipt.reasons)])
        else:
            if any(x.count != 1 for x in receipt.slots):
                raise ValueError("One Hamiltonian per receipt")
            self.moments[j] = reduction.combine(self.moments[j], receipt.slots)
        self.completed, self.last = i, signature

    def snapshot(self):
        return dict(
            work=self.work,
            completed=self.completed,
            last=self.last,
            failures=self.failures,
            retries=self.retries,
            moments=[[x.record() for x in group] for group in self.moments],
        )

    def restore(self, data):
        n, last = data["completed"], data["last"]
        if (
            data["work"] != self.work
            or type(n) is not int
            or not 0 <= n <= self.count
            or (not n and last is not None)
            or (n and not re.fullmatch("[0-9a-f]{64}", last))
        ):
            raise ValueError("Mismatched checkpoint")
        sizes = _support(
            n,
            self.groups,
            data["failures"],
            channel_settings=self.channel_settings,
        )
        moments = []
        for group, size in zip(data["moments"], sizes, strict=True):
            row = tuple(map(self.accumulator.restore, group))
            if len(row) != len(self.moments[0]) or any(x.count != size for x in row):
                raise ValueError("Checkpoint support mismatch")
            moments.append(row)
        self.completed, self.last, self.moments = n, last, moments
        self.failures, self.retries = data["failures"], data["retries"]
        if data != self.snapshot():
            raise ValueError("Invalid checkpoint content")


def _read_checkpoint(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("A verified checkpoint is required")
    envelope = json.loads(path.read_bytes())
    if set(envelope) != {"state", "digest"} or envelope["digest"] != identity(
        envelope["state"]
    ):
        raise ValueError("Checkpoint checksum mismatch")
    return envelope["state"]


def _checkpoint(state, space):
    data = state.snapshot()
    path = space.work / "checkpoint.json"
    storage.write(
        path, encode(dict(state=data, digest=identity(data))), space, replace=True
    )
    if _read_checkpoint(path) != data:
        raise OSError("Checkpoint verification failed")


def _retry_write(state, retries, stage, action):
    for attempt in range(retries + 1):
        try:
            return action()
        except storage.CapacityError:
            raise
        except OSError:
            state.retries.append([stage, state.completed])
            if attempt == retries:
                raise


@contextmanager
def _workspace(scratch, store, state, space, resume, retries):
    if scratch is None:
        yield
        return
    import fcntl

    root = storage.directory(scratch)
    if root.is_relative_to(store) or store.is_relative_to(root) or root == root.cwd():
        raise ValueError("Keep scratch separate from the store and working directory")
    work = root / ("ensemble-" + state.work)
    if not resume:
        space.check(root, 4096, 3)
        work.mkdir(mode=0o700)
    if work.is_symlink() or not work.is_dir():
        raise ValueError("Missing or unsafe recovery directory")
    space.work = work
    path = work / "checkpoint.json"
    fd = os.open(work, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state.restore(_read_checkpoint(path))
        else:
            _retry_write(state, retries, "checkpoint", lambda: _checkpoint(state, space))
        yield
        if _read_checkpoint(path) != state.snapshot():
            raise ValueError("Checkpoint changed before cleanup")
        path.unlink()
        if not any(work.iterdir()):
            work.rmdir()
    finally:
        os.close(fd)


def _collect(plan, selection, state, workers, retries, extra, schedule, space, system):
    every, seconds = schedule
    pool = (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )
        if workers > 1
        else nullcontext()
    )
    saved, start = state.completed, monotonic()
    with pool as executor:
        while state.completed < state.count:
            end = min(state.count, state.completed + workers)
            if every:
                end = min(end, saved + every)
            indices = range(state.completed + 1, end + 1)
            tasks = (
                {
                    i: executor.submit(_measure, plan, selection, state.work, i, system)
                    for i in indices
                }
                if executor
                else {}
            )
            for index in indices:
                for attempt in range(retries + 1):
                    try:
                        if executor:
                            receipt = tasks[index].result()
                        else:
                            receipt = _measure(plan, selection, state.work, index, system)
                        break
                    except DrawError, OSError:
                        state.retries.append(["draw", index])
                        if attempt == retries or extra == 0:
                            if space.work:
                                _retry_write(
                                    state,
                                    retries,
                                    "checkpoint",
                                    lambda: _checkpoint(state, space),
                                )
                            raise
                        if extra is not None:
                            extra -= 1
                        if executor:
                            tasks[index] = executor.submit(
                                _measure, plan, selection, state.work, index, system
                            )
                if receipt.index != index:
                    raise ValueError("Mismatched draw index")
                state.accept(receipt)
            if space.work and (
                end == state.count
                or (every and end - saved >= every)
                or (seconds and monotonic() - start >= seconds)
            ):
                _retry_write(
                    state, retries, "checkpoint", lambda: _checkpoint(state, space)
                )
                saved, start = end, monotonic()


def _publish_result(spec, state, space, store, values, support, retries):
    def proposal():
        metadata = dict(spec, **support, failures=state.failures, retries=state.retries)
        record = dict(metadata=metadata, values=values)
        validate_record(record)
        return encode(record)

    payload = proposal()
    events = []
    for attempt in range(retries + 1):
        try:
            result = storage._publish(store, "ensemble", payload, space)
        except storage.CapacityError:
            raise
        except OSError as error:
            absent = isinstance(error, storage.Unpublished)
            stage = "publication" if absent else "verification"
            events.append((stage, state.completed))
            error.publication_events = tuple(events)
            error.add_note(f"Publication failures {events}")
            if absent:
                state.retries.append([stage, state.completed])
                if space.work:
                    _retry_write(
                        state, retries, "checkpoint", lambda: _checkpoint(state, space)
                    )
                payload = proposal()
            if attempt == retries:
                raise
        else:
            return replace(result, publication_events=tuple(events))


def ensemble(
    plan,
    *,
    count,
    store,
    direction=None,
    groups=None,
    channel=None,
    contrast=None,
    workers=1,
    scratch=None,
    checkpoint_every=None,
    checkpoint_seconds=None,
    resume=False,
    retries=1,
    max_bytes=None,
    max_inodes=None,
    max_attempts=None,
):
    if isinstance(plan, SweepPlan):
        direction = (0, 1) if direction is None else tuple(direction)
        groups = 3 if groups is None else groups
    if isinstance(plan, TransmissionPlan):
        channel = 0 if channel is None else channel
        if contrast is None and plan.multipliers == (0.5, 1.0):
            contrast = (1, 0)
    system = environment()
    spec = _specification(plan, count, direction, groups, dict(system), channel, contrast)
    selection = direction
    if channel is not None:
        selection = (channel, None if contrast is None else tuple(contrast))
    for name, limit in (
        ("max_bytes", max_bytes),
        ("max_inodes", max_inodes),
        ("max_attempts", max_attempts),
    ):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError(f"Specify nonnegative {name}")
    retries = unsigned(retries, bits=32, name="retries")
    workers = min(count, unsigned(workers, bits=32, name="workers"))
    if not workers:
        raise ValueError("At least one worker is required")
    if checkpoint_every is not None:
        checkpoint_every = draw_index(checkpoint_every)
    if checkpoint_seconds is not None and (
        type(checkpoint_seconds) not in (int, float)
        or not math.isfinite(checkpoint_seconds)
        or checkpoint_seconds <= 0
    ):
        raise ValueError("Checkpoint seconds must be finite and positive")
    if (checkpoint_every or checkpoint_seconds or resume) and scratch is None:
        raise ValueError("Specify an explicit scratch directory for checkpointing")
    if not resume and max_attempts is not None and max_attempts < count:
        raise ValueError("Insufficient draw attempts in this allocation")
    if type(resume) is not bool:
        raise ValueError("Specify whether to resume")
    store = storage.directory(store)
    space = storage.Space(max_bytes, max_inodes)
    if not resume:
        space.check(store, len(encode(spec)) + 256)
    state = Reduction(spec)
    with _workspace(scratch, store, state, space, resume, retries):
        extra = None if max_attempts is None else max_attempts - (count - state.completed)
        if extra is not None and extra < 0:
            raise ValueError("Insufficient draw attempts in this allocation")
        if state.completed < count:
            _collect(
                plan,
                selection,
                state,
                workers,
                retries,
                extra,
                (checkpoint_every, checkpoint_seconds),
                space,
                system,
            )
        if state.channel_settings:
            values, support = state.moments[0][0].estimates(
                single=state.channel_settings == 1
            )
            support["setting_retained"] = _setting_counts(
                count, state.failures, state.channel_settings
            )
        else:
            values, support = reduction.estimates(state.moments)

        return _publish_result(spec, state, space, store, values, support, retries)
