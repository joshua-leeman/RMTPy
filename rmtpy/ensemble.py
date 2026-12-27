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
from . import plans, reduction, sampling, survival, transmission_moments
from .draws import DrawError, draw_index, unsigned
from .ensemble_store import encode, identity
from .families import delays, transmission
from .records import DelayPlan, SweepPlan, TransmissionPlan, environment
from .store import _allocation


def _specification(
    plan, count, direction, groups, system, channel=None, contrast=None, observable=None
):
    plans.validate_plan(plan)
    if type(count) is not int or draw_index(count) != count:
        raise ValueError("Specify a positive realization count")
    selection = {}
    change = type(observable) is str and observable == "delta_survival"
    if (
        not isinstance(plan, TransmissionPlan)
        and not change
        and (channel is not None or contrast is not None)
    ):
        raise ValueError("Channel selection requires a transmission plan")
    if change:
        if (
            plan.experiment != "states"
            or len(plan.times) != 2
            or any(x is not None for x in (direction, groups, channel))
            or type(contrast) not in (tuple, list)
            or any(type(i) is not int for i in contrast)
            or tuple(contrast) not in ((1, 0), (0, 1))
        ):
            raise ValueError(
                "Specify two physical times and ordered positions for a basis survival change"
            )
        selection = survival.specification(plan, contrast=contrast)
        method = "paired basis survival difference, hbar=1, delete one Hamiltonian, fixed pooled complement above half per time"
    elif type(observable) is str and observable == "survival":
        if (
            plan.experiment != "states"
            or len(plan.times) != 1
            or direction is not None
            or groups is not None
            or channel is not None
            or contrast is not None
        ):
            raise ValueError(
                "Request survival alone for a basis state at one physical time"
            )
        selection = survival.specification(plan)
        method = (
            "mean basis survival, hbar=1, delete one Hamiltonian, complement above half"
        )
    elif observable is not None:
        if (
            type(observable) is not str
            or observable != "sum_T"
            or not isinstance(plan, TransmissionPlan)
            or len(plan.energies) != 1
            or len(plan.multipliers) != 1
            or any(x is not None for x in (direction, groups, channel, contrast))
        ):
            raise ValueError("Request sum_T alone at one transmission setting")
        selection = dict(observable="sum_T", channels=list(range(plan.contacts.channels)))
        method = "sum of physical channel transmissions, distinct Hamiltonians and plug-in, delete one Hamiltonian"
    elif isinstance(plan, TransmissionPlan):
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
        raise ValueError(
            "Select mean delay, paired enhancement, channel transmission or survival"
        )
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


def _support(completed, groups, failures, *, channel_settings, states=False):
    if type(failures) is not list:
        raise ValueError("Invalid excluded indices")
    names = (
        survival.REASONS
        if states
        else transmission.REASONS
        if channel_settings or groups
        else delays.REASONS
    )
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


def _validate_retries(retries, completed, count):
    if type(retries) is not list:
        raise ValueError("Invalid retry list")
    for event in retries:
        if type(event) is not list or len(event) != 2:
            raise ValueError("Invalid retry event")
        stage, index = event
        if type(index) is not int or not (
            (stage == "draw" and 1 <= index <= min(completed + 1, count))
            or (stage == "checkpoint" and 0 <= index <= completed)
            or (stage == "publication" and index == completed == count)
        ):
            raise ValueError("Invalid retry stage or index")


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
        observable=m.get("observable")
        if m.get("observable") in ("sum_T", "survival", "delta_survival")
        else None,
    )
    channel_settings = len(plan.multipliers) if isinstance(plan, TransmissionPlan) else 0
    states = plan.experiment == "states"
    sizes = _support(
        count, groups, m["failures"], channel_settings=channel_settings, states=states
    )
    if states:
        spec.update(survival.validate(plan, m, v, sum(sizes)))
    _validate_retries(m["retries"], count, count)
    fields = {"estimate", "se"}
    if spec.get("observable") == "sum_T":
        outside = transmission_moments.outside_sum_range(v, plan.contacts.channels)
        if outside:
            spec["outside_sum_range"] = outside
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
        or (
            not states
            and not (
                m["status"]
                == transmission_moments.status(
                    v,
                    m["retained"],
                    single=spec.get("observable") == "T",
                    channels=len(spec["channels"]) if "channels" in spec else None,
                )
                if channel_settings
                else _availability(v, m["status"], sizes, bool(groups))
            )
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
        receipt.worker != assignment.worker
        or receipt.plan_id != plan.id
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
        self.states = spec.get("observable") in ("survival", "delta_survival")
        self.channel_settings = (
            len(spec["plan"]["multipliers"])
            if spec.get("observable") in ("T", "delta_T", "sum_T")
            else 0
        )
        self.channels = len(spec["channels"]) if "channels" in spec else None
        if self.states:
            self.plan = _allocation(
                dict(plan=spec["plan"], indices=[], workers=1, attempt="")
            ).plan
            self.statistic = (
                survival.SurvivalChange
                if spec["observable"] == "delta_survival"
                else survival.Survival
            )
            empty = self.statistic()
        elif self.channels is not None:
            empty = transmission_moments.TransmissionMoments.empty_sum(self.channels)
        elif self.channel_settings:
            empty = transmission_moments.TransmissionMoments()
        else:
            empty = reduction.Moment()
        self.moments = [(empty,) * (6 if self.groups else 1)] * (self.groups or 1)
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
        if type(data) is not dict or data.keys() != self.snapshot().keys():
            raise ValueError("Invalid checkpoint fields")
        n, last = data["completed"], data["last"]
        if (
            data["work"] != self.work
            or type(n) is not int
            or not 0 <= n <= self.count
            or (not n and last is not None)
            or (n and (type(last) is not str or not re.fullmatch("[0-9a-f]{64}", last)))
            or type(data["moments"]) is not list
        ):
            raise ValueError("Mismatched checkpoint")
        _validate_retries(data["retries"], n, self.count)
        sizes = _support(
            n,
            self.groups,
            data["failures"],
            channel_settings=self.channel_settings,
            states=self.states,
        )
        moments = []
        for group, size in zip(data["moments"], sizes, strict=True):
            if self.states:
                row = tuple(self.statistic.restore(record, self.plan) for record in group)
            elif self.channel_settings:
                row = tuple(
                    transmission_moments.TransmissionMoments.restore(
                        record, channels=self.channels
                    )
                    for record in group
                )
            else:
                row = tuple(map(reduction.Moment.restore, group))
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
    observable=None,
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
    if isinstance(plan, TransmissionPlan) and observable is None:
        channel = 0 if channel is None else channel
        if contrast is None and plan.multipliers == (0.5, 1.0):
            contrast = (1, 0)
    if type(observable) is str and observable == "delta_survival" and contrast is None:
        contrast = (1, 0)
    system = environment()
    spec = _specification(
        plan, count, direction, groups, dict(system), channel, contrast, observable
    )
    selection = observable if observable is not None else direction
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
            if state.states:
                survival.check_memory(plan, workers)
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
        if spec.get("observable") == "delta_survival":
            values, support = state.moments[0][0].estimates(plan, spec["contrast"])
        elif state.states:
            values, support = state.moments[0][0].estimates(plan)
        elif state.channel_settings:
            values, support = state.moments[0][0].estimates(
                single=spec["observable"] == "T"
            )
            support["setting_retained"] = _setting_counts(
                count, state.failures, state.channel_settings
            )
            if state.channels is not None:
                outside = transmission_moments.outside_sum_range(values, state.channels)
                if outside:
                    support["outside_sum_range"] = outside
        else:
            values, support = reduction.estimates(state.moments)

        return _publish_result(spec, state, space, store, values, support, retries)
