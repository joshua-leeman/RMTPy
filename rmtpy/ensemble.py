import json
import math
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from time import monotonic, perf_counter

from . import (
    ensemble_grid,
    ensemble_recovery,
    ensemble_resources,
    plans,
    reduction,
    sampling,
    spectral_power,
    survival,
    transmission_moments,
)
from . import ensemble_store as storage
from . import precision as precision_requests
from .draws import DrawError, draw_index, unsigned
from .ensemble_recovery import read_checkpoint as _read_checkpoint
from .ensemble_recovery import workspace as _workspace
from .ensemble_store import encode, identity
from .families import delays, transmission
from .records import DelayPlan, SweepPlan, TransmissionPlan, environment
from .store import _allocation


def _specification(
    plan,
    count,
    direction,
    groups,
    system,
    channel=None,
    contrast=None,
    observable=None,
    time=None,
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
    ordinary = type(observable) is str and observable == "ordinary"
    if time is not None and not ordinary:
        raise ValueError("Only complete ordinary power takes a separate physical time")
    if ordinary:
        if (
            plan.experiment != "spectra"
            or type(time) not in (int, float)
            or not math.isfinite(time)
            or any(x is not None for x in (direction, groups, channel, contrast))
        ):
            raise ValueError(
                "Request complete ordinary power at one finite physical time"
            )
        selection = dict(
            observable=observable,
            time=float(time),
            time_unit="1/E",
            coordinate="raw",
            window=None,
        )
        method = (
            "mean squared complete trace divided by D², hbar=1, delete one Hamiltonian"
        )
    elif change:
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


def _support(
    completed, groups, failures, *, channel_settings, states=False, spectra=False
):
    if type(failures) is not list:
        raise ValueError("Invalid excluded indices")
    names = (
        spectral_power.REASONS
        if spectra
        else survival.REASONS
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
            or (stage == "worker" and 1 <= index <= count)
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
    if "precision" in record["metadata"]:
        m = record["metadata"].copy()
        details = m.pop("precision")
        validate_record(dict(record, metadata=m))
        if type(details) is not dict:
            raise ValueError("Invalid precision report")
        v = record["values"]
        request = precision_requests.prepare(
            ensemble_grid.restore_plan(m), m, details.get("request"), v
        )
        if encode(details) != encode(precision_requests.report(m, v, request)):
            raise ValueError("Inconsistent precision evidence")
        return
    if record["metadata"].get("version") == 2:
        return ensemble_grid.validate(record)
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
        if m.get("observable") in ("sum_T", "survival", "delta_survival", "ordinary")
        else None,
        time=m.get("time") if m.get("observable") == "ordinary" else None,
    )
    channel_settings = len(plan.multipliers) if isinstance(plan, TransmissionPlan) else 0
    states = plan.experiment == "states"
    spectra = plan.experiment == "spectra"
    sizes = _support(
        count,
        groups,
        m["failures"],
        channel_settings=channel_settings,
        states=states,
        spectra=spectra,
    )
    if states:
        spec.update(survival.validate(plan, m, v, sum(sizes)))
    _validate_retries(m["retries"], count, count)
    fields = {"estimate", "se"}
    if spectra:
        fields.add("deficit")
        spec.update(spectral_power.validate(plan, m, v, sum(sizes)))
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
            and not spectra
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
            [
                self.work,
                self.index,
                [
                    x.single_record()
                    if isinstance(x, transmission_moments.TransmissionMoments)
                    else x.record()
                    for x in self.slots
                ],
                self.reasons,
            ]
        )


def _measure(plan, selection, work, index, system):
    if threads := os.environ.get("RMTPY_ENSEMBLE_THREADS"):
        from .ensemble_execution import ensure_threads

        ensure_threads(int(threads))
    coupled = None
    if plan.experiment == "delays" and isinstance(selection, dict):
        coupled = ensemble_grid.family(plan).role(selection, index)
    assignment = sampling.Assignment(0, (index,), work, coupled)
    receipt = sampling._worker(plan, assignment)
    if len(receipt.observations) != (2 if coupled == "joint" else 1):
        raise ValueError("Wrong number of observations in worker receipt")
    row = receipt.observations[0]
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
    if isinstance(selection, dict):
        return receipt
    sampling._validate_observation(plan, row)
    return Contribution(work, index, *reduction.observation(plan, selection, row))


class Reduction:
    def __init__(self, spec):
        self.work = identity(spec)
        self.count = spec["count"]
        self.waiting = {}
        self.completed = 0
        self.failures = []
        self.retries = []
        self.groups = spec["groups"]
        self.spectra = spec.get("observable") == "ordinary"
        self.states = spec.get("observable") in ("survival", "delta_survival")
        self.channel_settings = (
            len(spec["plan"]["multipliers"])
            if spec.get("observable") in ("T", "delta_T", "sum_T")
            else 0
        )
        self.channels = len(spec["channels"]) if "channels" in spec else None
        if self.states or self.spectra:
            self.plan = _allocation(
                dict(plan=spec["plan"], indices=[], workers=1, attempt="")
            ).plan
            self.statistic = (
                spectral_power.OrdinaryPower
                if self.spectra
                else survival.SurvivalChange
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

    def validate(self, receipt):
        i = receipt.index
        if receipt.work != self.work or type(i) is not int or not 1 <= i <= self.count:
            raise ValueError("Foreign contribution")
        if receipt.reasons:
            if receipt.slots:
                raise ValueError("Failed measurement supplied values")
            _support(
                i,
                None if not self.groups else 1,
                [[i, list(receipt.reasons)]],
                channel_settings=self.channel_settings,
                states=self.states,
                spectra=self.spectra,
            )
        elif len(receipt.slots) != len(self.moments[0]) or any(
            x.count != 1 for x in receipt.slots
        ):
            raise ValueError("One Hamiltonian per receipt")

    def accept(self, receipt):
        self.validate(receipt)
        i = receipt.index
        signature = receipt.digest()
        if i == self.completed and self.last == signature:
            return
        if i != self.completed + 1:
            raise ValueError("Conflicting or out-of-order receipt")
        j = reduction.label(i, self.groups) if self.groups else 0
        if receipt.reasons:
            self.failures.append([i, list(receipt.reasons)])
        else:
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

    def restore_slots(self, group):
        if self.states or self.spectra:
            return tuple(self.statistic.restore(record, self.plan) for record in group)
        if self.channel_settings:
            return tuple(
                transmission_moments.TransmissionMoments.restore(
                    record, channels=self.channels
                )
                for record in group
            )
        return tuple(map(reduction.Moment.restore, group))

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
            spectra=self.spectra,
        )
        moments = []
        for group, size in zip(data["moments"], sizes, strict=True):
            row = self.restore_slots(group)
            if len(row) != len(self.moments[0]) or any(x.count != size for x in row):
                raise ValueError("Checkpoint support mismatch")
            moments.append(row)
        self.completed, self.last, self.moments = n, last, moments
        self.failures, self.retries = data["failures"], data["retries"]
        if data != self.snapshot():
            raise ValueError("Invalid checkpoint content")


def _checkpoint(state, space):
    start = perf_counter()
    data = ensemble_recovery.snapshot(state)
    path = space.work / "checkpoint.json"
    storage.write(
        path, encode(dict(state=data, digest=identity(data))), space, replace=True
    )
    if _read_checkpoint(path) != data:
        raise OSError("Checkpoint verification failed")
    state.execution["checkpoints"] += 1
    state.execution["checkpoint_seconds"] += perf_counter() - start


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


def checkpoint_policy(every, seconds, adaptive, scratch):
    if every is not None:
        every = draw_index(every)
    if seconds is not None and (
        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
    ):
        raise ValueError("Checkpoint seconds must be finite and positive")
    if type(adaptive) is not bool:
        raise ValueError("Select a boolean adaptive checkpoint policy")
    if not scratch:
        if every or seconds or adaptive:
            raise ValueError("Specify an explicit scratch directory for checkpointing")
    elif every is None and seconds is None:
        every, seconds = 32, 30.0
    if adaptive and (every is None or seconds is None):
        raise ValueError("Specify count and elapsed loss limits for adaptive checkpoints")
    return every, seconds, adaptive


_executor = ContextVar("ensemble_executor", default=None)


def _collect(
    plan, selection, state, workers, retries, extra, schedule, space, system, report
):
    limit, seconds, adaptive = schedule
    every = min(limit, workers) if adaptive else limit
    saved, start = state.completed, monotonic()
    begin = perf_counter()
    pool = None
    executor = _executor.get()
    buffered = set(state.waiting) if isinstance(state, Reduction) else set()

    def preserve():
        for index, item in state.waiting.items():
            if ensemble_recovery.pack(item)["index"] != index:
                raise ValueError("Mismatched draw index")
            state.validate(item)
        _retry_write(state, retries, "checkpoint", lambda: _checkpoint(state, space))
        if isinstance(state, Reduction):
            buffered.clear()
            buffered.update(state.waiting)

    with ExitStack() as pools:
        while state.completed < state.count:
            end = min(state.count, state.completed + workers)
            if every:
                end = min(end, saved + every)
            if buffered:
                end = min(end, min(buffered))
            indices = range(state.completed + 1, end + 1)
            missing = [i for i in indices if i not in state.waiting]
            for attempt in range(retries + 1):
                failures = {}
                tasks = {}
                if missing and pool is None and (workers > 1 or executor is not None):
                    pool = pools.enter_context(
                        executor(state)
                        if executor is not None
                        else ProcessPoolExecutor(
                            max_workers=workers,
                            mp_context=multiprocessing.get_context("spawn"),
                        )
                    )
                for i in missing:
                    try:
                        report["attempts"] += 1
                        if pool:
                            tasks[i] = pool.submit(
                                _measure, plan, selection, state.work, i, system
                            )
                        else:
                            state.waiting[i] = _measure(
                                plan, selection, state.work, i, system
                            )
                    except (BrokenProcessPool, DrawError, OSError) as error:
                        failures[i] = error
                for i, task in tasks.items():
                    try:
                        state.waiting[i] = task.result()
                    except (BrokenProcessPool, DrawError, OSError) as error:
                        failures[i] = error
                if executor is not None and end == state.count and not failures:
                    pools.close()
                for i in indices:
                    if i not in state.waiting:
                        break
                    receipt = state.waiting.pop(i)
                    measured = (
                        receipt.indices[0]
                        if isinstance(selection, dict)
                        else receipt.index
                    )
                    if measured != i:
                        raise ValueError("Mismatched draw index")
                    state.accept(receipt)
                    if i in buffered and i < end:
                        preserve()
                if not failures:
                    break
                missing = sorted(failures)
                for i in missing:
                    state.retries.append(["worker" if workers > 1 else "draw", i])
                exhausted = (
                    attempt == retries or extra is not None and extra < len(missing)
                )
                lost = any(isinstance(e, BrokenProcessPool) for e in failures.values())
                if space.work and (exhausted or lost):
                    preserve()
                if exhausted:
                    raise failures[missing[0]]
                if extra is not None:
                    extra -= len(missing)
                if lost:
                    pools.close()
                    pool = None
                indices = range(state.completed + 1, end + 1)
            if state.completed != end:
                raise ValueError("Incomplete receipt batch")
            if space.work and (
                end == state.count
                or end in buffered
                or (every and end - saved >= every)
                or (seconds and monotonic() - start >= seconds)
            ):
                before = perf_counter()
                _retry_write(
                    state, retries, "checkpoint", lambda: _checkpoint(state, space)
                )
                begin_next = perf_counter()
                if adaptive:
                    cost = (before - begin) / (end - saved)
                    every = min(
                        limit,
                        max(
                            workers,
                            math.ceil(19 * (begin_next - before) / max(1e-12, cost)),
                        ),
                    )
                    report["adaptive_count"] = every
                buffered.discard(end)
                saved, start, begin = end, monotonic(), begin_next


def _publish_result(spec, state, space, store, values, support, retries):
    def proposal():
        metadata = dict(spec, **support, failures=state.failures, retries=state.retries)
        if "precision" in spec:
            metadata["precision"] = precision_requests.report(
                metadata, values, spec["precision"]
            )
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


def prepare(
    plan,
    *,
    count,
    scratch,
    system,
    memory=None,
    direction=None,
    groups=None,
    channel=None,
    contrast=None,
    observable=None,
    time=None,
    statistic=None,
    precision=None,
):
    grid = statistic is not None
    if grid:
        if scratch is None or any(
            x is not None
            for x in (time, observable, direction, groups, channel, contrast)
        ):
            raise ValueError(
                "Supply explicit scratch and a self-contained grid statistic"
            )
        spec = ensemble_grid.specification(plan, count, statistic, dict(system))
        selection = spec["statistic"]
    else:
        if isinstance(plan, SweepPlan):
            direction = (0, 1) if direction is None else tuple(direction)
            groups = 3 if groups is None else groups
        if isinstance(plan, TransmissionPlan) and observable is None:
            channel = 0 if channel is None else channel
            if contrast is None and plan.multipliers == (0.5, 1.0):
                contrast = (1, 0)
        if (
            type(observable) is str
            and observable == "delta_survival"
            and contrast is None
        ):
            contrast = (1, 0)
        spec = _specification(
            plan,
            count,
            direction,
            groups,
            dict(system),
            channel,
            contrast,
            observable,
            time,
        )
        selection = observable if observable is not None else direction
        if spec.get("observable") == "ordinary":
            selection = spec["time"]
        if channel is not None:
            selection = (channel, None if contrast is None else tuple(contrast))
    if precision is not None:
        if scratch is None:
            raise ValueError("Specify explicit scratch for a precision request")
        if grid:
            ensemble_grid.check_memory(plan, spec, 1, memory)
        spec["precision"] = precision_requests.prepare(
            plan, spec, precision, memory=memory
        )

    return spec, selection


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
    time=None,
    statistic=None,
    precision=None,
    workers=1,
    scratch=None,
    checkpoint_every=None,
    checkpoint_seconds=None,
    resume=False,
    retries=1,
    max_bytes=None,
    max_inodes=None,
    max_attempts=None,
    max_memory=None,
    reserve=0.5,
    adaptive=False,
    retention="automatic",
):
    """Reduce count indexed Hamiltonians to a saved compact estimate.

    Use indices 1 through count. Choose a self-contained statistic dictionary for
    a grid, or the family’s scalar selectors. A grid or precision request requires
    explicit scratch. Use existing writable directories with neither inside the
    other. The working directory cannot itself be scratch.

    The returned EnsembleResult carries id, metadata and values. Each grid
    quantity has aligned x, estimate, se, retained, status and se_status vectors
    plus axis and units. A missing error can accompany a usable estimate. See
    metadata for the requested count and failures. Errors describe variation under
    the recorded deletion method.

    With scratch, the default thresholds are 32 draws or 30 seconds. Elapsed time
    is checked between batches. resume=True requires matching work. retries counts
    additional tries within limits. A scientific refusal stays with its input.
    Check the execution ledger separately from point support.

    After verification, automatic retention releases the checkpoint and receipt.
    The receipt policy keeps completion evidence and manual keeps the completed
    checkpoint as well. Invalid selectors, insufficient capacity and conflicting
    checkpoints stop the request. Preserve unfinished work and recovery fragments.
    """
    system = environment()
    memory = ensemble_resources.memory_limit(max_memory, reserve)
    spec, selection = prepare(
        plan,
        count=count,
        scratch=scratch,
        system=system,
        memory=memory,
        direction=direction,
        groups=groups,
        channel=channel,
        contrast=contrast,
        observable=observable,
        time=time,
        statistic=statistic,
        precision=precision,
    )
    grid = statistic is not None
    if (
        retention not in ("automatic", "manual", "receipt")
        or retention != "automatic"
        and scratch is None
    ):
        raise ValueError("Choose automatic cleanup or manual retention with scratch")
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
    schedule = checkpoint_policy(
        checkpoint_every, checkpoint_seconds, adaptive, scratch is not None
    )
    if resume and scratch is None:
        raise ValueError("Specify an explicit scratch directory for checkpointing")
    if not resume and max_attempts is not None and max_attempts < count:
        raise ValueError("Insufficient draw attempts in this allocation")
    if type(resume) is not bool:
        raise ValueError("Specify whether to resume")
    store = storage.directory(store)
    space = storage.Space(max_bytes, max_inodes)
    if not resume:
        overhead = (
            precision_requests.publication_bytes(spec["precision"])
            if precision is not None
            else 0
        )
        space.check(store, len(encode(spec)) + 256 + overhead, preflight=True)
    if (
        "precision" in spec
        and 20 * precision_requests.publication_bytes(spec["precision"]) > memory
    ):
        raise MemoryError("Insufficient memory for the precision report")
    if not grid and max_memory is None and reserve == 0.5:
        active = 1 if resume else workers
        if plan.experiment == "states":
            survival.check_memory(plan, active, half_available=memory)
        if plan.experiment == "spectra":
            spectral_power.check_memory(plan, active, half_available=memory)
    if (
        not grid
        and ensemble_resources.scalar_costs(plan, spec, 1 if resume else workers)[0]
        > memory
    ):
        raise MemoryError("Insufficient memory for the simultaneous workers and reducer")
    state = (
        ensemble_grid.GridReduction(spec, plan, memory=memory)
        if grid
        else Reduction(spec)
    )
    state.execution = dict(
        attempts=0, checkpoints=0, checkpoint_seconds=0.0, policy=schedule
    )
    if grid:
        state.check_memory(1 if resume else workers)
        if plan.experiment == "delays":
            state.summary.bind(statistic)

    def initialize():
        _retry_write(state, retries, "checkpoint", lambda: _checkpoint(state, space))

    with _workspace(
        scratch, store, state, space, resume, retention, initialize
    ) as finished:
        if finished is not None:
            state.execution.update(
                reused=count, peak_bytes=space.peak_bytes, peak_inodes=space.peak_inodes
            )
            return replace(finished, execution=state.execution)
        missing = count - state.completed - len(state.waiting)
        state.execution["reused"] = count - missing
        extra = None if max_attempts is None else max_attempts - missing
        if extra is not None and extra < 0:
            raise ValueError("Insufficient draw attempts in this allocation")
        if grid and state.completed < count:
            state.check_capacity(workers, space, store)
        if state.completed < count:
            if (
                resume
                and not grid
                and workers > 1
                and ensemble_resources.scalar_costs(plan, spec, workers)[0] > memory
            ):
                raise MemoryError("Insufficient memory for resumed workers")
            _collect(
                plan,
                selection,
                state,
                workers,
                retries,
                extra,
                schedule,
                space,
                system,
                state.execution,
            )
            if grid and state.projected:
                state.second_pass(
                    lambda: _read_checkpoint(space.work / "checkpoint.json")
                )
        if grid:
            values, support = state.estimates(store)
        elif state.spectra:
            values, support = state.moments[0][0].estimates(plan, spec["time"])
        elif spec.get("observable") == "delta_survival":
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

        result = _publish_result(spec, state, space, store, values, support, retries)
        space.published = result
    state.execution.update(peak_bytes=space.peak_bytes, peak_inodes=space.peak_inodes)
    return replace(result, execution=state.execution)
