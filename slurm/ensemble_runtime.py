import json
import os
import re
import signal
import sys
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic, time

import psutil

from rmtpy import ensemble, ensemble_grid, ensemble_resources
from rmtpy.ensemble_execution import ensure_threads
from rmtpy.ensemble_store import CapacityError, directory, encode, identity, load
from rmtpy.records import environment

from .ensemble import MIB, transport
from .ensemble_ranks import high_water, ranks, recover_exchange, serve


def verify(job):
    if job["version"] != 1 or not re.fullmatch("[1-9][0-9]*", os.environ["SLURM_JOB_ID"]):
        raise ValueError("Invalid ensemble job")
    for key, value in (
        ("NTASKS", job["workers"]),
        ("JOB_NUM_NODES", 1),
        ("CPUS_PER_TASK", job["cpus"]),
        ("MEM_PER_NODE", job["memory_mib"]),
    ):
        if os.environ.get("SLURM_" + key) != str(value):
            raise ValueError(f"Mismatched allocation {key}")
    if job["request"]["environment"] != dict(environment()):
        raise ValueError("Unexpected numerical environment")
    return ensure_threads(job["threads"])


def capacity(job, *, launching=False):
    task = job["request"]
    store, scratch = directory(task["store"]), directory(task["scratch"])
    if (
        str(store) != task["store"]
        or str(scratch) != task["scratch"]
        or store.is_relative_to(scratch)
        or scratch.is_relative_to(store)
        or scratch == Path.cwd()
    ):
        raise ValueError("Supply separate explicit directories")
    budget = job["budget"] | {"max_memory": job["memory_mib"] * MIB}
    caps = ensemble_resources.limits(store, scratch, budget, job["reserve"])
    if caps["cores"] is None or caps["cores"] < job["cpus"] * job["workers"]:
        raise CapacityError("Insufficient or unknown available cores")
    if caps["memory"] < job["required_memory"]:
        raise MemoryError("Insufficient memory for this allocation")
    overhead = transport(
        0 if job["attempts"] == 0 else job["workers"], caps["scratch"]["block"]
    )
    limits = dict(
        max_attempts=job["attempts"],
        reserve=job["reserve"],
        max_memory=budget["max_memory"],
    )
    for name in ("bytes", "inodes"):
        k = "max_" + name
        if (launching or not job["resume"]) and (
            caps["scratch"][k] is None or caps["scratch"][k] < overhead[name]
        ):
            raise CapacityError(f"Insufficient scratch {name} for local rank exchange")
        if k in budget:
            limits[k] = budget[k] - overhead[name]
        for location in ("scratch", "store"):
            if caps[location][k] is not None and (
                location == "scratch" or caps["shared"]
            ):
                caps[location][k] -= overhead[name]
    caps["budget"] = budget | limits
    plan = ensemble_grid.restore_plan(task)
    spec, _ = ensemble.prepare(
        plan,
        count=job["count"],
        scratch=scratch,
        system=environment(),
        precision=task["precision"],
        memory=caps["memory"],
        **task["selection"],
    )
    if job["resume"] and not launching:
        recover_exchange(scratch, identity(spec))
    else:
        cost = ensemble_resources.estimate(
            plan, spec, job["workers"], job["threads"], caps, task["controls"]["retries"]
        )
        if launching:
            work = scratch / ("ensemble-" + identity(spec))
            checkpoint = work / "checkpoint.json"
            block = caps["scratch"]["block"]
            credit = dict(
                max_inodes=2,
                max_bytes=block
                + min(cost["checkpoint_bytes"], checkpoint.stat().st_blocks * 512),
            )
            for location in ("scratch", "store") if caps["shared"] else ("scratch",):
                for k, value in credit.items():
                    if caps[location][k] is not None:
                        caps[location][k] += value
        if issues := ensemble_resources.insufficient(caps, cost):
            raise CapacityError(", ".join(issues))
    return plan, caps, limits, overhead


class Usage:
    def __init__(self, deadline, limit):
        self.deadline = deadline
        self.limit = limit
        self.root = psutil.Process()
        self.processes = {}
        self.peak = 0
        self.worker = 0
        self.attempts = 0
        self.steps = 0
        self.startup = 0.0

    def register(self, pid):
        if pid == os.getpid() or pid in self.processes:
            raise ValueError("Duplicate rank process")
        try:
            self.processes[pid] = psutil.Process(pid)
        except psutil.NoSuchProcess as exc:
            raise BrokenProcessPool("Rank disappeared before admission") from exc
        self.sample()

    def clear(self):
        self.processes = {}
        self.steps += 1

    def sample(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise RuntimeError("Allocation deadline reached")
        sizes = []
        try:
            for process in tuple(self.processes.values()):
                with suppress(psutil.NoSuchProcess):
                    sizes.append(process.memory_info().rss)
            self.worker = max(self.worker, max(sizes, default=0))
            self.peak = max(
                self.peak, high_water(), self.root.memory_info().rss + sum(sizes)
            )
        except (psutil.Error, OSError) as exc:
            raise MemoryError("Cannot measure allocation memory") from exc
        if self.peak > self.limit:
            raise MemoryError("Allocation memory limit reached")
        signal.setitimer(signal.ITIMER_REAL, min(0.02, remaining))

    @contextmanager
    def monitor(self):
        previous = signal.signal(signal.SIGALRM, self.sample)
        try:
            self.sample()
            yield
            self.sample()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def coordinate(job, started):
    elapsed = time() - started
    if elapsed < 0:
        raise ValueError("Unexpected start time")
    begin = monotonic() - elapsed
    seconds = job["seconds"]
    if "SLURM_JOB_END_TIME" in os.environ:
        seconds = min(seconds, int(os.environ["SLURM_JOB_END_TIME"]) - started)
    deadline = begin + seconds * 0.95
    if monotonic() >= deadline:
        raise TimeoutError("No time left in this allocation")
    threads = verify(job)
    plan, caps, limits, overhead = capacity(job)
    task = job["request"]
    usage = Usage(deadline, caps["memory"])

    def factory(state):
        if job["resume"] or usage.steps:
            capacity(job, launching=True)
        return ranks(job, state, usage)

    with usage.monitor(), ensemble._executor.set(factory):
        result = ensemble.ensemble(
            plan,
            count=job["count"],
            store=task["store"],
            scratch=task["scratch"],
            workers=job["workers"],
            precision=task["precision"],
            resume=job["resume"],
            **task["controls"],
            **task["selection"],
            **limits,
        )
        if (
            result != load(result.id, store=task["store"])
            or result.metadata["environment"] != task["environment"]
            or result.metadata["count"] != job["count"]
        ):
            raise ValueError("Foreign ensemble result")
    duration = monotonic() - begin
    cores = job["cpus"] * job["workers"]
    report = result.execution.copy()
    if usage.steps:
        for name in ("bytes", "inodes"):
            report["peak_" + name] += overhead[name]
    report.update(
        workers=job["workers"],
        active_cores=job["workers"] * job["threads"],
        threads=threads,
        requested=task["count"],
        achieved=job["count"],
        count_shortfall=job["shortfall"],
        precision_count_shortfall=job["precision_shortfall"],
        forecast=job["forecast"],
        unknown=caps["unknown"],
        allocated_cores=cores,
        seconds=duration,
        core_seconds=duration * cores,
        steps=usage.steps,
        longest_startup=usage.startup,
        peak_memory=max(usage.peak, high_water(), usage.worker),
        high_water_bound=high_water() + job["workers"] * usage.worker,
        peak_worker=usage.worker,
        transport=overhead,
    )
    return dict(id=result.id, execution=report, events=result.publication_events)


def main():
    mode, key, value, *window = sys.argv[1:]
    if mode == "rank":
        start, wall = map(float, window)
        end = start + wall
        if "SLURM_JOB_END_TIME" in os.environ:
            end = min(end, int(os.environ["SLURM_JOB_END_TIME"]))
        remaining = end - time() - 0.08 * (end - start)
        if remaining <= 0:
            raise TimeoutError("No time left for a rank")
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        serve(Path(value), key, verify)
    elif mode == "coordinate":
        raw = sys.stdin.buffer.read()
        job = json.loads(raw)
        if raw != encode(job) + b"\n" or key != identity(job):
            raise ValueError("Modified job script")
        print(encode(coordinate(job, float(value))).decode(), flush=True)
    else:
        raise ValueError("Unknown ensemble execution role")


if __name__ == "__main__":
    main()
