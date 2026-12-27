import ctypes
import json
import multiprocessing
import os
import resource
import signal
import subprocess
import sys
import threading
from contextlib import suppress
from dataclasses import replace
from functools import lru_cache
from time import monotonic

import psutil

from . import ensemble, ensemble_grid
from . import ensemble_resources as resources
from . import ensemble_timing as timing
from .draws import unsigned
from .ensemble_store import CapacityError, directory, encode, load
from .records import environment


def thread_counts():
    import numba
    import numpy as np
    import scipy.linalg

    observed = dict(numba=numba.get_num_threads())
    for name, module in (
        ("numpy", np.linalg._umath_linalg),
        ("scipy", scipy.linalg._fblas),
    ):
        lib = ctypes.CDLL(module.__file__)
        for symbol in (
            "openblas_get_num_threads",
            "scipy_openblas_get_num_threads",
            "openblas_get_num_threads64_",
            "scipy_openblas_get_num_threads64_",
            "MKL_Get_Max_Threads",
        ):
            if query := getattr(lib, symbol, None):
                observed[name] = query()
                break
        else:
            observed[name] = None
    return observed


@lru_cache(maxsize=1)
def ensure_threads(threads):
    measured = thread_counts()
    if any(x != threads for x in measured.values()):
        raise ValueError("Unverified or mismatched numerical thread count")
    return measured


def _sample_memory(stop, peak, memory):
    try:
        _monitor(stop, peak, memory)
    except (OSError, psutil.Error) as exc:
        peak["failure"] = str(exc)
        print("FAILED_ENSEMBLE_MONITOR", file=sys.stderr, flush=True)


def _monitor(stop, peak, memory):
    root = psutil.Process()
    while not stop.is_set():
        sizes = []
        for process in multiprocessing.active_children():
            with suppress(psutil.NoSuchProcess):
                sizes.append(psutil.Process(process.pid).memory_info().rss)
        peak["total"] = max(peak["total"], root.memory_info().rss + sum(sizes))
        peak["worker"] = max(peak["worker"], max(sizes, default=0))
        if peak["total"] > memory:
            print("EXCEEDED_ENSEMBLE_MEMORY", file=sys.stderr, flush=True)
            return
        stop.wait(0.015)


def run_child():
    data = json.load(sys.stdin)
    task = data["request"]
    if dict(environment()) != task["environment"]:
        raise ValueError("Numerical environment changed since planning")
    measured = ensure_threads(data["threads"])
    peak = dict(total=0, worker=0)
    stop = threading.Event()
    monitor = threading.Thread(target=_sample_memory, args=(stop, peak, data["memory"]))
    monitor.start()
    try:
        result = ensemble.ensemble(
            ensemble_grid.restore_plan(task),
            count=data["count"],
            store=task["store"],
            scratch=task["scratch"],
            workers=data["workers"],
            precision=task["precision"],
            resume=data["resume"],
            **task["selection"],
            **task["controls"],
            **data["limits"],
        )
    finally:
        stop.set()
        monitor.join()
    if "failure" in peak:
        raise MemoryError("Cannot establish memory usage")
    scale = 1 if sys.platform == "darwin" else 1024
    if data["workers"] > 1:
        peak["worker"] = max(
            peak["worker"], scale * resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        )
    peak["total"] = max(
        peak["total"], scale * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    peak["upper"] = (
        scale * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        + data["workers"] * peak["worker"]
    )
    print(
        encode(
            dict(
                id=result.id,
                execution=result.execution,
                events=result.publication_events,
                threads=measured,
                peak=peak,
            )
        ).decode(),
        flush=True,
    )


def _supervise(payload, threads, deadline, memory):
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("No time left for this allocation")
    launch = [
        sys.executable,
        "-B",
        "-c",
        "from rmtpy.ensemble_execution import run_child; run_child()",
    ]
    child = subprocess.Popen(
        launch,
        env=os.environ
        | timing.settings(threads)
        | {"RMTPY_ENSEMBLE_THREADS": str(threads)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    peak = 0
    try:
        while True:
            wait = 0.025
            if deadline is not None:
                wait = min(wait, deadline - monotonic())
                if wait <= 0:
                    raise TimeoutError(
                        "Allocation elapsed, retain the verified checkpoint"
                    )
            try:
                output, errors = child.communicate(input=payload, timeout=wait)
                break
            except subprocess.TimeoutExpired as timeout:
                payload = None
                if b"FAILED_ENSEMBLE_MONITOR" in (timeout.stderr or b""):
                    raise MemoryError("Unverified memory use") from None
                if b"EXCEEDED_ENSEMBLE_MEMORY" in (timeout.stderr or b""):
                    raise MemoryError("Worker memory limit reached") from None
                with suppress(psutil.NoSuchProcess):
                    peak = max(peak, psutil.Process(child.pid).memory_info().rss)
                    if peak > memory:
                        raise MemoryError("Process memory limit reached") from None
    except BaseException:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        raise
    if child.returncode:
        raise RuntimeError(
            "Ensemble allocation failed: " + errors.decode(errors="replace")[-2048:]
        )
    report = json.loads(output)
    peak = max(peak, report["peak"]["total"])
    if (
        max(peak, report["peak"]["worker"]) > memory
        or b"EXCEEDED_ENSEMBLE_MEMORY" in errors
    ):
        raise MemoryError("Ensemble memory limit reached")
    return report, peak, report["peak"]["worker"]


def execute_ensemble(schedule, *, resume=False, max_attempts=None):
    """Execute the selected local schedule under supervision.

    Recheck identity and available resources. For a continuation use resume=True
    and the original schedule. max_attempts can tighten the planned bound. Give
    enough attempts to finish every missing index.

    Return a verified EnsembleResult. Capture execution now for elapsed time,
    workers, memory and shortfalls. A later load restores the scientific record
    only.

    An altered or infeasible schedule, inadequate capacity, worker failure or
    timeout can interrupt execution. Preserve evidence and check for a completed
    publication before retrying.
    """
    start = monotonic()
    schedule.verify()
    if type(resume) is not bool:
        raise ValueError("Specify whether to resume")
    task = schedule.request
    choice = schedule.selected
    store, scratch = directory(task["store"]), directory(task["scratch"])
    budget = schedule.limits["budget"]
    caps = resources.limits(store, scratch, budget, schedule.limits["reserve"])
    if caps["cores"] is None or choice["cores"] > caps["cores"]:
        raise CapacityError("Insufficient or unknown available cores")
    if caps["memory"] is None or caps["memory"] < choice["cost"]["memory"]:
        raise MemoryError("Insufficient or unknown available memory")
    if not resume and (issues := resources.insufficient(caps, choice["cost"])):
        raise CapacityError(", ".join(issues))
    limits = {
        k: budget.get(k)
        for k in ("max_bytes", "max_inodes", "max_attempts", "max_memory")
    }
    limits["reserve"] = caps["reserve"]
    if max_attempts is not None:
        allowed = unsigned(max_attempts, bits=64, name="max_attempts")
        if limits["max_attempts"] is not None and allowed > limits["max_attempts"]:
            raise ValueError("Cannot raise the planned attempt limit")
        limits["max_attempts"] = allowed
    if (
        not resume
        and limits["max_attempts"] is not None
        and limits["max_attempts"] < schedule.count
    ):
        raise ValueError("Insufficient attempts for the planned work")
    payload = encode(
        dict(
            request=task,
            memory=caps["memory"],
            workers=choice["workers"],
            threads=choice["threads"],
            count=choice["count"],
            limits=limits,
            resume=resume,
        )
    )
    wall = choice["seconds_limit"]
    deadline = None if wall is None else start + 0.95 * wall
    details, peak, worker = _supervise(
        payload, choice["threads"], deadline, caps["memory"]
    )
    result = load(details["id"], store=store)
    elapsed = monotonic() - start
    if wall is not None and elapsed > wall:
        error = TimeoutError("Verification passed the allocation deadline")
        error.result_id = result.id
        error.elapsed = elapsed
        raise error
    if (
        result.metadata["count"] != schedule.count
        or result.metadata["environment"] != task["environment"]
    ):
        raise ValueError("Foreign execution result")
    report = details["execution"]
    report.update(
        threads=details["threads"],
        workers=choice["workers"],
        requested=task["count"],
        achieved=schedule.count,
        count_shortfall=schedule.shortfall,
        precision_count_shortfall=schedule.precision_shortfall,
        forecast=schedule.forecast,
        seconds=elapsed,
        core_seconds=choice["cores"] * elapsed,
        peak_memory=peak,
        peak_worker=worker,
        memory_upper=details["peak"]["upper"],
    )
    result = replace(
        result, execution=report, publication_events=tuple(map(tuple, details["events"]))
    )
    if not resume:
        report["measurement"] = timing.measurement(result, task | choice, elapsed, peak)
    return result
