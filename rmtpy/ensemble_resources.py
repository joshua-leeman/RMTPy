import math

import psutil

from . import plans
from .ensemble_store import encode


def memory_limit(max_memory, reserve):
    if type(reserve) not in (int, float) or not 0 <= reserve < 1:
        raise ValueError("Reserve a fraction of memory in [0,1)")
    return math.floor(plans.available_memory(max_memory) * (1 - reserve))


def scalar_costs(plan, spec, workers):
    costs = plans.capacity(plan, workers=workers, count=workers)
    groups = spec["groups"]
    size = 2 * len(spec.get("channels", [])) + 1
    entries = (size + 1) * (size + 2) // 2 if size > 1 else 21
    reducer = groups * 6 * 4096 if groups else 4096 * entries
    publication = len(encode(spec)) + 4096 + 128 * spec["count"] + 32 * (groups or 0)
    checkpoint = publication + reducer
    required = (
        sum(costs[k] for k in ("workers", "receipts", "staging"))
        + 10 * (checkpoint + publication)
        + workers * (128 * plan.dimension + reducer)
    )
    return required, checkpoint, publication


def _lesser(name, automatic, explicit, unknown):
    if automatic is None:
        unknown.append(name)
    limits = [x for x in (automatic, explicit) if x is not None]
    return min(limits) if limits else None


def limits(store, scratch, budget, reserve):
    import os

    from .ensemble_store import available

    unknown = []
    try:
        memory = psutil.virtual_memory().available
    except OSError, NotImplementedError:
        memory = None
    available_memory = _lesser("max_memory", memory, budget.get("max_memory"), unknown)
    cores = _lesser("cores", os.process_cpu_count(), budget.get("cores"), unknown)
    locations = {}
    for k, path in (("store", store), ("scratch", scratch)):
        free = available(path)
        locations[k] = dict(block=max(4096, path.stat().st_blksize))
        for name, value in zip(("max_bytes", "max_inodes"), free, strict=True):
            locations[k][name] = _lesser(f"{k}.{name}", value, budget.get(name), unknown)
    return dict(
        **locations,
        shared=scratch.stat().st_dev == store.stat().st_dev,
        unknown=unknown,
        cores=cores,
        available_memory=available_memory,
        memory=math.floor(available_memory * (1 - reserve))
        if available_memory is not None
        else None,
        budget=budget,
        reserve=reserve,
    )


def ceiling(limits, cores):
    budget = limits["budget"]
    bounds = []
    if "seconds" in budget:
        bounds.append(budget["seconds"])
    if "core_seconds" in budget:
        bounds.append(budget["core_seconds"] / cores)
    return min(bounds) if bounds else None


def _blocks(n, b):
    return ((n + b - 1) // b) * b


def estimate(plan, spec, workers, threads, limits, retries, measured=0):
    from . import ensemble_grid, precision

    if spec["version"] == 2:
        required, checkpoint, publication = ensemble_grid.requirements(
            plan, spec, workers
        )
        waiting = workers * (4 * plan.row_bytes + 8192)
    else:
        required, checkpoint, publication = scalar_costs(plan, spec, workers)
        waiting = (workers - 1) * checkpoint
        if "precision" in spec:
            extra = precision.publication_bytes(spec["precision"])
            required += 20 * extra
            publication += extra
    events = 64 * (spec["count"] + 2) * (1 + 2 * retries)
    checkpoint += events + (waiting if workers > 1 else 0)
    publication += events
    sb, pb = limits["scratch"]["block"], limits["store"]["block"]
    cp = _blocks(checkpoint, sb)
    output = _blocks(publication, pb)
    scratch = sb + 2 * cp
    peak = max(scratch, sb + cp + output)
    runtime = psutil.Process().memory_info().rss
    baseline = max(runtime, 256 * 1024**2)
    libraries = (
        baseline
        + ((baseline - runtime) * workers if workers > 1 else 0)
        + workers * threads * 8 * 1024**2
    )
    memory = max(measured, required + libraries + 10 * (events + waiting))
    return dict(
        memory=memory,
        library_allowance=libraries,
        model=required,
        checkpoint_bytes=cp,
        publication_bytes=output,
        scratch_bytes=scratch,
        peak_bytes=peak,
        peak_inodes=3,
    )


def insufficient(limits, cost):
    reasons = []

    def check(label, available, needed):
        if available is None:
            reasons.append(f"unknown {label}")
        elif needed > available:
            reasons.append(f"insufficient {label}")

    check("memory", limits["memory"], cost["memory"])
    for location in ("store", "scratch"):
        caps = limits[location]
        need = (
            cost["scratch_bytes"] if location == "scratch" else cost["publication_bytes"]
        )
        check(
            f"{location} bytes",
            caps["max_bytes"],
            cost["peak_bytes"] if limits["shared"] else need,
        )
        check(
            f"{location} inodes",
            caps["max_inodes"],
            3 if location == "scratch" or limits["shared"] else 1,
        )
    for resource, key in (("max_bytes", "peak_bytes"), ("max_inodes", "peak_inodes")):
        if resource in limits["budget"] and limits["budget"][resource] < cost[key]:
            reasons.append(f"insufficient combined {resource}")
    return reasons
