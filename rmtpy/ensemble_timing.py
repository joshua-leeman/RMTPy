import math
import re
from collections import defaultdict
from statistics import median

from .ensemble_store import identity

THREADS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def settings(threads):
    return dict.fromkeys(THREADS, str(threads))


def workload(spec, controls):
    data = spec.copy()
    del data["count"]
    data["environment"] = {
        k: v for k, v in data["environment"].items() if k not in THREADS
    }
    return identity([data, controls])


def measurement(result, options, seconds, peak):
    m = result.metadata
    evidence = [
        m.get(k)
        for k in (
            "status",
            "retained",
            "failures",
            "setting_retained",
            "input_digest",
            "diagnostics",
            "sizes",
        )
    ]
    return dict(
        workload=options["workload"],
        count=m["count"],
        workers=options["workers"],
        threads=options["threads"],
        outcome=identity([result.values, evidence]),
        seconds=seconds,
        peak_memory=peak,
        retries=len(m["retries"]) + len(result.publication_events),
        regime=options["regime"],
    )


def validate(samples, key, regime):
    groups = defaultdict(list)
    outputs = {}
    for row in samples:
        if (
            type(row) is not dict
            or set(row)
            != {
                "workload",
                "regime",
                "count",
                "workers",
                "threads",
                "outcome",
                "seconds",
                "peak_memory",
                "retries",
            }
            or row["workload"] != key
            or row["regime"] != regime
            or any(
                type(row[k]) is not int or row[k] < 1
                for k in ("count", "workers", "threads", "peak_memory")
            )
            or row["workers"] > row["count"]
            or type(row["seconds"]) not in (int, float)
            or not math.isfinite(row["seconds"])
            or row["seconds"] <= 0
            or type(row["retries"]) is not int
            or row["retries"] != 0
            or type(row["outcome"]) is not str
            or not re.fullmatch("[a-f0-9]{64}", row["outcome"])
        ):
            raise ValueError(
                "Use successful matched timings with identical inputs, precision and policy"
            )
        n = row["count"]
        if outputs.setdefault(n, row["outcome"]) != row["outcome"]:
            raise ValueError("Mismatched estimates, exclusions or support")
        groups[row["workers"], row["threads"], n].append(row)
    return groups


def timing(groups, workers, threads, n):
    observed = groups.get((workers, threads, n), [])
    baseline = groups.get((1, 1, n), [])
    if not observed:
        return None
    times = [m["seconds"] for m in observed]
    elapsed = median(times)
    cores = workers * threads
    efficiency = (
        median(m["seconds"] for m in baseline) / (cores * elapsed) if baseline else None
    )
    return dict(
        seconds=elapsed,
        range=[min(times), max(times)],
        repetitions=len(times),
        core_seconds=cores * elapsed,
        efficiency=efficiency,
        peak_memory=max(m["peak_memory"] for m in observed),
    )


def choose(candidates, objective, efficiency, override):
    ranked = []
    for row in candidates:
        if row["reasons"]:
            continue
        costs = row["timing"]
        serial = row["cores"] == 1
        if not (override or serial):
            if not costs or costs["efficiency"] is None:
                row["reasons"].append("missing matched timing")
                continue
            if objective == "efficient" and costs["efficiency"] < efficiency:
                row["reasons"].append("below efficiency threshold")
                continue
        metric = "core_seconds" if objective == "cost" else "seconds"
        value = costs[metric] if costs else math.inf
        ranked.append(((-row["count"], value, row["cores"], row["threads"]), row))
    return min(ranked, key=lambda pair: pair[0])[1] if ranked else None
