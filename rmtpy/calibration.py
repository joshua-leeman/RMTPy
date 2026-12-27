import json
import re

from . import ensemble_grid, intervals, precision
from .ensemble_store import EnsembleResult, encode, identity, verify


def _range(data):
    if type(data) is not dict or set(data) != {"seed", "first_stream", "count"}:
        raise ValueError("Specify one master seed and a contiguous stream range")
    for name in ("seed", "first_stream"):
        if type(data[name]) is not int or not 0 <= data[name] < 2**128:
            raise ValueError("Invalid stream range")
    n = intervals.size(data["count"])
    if data["first_stream"] + n > 2**128:
        raise ValueError("Stream range exceeds the indexed generator")
    return data.copy()


def _overlap(a, b):
    return (
        a["seed"] == b["seed"]
        and a["first_stream"] < b["first_stream"] + b["count"]
        and b["first_stream"] < a["first_stream"] + a["count"]
    )


def _design(data):
    if type(data) is not dict:
        raise ValueError("Specify the independent holdout design")
    data = data.copy()
    descriptions = {
        k: intervals.label(data.pop(k, None))
        for k in ("source", "assumptions", "domain", "limitations")
    }
    tuning = data.pop("tuning", None)
    holdouts = _range(data)
    if tuning is not None:
        tuning = _range(tuning)
        if _overlap(holdouts, tuning):
            raise ValueError("Tuning overlaps validation")
    return dict(**holdouts, **descriptions, tuning=tuning)


def _series(m):
    seq = m["plan"]["sequence"]
    return dict(seed=seq["master_seed"], first_stream=seq["stream"], count=1)


def mismatch(evidence, m, signature):
    if evidence["signature"] != signature:
        return "calibration_mismatch"
    design = evidence["design"]
    if (
        _overlap(_series(m), design)
        or design["tuning"]
        and _overlap(_series(m), design["tuning"])
    ):
        return "dependent_evidence"
    return None


def _verified(parent):
    if not isinstance(parent, EnsembleResult):
        raise ValueError("Calibration requires verified compact parents")
    verify(parent)
    if parent.metadata["plan"]["sequence"]["generation"]["law"] == "fixed":
        raise ValueError("A fixed system cannot provide independent holdouts")
    return parent.metadata


def _records(trials, design, request, sig, commitments):
    for record in trials:
        if type(record) is not dict or set(record) - {
            "attempt",
            "retry",
            "result",
            "reason",
        }:
            raise ValueError("Supply each held-out parent or record its absence")
        i = record.get("attempt")
        retry = record.get("retry", 0)
        if (
            type(i) is not int
            or not 1 <= i <= design["count"]
            or type(retry) is not int
            or retry < 0
        ):
            raise ValueError("Invalid holdout attempt or retry")
        parent = record.get("result")
        if parent is None:
            why = intervals.label(record.get("reason"))
            key = why
            outcome = dict(reason=why)
        else:
            m = _verified(parent)
            if (
                "reason" in record
                or _series(m)
                != dict(
                    seed=design["seed"],
                    first_stream=design["first_stream"] + i - 1,
                    count=1,
                )
                or precision.signature(m, request) != sig
            ):
                raise ValueError("Mismatched validation estimator, domain or stream")
            points = precision.report(m, parent.values, request, trial=True)["points"]
            outcome = {k: [p[k] for p in points] for k in ("lower", "upper", "reason")}
            key = parent.id
        history = commitments.setdefault(i, {})
        item = (parent is not None, key)
        if history.setdefault(retry, item) != item:
            raise ValueError("Conflicting calibration parent")
        yield dict(attempt=i, retry=retry, **outcome)
    for history in commitments.values():
        last = max(history)
        if any(done and retry != last for retry, (done, _) in history.items()):
            raise ValueError("A completed holdout cannot be retried")


def calibrate(prototype, *, precision: dict, trials, target, design):
    """Score a fixed-count procedure on independent validation trials.

    Supply a compact prototype, precision specification, trial records, target and
    prespecified design. The caller must ensure independence from tuning and
    application data. Return evidence binding the procedure, criteria, trial
    digest, retries and scores. Reject mismatched designs or a procedure already
    carrying evidence.
    """
    from .precision import prepare, signature

    m = _verified(prototype)
    request = prepare(ensemble_grid.restore_plan(m), m, precision, prototype.values)
    if "evidence" in request or request["stopping"] != "fixed":
        raise ValueError("Calibrate a fixed-count procedure on fresh trials")
    design = _design(design)
    sig = signature(m, request)
    if mismatch(dict(signature=sig, design=design), m, sig):
        raise ValueError("Keep inference separate from validation and tuning")
    n = len(request["positions"])
    target = intervals.reference(target, request["units"], n)
    criteria = {
        k: request[k]
        for k in ("level", "confidence", "shortfall", "scope", "conditional")
    }
    commitments = {}
    records = _records(trials, design, request, sig, commitments)
    rows, retries = intervals.attempts(records, design["count"], n)
    fields = dict(
        signature=sig,
        design=design,
        criteria=criteria,
        target=target,
        results=intervals.score(rows, target, criteria),
        retries=retries,
        trial_digest=identity(commitments),
    )
    return validate(dict(**fields, digest=identity(fields)))


def validate(record):
    if type(record) is not dict or set(record) != {
        "signature",
        "design",
        "criteria",
        "target",
        "results",
        "retries",
        "trial_digest",
        "digest",
    }:
        raise ValueError("Supply compact validation evidence")
    data = record.copy()
    if data.pop("digest") != identity(data) or any(
        type(data[k]) is not str or not re.fullmatch("[0-9a-f]{64}", data[k])
        for k in ("signature", "trial_digest")
    ):
        raise ValueError("Damaged validation evidence")
    design = _design(data["design"])
    if type(data["criteria"]) is not dict or set(data["criteria"]) != {
        "level",
        "confidence",
        "shortfall",
        "scope",
        "conditional",
    }:
        raise ValueError("Invalid coverage policy")
    criteria = intervals.policy(**data["criteria"])
    target = data["target"]
    if type(target) is not dict or type(target.get("value")) is not list:
        raise ValueError("Invalid target band")
    n = intervals.size(len(target["value"]))
    target = intervals.reference(target, target.get("units"), n)
    if type(data["retries"]) is not dict or any(
        not intervals.label(k) or type(v) is not int or v <= 0
        for k, v in data["retries"].items()
    ):
        raise ValueError("Invalid retry counts")
    results = data["results"]
    if (
        type(results) is not list
        or len(results) != (1 if criteria["scope"] == "simultaneous" else n)
        or any(type(x) is not dict for x in results)
    ):
        raise ValueError("Missing coverage scores")
    checked = [
        intervals.coverage(x.get("counts"), design["count"], criteria, target["risk"])
        for x in results
    ]
    if encode(data) != encode(
        dict(data, criteria=criteria, target=target, design=design, results=checked)
    ):
        raise ValueError("Inconsistent validation evidence")
    return json.loads(encode(record))
