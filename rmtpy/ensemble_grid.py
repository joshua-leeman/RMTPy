import csv
import math
import re
from base64 import b64decode, b64encode
from dataclasses import asdict, fields, replace

import numpy as np
import psutil

from . import plans, sampling
from .ensemble_store import Comparison, encode, identity
from .records import Allocation, Observation, Receipt, Run, environment
from .store import _allocation

CHANNELS = ("transmission", "correlations", "enhancement")


def family(plan):
    if plan.experiment == "delays":
        from . import delay_grid

        return delay_grid
    if plan.experiment in CHANNELS:
        from . import channel_grid

        return channel_grid
    if plan.experiment == "spectra":
        from . import spectral_grid

        return spectral_grid
    if plan.experiment == "states":
        from . import state_grid

        return state_grid
    if plan.experiment == "widths":
        from . import width_grid

        return width_grid
    if plan.experiment == "resonances":
        from . import pole_grid

        return pole_grid
    raise ValueError("Unsupported ensemble statistic for this experiment")


def _deletion_method(plan, request):
    if "groups" in request and plan.experiment in CHANNELS:
        return "original-index weighted group deletion"
    if plan.experiment == "states":
        return "whole Hamiltonian deletion, centered populations v3"
    if request["kind"] in ("power", "open_powers"):
        selections = request, request.get("against") or {}
        if any((s.get("window") or {}).get("kind") == "gaussian" for s in selections):
            return "whole Hamiltonian deletion, centered Gaussian power v2"
    return "whole Hamiltonian deletion"


def specification(plan, count, statistic, system):
    plans.validate_plan(plan)
    if (
        type(count) is not int
        or sampling.draw_index(count) != count
        or type(statistic) is not dict
    ):
        raise ValueError("Specify an ensemble statistic and a positive number of draws")
    request = family(plan).request(plan, count, statistic)
    return dict(
        version=2,
        plan=asdict(plan),
        measurement_id=plan.measurement_id,
        count=count,
        statistic=request,
        method=_deletion_method(plan, request),
        uncertainty="descriptive SE",
        environment=system,
    )


def numbers(values):
    a = np.asarray(values, dtype=object)
    if (
        a.ndim != 1
        or not a.size
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in a)
    ):
        raise ValueError("Supply a nonempty vector of finite real coordinates")
    return list(map(float, a))


def finite(x):
    return float(x) if x is not None and np.isfinite(x) else None


def series(x, point, se, retained, *, axis, units, status=None, se_status=None):
    """Package one curve with separate point and uncertainty support.

    Supply coordinates, aligned estimates, optional deletion errors and a
    broadcastable retained count. Return a dictionary of lists with axis and
    units. Nonfinite estimates and errors become None. A missing error can mean no
    request, no support or an unsupported deletion. Preserve explicit family
    statuses.
    """
    values = list(map(finite, point))
    errors = list(map(finite, se)) if se is not None else [None] * len(values)
    counts = np.broadcast_to(retained, (len(values),)).tolist()
    if status is None:
        status = [
            "ok" if v is not None else "unavailable" if n else "no_support"
            for v, n in zip(values, counts, strict=True)
        ]
    if se_status is None:
        se_status = [
            "ok"
            if e is not None
            else "not_requested"
            if se is None
            else "unsupported_deletion"
            if n
            else "no_support"
            for e, n in zip(errors, counts, strict=True)
        ]
    return dict(
        x=list(map(float, x)),
        axis=axis,
        units=units,
        estimate=values,
        se=errors,
        retained=counts,
        status=list(status),
        se_status=list(se_status),
    )


def _array(x):
    if isinstance(x, np.ndarray):
        return [x.dtype.str, list(x.shape), b64encode(x.tobytes()).decode("ascii")]
    return x


def _observation(record):
    data = record.copy()
    for name, value in record.items():
        if isinstance(value, list):
            dtype, shape, encoded = value
            dt = np.dtype(dtype)
            if dt.kind not in "fciu" or dt.itemsize > 16:
                raise ValueError("Invalid checkpoint array type")
            data[name] = np.frombuffer(
                b64decode(encoded, validate=True), dtype=dt
            ).reshape(shape)
    return Observation(**data)


def _record(receipt):
    (row,) = receipt.observations
    return dict(
        elapsed=receipt.elapsed_ns,
        checksum=receipt.checksum,
        observation={
            f.name: _array(getattr(row, f.name))
            for f in fields(row)
            if f.name == "status" or getattr(row, f.name) is not None
        },
    )


def requirements(plan, spec, workers):
    count, statistic = spec["count"], spec["statistic"]
    costs = plans.capacity(plan, workers=workers, count=count)
    transient = count * (2 * plan.row_bytes + 4096) + len(encode(statistic)) + 4096
    if plan.experiment in ("widths", "resonances", "delays", *CHANNELS):
        transient += family(plan).checkpoint_bytes(plan, count, statistic)
    inference, publication = family(plan).capacity(plan, count, statistic)
    if "precision" in spec:
        from .precision import publication_bytes

        publication += 2 * publication_bytes(spec["precision"])
    required = (
        sum(costs[k] for k in ("workers", "receipts", "staging"))
        + 10 * transient
        + inference
        + 10 * publication
    )
    return required, transient, publication


def check_memory(plan, spec, workers, memory=None):
    required, transient, publication = requirements(plan, spec, workers)
    if required > (psutil.virtual_memory().available // 2 if memory is None else memory):
        raise MemoryError(
            "Grid workers, checkpoints and inference exceed half of available memory"
        )
    return transient, publication


class GridReduction:
    def __init__(self, spec, plan, *, memory=None):
        self.memory = memory
        self.work = identity(spec)
        self.spec = spec
        self.count = spec["count"]
        self.statistic = spec["statistic"]
        self.plan = plan
        if plan.experiment in ("widths", "resonances", "delays", *CHANNELS):
            self.check_memory(1)
        self.summary = None
        if plan.experiment == "spectra" and self.statistic["kind"] in (
            "histogram",
            "coefficients",
        ):
            self.summary = family(plan).SpectrumSummary(plan, self.statistic)
        elif plan.experiment == "delays":
            self.summary = family(plan).reducer(plan, self.statistic)
        elif plan.experiment in CHANNELS:
            self.summary = family(plan).ChannelSummary(plan, self.statistic)
        elif plan.experiment == "widths":
            self.summary = family(plan).WidthSummary(plan, self.statistic)
        elif plan.experiment == "resonances":
            self.summary = family(plan).PoleSummary(plan, self.statistic)
        self.waiting = {}
        self.receipts = []
        self.retries = []
        self.failures = []

    @property
    def completed(self):
        return len(self.receipts)

    def check_memory(self, workers):
        return check_memory(self.plan, self.spec, workers, self.memory)

    def check_capacity(self, workers, space, store):
        transient, publication = self.check_memory(workers)
        block = max(4096, space.work.stat().st_blksize)
        size = ((transient + block - 1) // block) * block
        prior = (space.work / "checkpoint.json").stat()
        growth = max(0, size - max(prior.st_size, prior.st_blocks * 512))
        space.check(space.work, size + growth, 1, preflight=True)
        if space.work.stat().st_dev == store.stat().st_dev:
            space.check(store, publication + growth, 1, preflight=True)
        else:
            space.check(store, publication, 1, preflight=True, reserved=growth)

    def validate(self, receipt):
        (i,) = receipt.indices
        if (
            receipt.attempt != self.work
            or receipt.worker != 0
            or receipt.plan_id != self.plan.id
            or receipt.environment != environment()
            or type(receipt.elapsed_ns) is not int
            or receipt.elapsed_ns < 0
            or type(i) is not int
            or not 1 <= i <= self.count
            or receipt.checksum != sampling._checksum(receipt)
        ):
            raise ValueError("Foreign grid contribution")
        rows = receipt.observations
        if self.plan.experiment == "delays" and self.projected:
            from .delay_adjustment import validate_pair

            validate_pair(self.plan, self.statistic, i, rows)
        else:
            (row,) = rows
            if i != row.index:
                raise ValueError("Wrong original draw index")
            sampling._validate_observation(self.plan, row)

    def accept(self, receipt):
        self.validate(receipt)
        (i,) = receipt.indices
        rows = receipt.observations
        row = rows[0]
        fingerprint = sampling._checksum(replace(receipt, elapsed_ns=0))
        if i <= self.completed:
            previous = self.receipts[i - 1]
            prior = (
                previous[0]
                if self.summary
                else sampling._checksum(replace(previous, elapsed_ns=0))
            )
            if fingerprint == prior:
                return
        if i != self.completed + 1:
            raise ValueError("Conflicting or out-of-order grid contribution")
        if not row.valid:
            self.failures.append([i, [row.reason]])
        if self.summary:
            self.summary.accept(*rows)
            receipt_id = [fingerprint, self._input(row)]
            if self.projected:
                receipt_id.append(
                    identity([i, *receipt_id, self.summary.projection(*rows)])
                )
            self.receipts.append(receipt_id)
        else:
            self.receipts.append(receipt)

    @property
    def projected(self):
        return self.summary is not None and getattr(self.summary, "second_pass", False)

    @staticmethod
    def _input(row):
        return identity(
            [
                row.index,
                row.key_digest,
                row.fingerprint,
                row.coefficient_fingerprint,
                row.frame_digest,
                row.frame_fingerprint,
            ]
        )

    def snapshot(self):
        if self.summary:
            return dict(
                work=self.work,
                retries=self.retries,
                receipts=self.receipts,
                summary=self.summary.snapshot(),
                failures=self.failures,
            )
        return dict(
            work=self.work,
            retries=self.retries,
            receipts=[_record(r) for r in self.receipts],
        )

    def restore(self, data):
        from .ensemble import _validate_retries

        if (
            type(data) is not dict
            or data.keys() != self.snapshot().keys()
            or data["work"] != self.work
            or type(data["receipts"]) is not list
            or len(data["receipts"]) > self.count
        ):
            raise ValueError("Invalid grid checkpoint")
        _validate_retries(data["retries"], len(data["receipts"]), self.count)
        self.retries = data["retries"]
        if self.summary:
            from .ensemble import _support

            self.receipts = data["receipts"]
            self.failures = data["failures"]
            if self.plan.experiment in ("widths", "resonances", "delays", *CHANNELS):
                family(self.plan).check_failures(self.completed, self.failures)
            else:
                _support(
                    self.completed, None, self.failures, channel_settings=0, spectra=True
                )
            if any(
                len(pair) != 2 + int(self.projected)
                or any(not re.fullmatch("[0-9a-f]{64}", h) for h in pair)
                for pair in self.receipts
            ):
                raise ValueError("Invalid projection identity")
            self.summary.restore(data["summary"], self.completed, self.failures)
            if self.projected:
                projected = self.summary.projections(self.completed, self.failures)
                for i, (key, sample) in enumerate(
                    zip(self.receipts, projected, strict=True), 1
                ):
                    if identity([i, *key[:2], sample]) != key[2]:
                        raise ValueError("Changed temporary projection")
            return
        for i, item in enumerate(data["receipts"], 1):
            row = _observation(item["observation"])
            self.accept(
                Receipt(
                    worker=0,
                    indices=(i,),
                    observations=(row,),
                    attempt=self.work,
                    plan_id=self.plan.id,
                    environment=environment(),
                    elapsed_ns=item["elapsed"],
                    checksum=item["checksum"],
                )
            )
        if encode(data) != encode(self.snapshot()):
            raise ValueError("Invalid grid checkpoint encoding")

    def second_pass(self, load):
        committed = identity(self.snapshot())
        self.receipts.clear()
        if self.summary:
            first = self.summary
            self.summary = type(first)(self.plan, self.statistic)
            if self.plan.experiment == "delays":
                self.summary.spacing = first.spacing
            del first
        self.failures = []
        saved = load()
        if committed != identity(saved):
            raise ValueError("Temporary inputs changed between measurement and inference")
        self.restore(saved)

    def estimates(self, store):
        if self.completed != self.count:
            raise ValueError("Incomplete ensemble grid")
        if self.summary:
            inputs = [receipt[1] for receipt in self.receipts]
            values, diagnostics = self.summary.estimates()
        else:
            run = Run(
                id=self.work,
                store=store,
                allocations=(
                    Allocation(self.plan, tuple(range(1, self.count + 1)), 1, self.work),
                ),
                receipts=tuple(self.receipts),
            )
            inputs = [self._input(row) for row in run.rows]
            values, diagnostics = family(self.plan).calculate(run, self.statistic)
        return values, dict(
            input_digest=identity(inputs),
            diagnostics=diagnostics,
            retained=self.count - len(self.failures),
        )


def restore_plan(metadata):
    return _allocation(
        dict(plan=metadata["plan"], indices=[], workers=1, attempt="")
    ).plan


def validate(record):
    from .ensemble import _validate_retries

    m, v = record["metadata"], record["values"]
    plan = restore_plan(m)
    n = m["count"]
    spec = specification(plan, n, m["statistic"], m["environment"])
    _validate_retries(m["retries"], n, n)
    failures = m["failures"]
    previous = 0
    for i, reasons in failures:
        if (
            type(i) is not int
            or not previous < i <= n
            or type(reasons) is not list
            or not reasons
            or any(type(s) is not str or not s or s == "ok" for s in reasons)
        ):
            raise ValueError("Invalid grid exclusions")
        previous = i
    if (
        set(record) != {"metadata", "values"}
        or set(m)
        != spec.keys()
        | {"retries", "input_digest", "retained", "diagnostics", "failures"}
        or encode({k: m[k] for k in spec}) != encode(spec)
        or set(m["environment"]) != dict(environment()).keys()
        or any(type(s) is not str for s in m["environment"].values())
        or not re.fullmatch("[0-9a-f]{64}", m["input_digest"])
        or type(m["retained"]) is not int
        or m["retained"] != n - len(failures)
        or type(v) is not dict
        or not v
    ):
        raise ValueError("Invalid grid record")
    for curve in v.values():
        vectors = {"x", "estimate", "se", "retained", "status", "se_status"}
        if (
            set(curve) != vectors | {"axis", "units"}
            or not curve["x"]
            or any(
                type(curve[k]) is not list or len(curve[k]) != len(curve["x"])
                for k in vectors
            )
            or any(type(x) is not float or not math.isfinite(x) for x in curve["x"])
            or any(type(c) is not int or not 0 <= c <= n for c in curve["retained"])
        ):
            raise ValueError("Inconsistent grid coordinates")
        for name, status in (("estimate", "status"), ("se", "se_status")):
            for value, reason in zip(curve[name], curve[status], strict=True):
                if (
                    type(reason) is not str
                    or not reason
                    or value is None
                    and reason == "ok"
                    or value is not None
                    and (
                        type(value) is not float
                        or not math.isfinite(value)
                        or name == "se"
                        and value < 0
                    )
                ):
                    raise ValueError("Invalid grid estimate or uncertainty")
    family(plan).validate(plan, m, v)


def compatible(parent, model):
    key = model.get("quantity")
    curve = parent.values.get(key)
    if (
        curve is None
        or model.get("parent_id") != parent.id
        or model.get("units") != curve["units"]
    ):
        raise ValueError("Mismatched grid quantity, units or parent")
    if model.get("law") != "fixed":
        experiment = parent.metadata["plan"]["experiment"]
        if experiment in ("widths", "resonances", "delays", *CHANNELS):
            plan = restore_plan(parent.metadata)
            family(plan).check_model(plan, parent.metadata, model)
        if experiment == "states" and (
            model.get("law") != "analytical"
            or key not in ("survival", "delta_survival")
            and not re.fullmatch("populations_[0-9]+", key)
        ):
            raise ValueError("Incompatible population benchmark")
        if experiment == "spectra" and (
            model.get("law") not in ("uniform", "paired_uniform", "bulk")
            or parent.metadata["statistic"]["kind"] != "power"
            or not re.fullmatch(
                "(stratum[0-9]+_)?(reference_)?(ordinary|connected|deficit)", key
            )
        ):
            raise ValueError("Incompatible spectral benchmark")
    if model.get("law") == "fixed":
        if (
            set(model) != {"quantity", "parent_id", "units", "law", "value", "source"}
            or not re.fullmatch(r"[\w .+/-]{1,128}", model["source"])
            or len(numbers(model["value"])) != len(curve["x"])
        ):
            raise ValueError("Supply an independent fixed grid reference")
    elif (
        set(model)
        != {"quantity", "parent_id", "units", "law", "value", "source", "status"}
        or experiment not in (*CHANNELS, "delays")
        and model.get("law")
        not in (
            "uniform",
            "paired_uniform",
            "bulk",
            "analytical",
            "finite_frame",
            "porter_thomas",
            "weak",
            "ideal",
            "moldauer",
            "universal_1",
            "universal_2",
            "ericson_1",
            "ericson_2",
            "weisskopf",
            "closed_density",
        )
        or type(model["source"]) is not str
        or len(model["value"]) != len(curve["x"])
        or len(model["status"]) != len(curve["x"])
        or any(
            type(status) is not str
            or not status
            or value is None
            and status == "ok"
            or value is not None
            and (type(value) is not float or not math.isfinite(value))
            for value, status in zip(model["value"], model["status"], strict=True)
        )
    ):
        raise ValueError("Inconsistent grid reference")


def prediction(parent, law, key):
    plan = restore_plan(parent.metadata)
    return family(plan).prediction(parent, plan, law, key)


def plot(result, predictions, axes, quantity):
    from .ensemble_store import predict

    key = next(iter(result.values)) if quantity is None else quantity
    if key not in result.values:
        raise ValueError("Select a saved grid quantity")
    c = result.values[key]
    x = c["x"]
    y = np.asarray(c["estimate"], float)
    se = np.asarray(c["se"], float)
    channel = result.metadata["plan"]["experiment"] in (*CHANNELS, "delays")
    unordered = (
        channel
        and any(a < b for a, b in zip(x, x[1:], strict=False))
        and any(a > b for a, b in zip(x, x[1:], strict=False))
    )
    curve_label = key
    if (
        result.metadata["plan"]["experiment"] == "delays"
        and result.metadata["statistic"]["observable"] == "adjusted"
        and "_T_" not in key
        and "_reference" not in key
    ):
        model = result.metadata["statistic"]["model"]
        curve_label = f"Transmission-adjusted time delay\n({model}) · {key}"
    artists = list(axes.plot(x, y, "." if unordered else ".-", label=curve_label))
    mask = np.isfinite(y) & np.isfinite(se)
    if mask.any():
        artists.append(
            axes.errorbar(
                np.asarray(x)[mask],
                y[mask],
                yerr=se[mask],
                fmt="none",
                label="±1 descriptive SE",
            )
        )
    for ref in predictions:
        if (
            not isinstance(ref, Comparison)
            or ref != predict(result, model=ref.model, reference=None)
            or ref.model["quantity"] != key
        ):
            raise ValueError("Mismatched grid prediction")
        label = ref.model["source"]
        if (
            channel
            and ref.model["law"] != "fixed"
            and result.metadata["plan"]["experiment"] != "delays"
        ):
            label = (
                ref.model["law"]
                .replace("self_consistent", "self-consistent")
                .replace("_", " ")
            )
        artists.extend(
            axes.plot(
                x, np.asarray(ref.value, float), "x" if unordered else "--", label=label
            )
        )
    axes.set_xlabel(c["axis"])
    axes.set_ylabel(f"{key} [{c['units']}]")
    axes.legend()
    return tuple(artists)


def export(result, destination):
    from .ensemble_store import load

    comparison = isinstance(result, Comparison)
    parent = load(result.parent_id, store=result.store) if comparison else result
    names = [result.model["quantity"]] if comparison else parent.values
    attempts = {}
    references = {}
    channel = parent.metadata["plan"]["experiment"] in (*CHANNELS, "delays")
    if channel:
        plan = restore_plan(parent.metadata)
        attempts, references = family(plan).export_counts(parent, plan)
    if parent.metadata["plan"]["experiment"] == "states":
        attempts = family(restore_plan(parent.metadata)).attempted(parent.metadata)
    with destination.open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "id",
                "parent",
                "quantity",
                "axis",
                "x",
                "units",
                "estimate",
                "descriptive_se",
                "status",
                "se_status",
                "retained",
                "count",
                "source",
                *(("reference_count", "reference_retained") if channel else ()),
            )
        )
        for name in names:
            c = parent.values[name]
            for i, x in enumerate(c["x"]):
                if comparison:
                    value = result.value[i]
                    fields = (
                        value,
                        None,
                        result.model["status"][i]
                        if "status" in result.model
                        else "ok"
                        if value is not None
                        else "unavailable",
                        None,
                        None,
                        None,
                        result.model["source"],
                    )
                else:
                    fields = (
                        c["estimate"][i],
                        c["se"][i],
                        c["status"][i],
                        c["se_status"][i],
                        c["retained"][i],
                        parent.metadata["diagnostics"][name.split("_", 1)[0][7:]][
                            "attempted"
                        ]
                        if name.startswith("stratum")
                        else attempts.get(name, parent.metadata["count"]),
                        None,
                    )
                if channel:
                    if not comparison and name in references:
                        count, retained = references[name]
                        fields += (count, retained[i])
                    else:
                        fields += (None, None)
                writer.writerow(
                    (result.id, parent.id, name, c["axis"], x, c["units"], *fields)
                )
