import csv
import json
import math
import os
import re
import stat
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


def encode(data):
    return json.dumps(
        data, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def identity(data):
    return sha256(encode(data)).hexdigest()


def directory(path):
    path = Path(path)
    if (
        path.is_symlink()
        or not path.is_dir()
        or path.resolve() == Path(path.resolve().anchor)
    ):
        raise ValueError("Supply an existing dedicated directory, without a symlink")
    if not path.stat().st_mode & 0o222 or not os.access(path, os.W_OK | os.X_OK):
        raise PermissionError("Directory is not writable")
    return path.resolve()


class CapacityError(OSError):
    pass


def available(path):
    try:
        stats = os.statvfs(path)
    except OSError:
        return None, None
    return (
        stats.f_bavail * stats.f_frsize if stats.f_blocks else None,
        stats.f_favail if stats.f_files else None,
    )


@dataclass
class Space:
    max_bytes: int | None = None
    max_inodes: int | None = None
    work: Path | None = None

    def check(self, directory, size, inodes=1, *, visible=None):
        block = max(4096, directory.stat().st_blksize)
        required = ((size + block - 1) // block * block, inodes)
        used = [0, 0]
        paths = [] if self.work is None else [self.work, *self.work.iterdir()]
        if visible is not None:
            paths.append(visible)
        seen = set()
        for item in paths:
            stats = item.lstat()
            key = stats.st_dev, stats.st_ino
            if key not in seen:
                seen.add(key)
                size = max(stats.st_size, stats.st_blocks * 512)
                if stat.S_ISDIR(stats.st_mode):
                    size = max(size, stats.st_blksize, 4096)
                used[0] += size
                used[1] += 1
        for name, need, free, limit, current in zip(
            ("bytes", "inodes"),
            required,
            available(directory),
            (self.max_bytes, self.max_inodes),
            used,
            strict=True,
        ):
            if free is None and limit is None:
                raise CapacityError(f"Unknown available {name}, specify max_{name}")
            if (free is not None and need > free) or (
                limit is not None and current + need > limit
            ):
                raise CapacityError(f"Insufficient {name} for staging and recovery")


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _present(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ValueError("Unsafe publication target")
    return True


def _stage(path, space):
    if space.work and space.work.stat().st_dev == path.parent.stat().st_dev:
        return space.work / ("." + path.name)
    return None


def _link(stage, path, payload):
    try:
        os.link(stage, path)
    except FileExistsError:
        if not _present(path) or path.read_bytes() != payload:
            raise ValueError("Conflicting publication") from None


def write(path, payload, space, *, replace):
    stage = None if replace else _stage(path, space)
    if stage and _present(stage):
        if stage.read_bytes() != payload:
            raise ValueError("Conflicting publication stage")
        space.check(path.parent, 0, 0)
        try:
            _link(stage, path, payload)
        finally:
            stage.unlink(missing_ok=True)
        _sync(path.parent)
        return
    space.check(path.parent, len(payload))
    with (
        stage.open("xb")
        if stage
        else NamedTemporaryFile(dir=path.parent, prefix=".ensemble-", delete=False)
    ) as stream:
        stage = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            if stage.read_bytes() != payload:
                raise OSError("Staging verification failed")
            if replace:
                os.replace(stage, path)
            else:
                _link(stage, path, payload)
        finally:
            stage.unlink(missing_ok=True)
    _sync(path.parent)


@dataclass(frozen=True)
class EnsembleResult:
    id: str
    store: Path
    metadata: dict
    values: dict
    publication_events: tuple = field(default=(), compare=False)


@dataclass(frozen=True)
class Comparison:
    id: str
    store: Path
    parent_id: str
    model: dict

    @property
    def value(self):
        return self.model["value"]


def _compatible(parent, model):
    selection = {"measurement_id", "units"}
    if parent.metadata.get("observable") == "survival":
        selection.update(("observable", "initial", "time", "time_unit"))
    elif parent.metadata.get("observable") == "delta_survival":
        selection.update(("observable", "initial", "times", "time_unit", "contrast"))
    elif parent.metadata.get("observable") == "sum_T":
        selection.update(("observable", "channels"))
    elif "channel" in parent.metadata:
        selection.update(("observable", "channel", "contrast"))
    else:
        selection.add("direction")
    if (
        set(model) != {"law", "source", "value"} | selection
        or model["law"] != "fixed"
        or type(model["value"]) not in (float, int)
        or not math.isfinite(model["value"])
        or not isinstance(model["source"], str)
        or not re.fullmatch(r"[\w .+/-]{1,128}", model["source"])
        or any(encode(model[k]) != encode(parent.metadata[k]) for k in selection)
    ):
        raise ValueError(
            "Supply a fixed reference for this measurement, selection and units"
        )


def load(key, *, store):
    if not re.fullmatch(r"(ensemble|comparison)-[0-9a-f]{64}", key):
        raise ValueError("Invalid ensemble identifier")
    root = Path(store).resolve()
    path = root / f"{key}.json"
    if not _present(path):
        raise ValueError("Missing ensemble object")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != key.split("-")[1]:
        raise ValueError("Damaged ensemble object")
    data = json.loads(payload)
    if encode(data) != payload:
        raise ValueError("Noncanonical ensemble object")
    if key.startswith("comparison-"):
        if set(data) != {"parent_id", "model"} or not data["parent_id"].startswith(
            "ensemble-"
        ):
            raise ValueError("Invalid comparison")
        _compatible(load(data["parent_id"], store=root), data["model"])
        return Comparison(key, root, **data)
    from .ensemble import validate_record

    validate_record(data)
    return EnsembleResult(key, root, **data)


def verify(result):
    if result != load(result.id, store=result.store):
        raise ValueError("Modified ensemble result")


class Unpublished(OSError):
    pass


def _publish(store, prefix, payload, space):
    key = prefix + "-" + sha256(payload).hexdigest()
    path = store / f"{key}.json"
    if _present(path):
        space.check(store, 0, 0, visible=path)
        _sync(store)
    else:
        try:
            write(path, payload, space, replace=False)
        except CapacityError:
            raise
        except OSError as error:
            if not _present(path):
                raise Unpublished(*error.args) from error
            raise
    result = load(key, store=store)
    if isinstance(result, EnsembleResult):
        if encode(dict(metadata=result.metadata, values=result.values)) != payload:
            raise ValueError("Conflicting publication")
        verify(result)
    stage = _stage(path, space)
    if stage and _present(stage) and stage.samefile(path):
        stage.unlink()
    return result


def predict(parent, *, model, reference):
    verify(parent)
    if reference is not None:
        raise ValueError("An estimated reference requires paired evidence and a new run")
    model = json.loads(encode(model))
    _compatible(parent, model)
    record = dict(parent_id=parent.id, model=model)
    return Comparison("comparison-" + identity(record), parent.store, **record)


def attach(parent, result):
    if not isinstance(result, Comparison) or result != predict(
        parent, model=result.model, reference=None
    ):
        raise ValueError("Incompatible ensemble comparison")
    record = dict(parent_id=parent.id, model=result.model)
    return _publish(parent.store, "comparison", encode(record), Space()).id


def plot(result, *, predictions, axes):
    verify(result)
    m, v = result.metadata, result.values
    paired = m["direction"] is not None
    quantity = "mean tr(Q)/C" if not paired else "ΔF" + "".join(map(str, m["direction"]))
    observable = m.get("observable")
    if observable == "survival":
        quantity = f"Survival (basis {m['initial']}, t={m['time']} {m['time_unit']})"
    elif observable == "delta_survival":
        left, right = ("AB"[i] for i in m["contrast"])
        quantity = f"Survival P(t{left}) − P(t{right}) (basis {m['initial']})"
        a, b = m["times"]
        axes.set_xlabel(f"tA = {a}, tB = {b}  [{m['time_unit']}]")
    elif observable is not None:
        scale = m["plan"]["multipliers"]
        if observable == "sum_T":
            energy = m["plan"]["energies"][0]
            quantity = f"TΣ (C={len(m['channels'])}, m={scale[0]}, E={energy})"
        elif observable == "T":
            energy = m["plan"]["energies"][0]
            quantity = f"T{m['channel']} (m={scale[0]}, E={energy})"
        else:
            a, b = m["contrast"]
            quantity = f"ΔT{m['channel']} ({scale[a]:g} − {scale[b]:g})"
    axes.set_ylabel(f"{quantity} [{m['units']}]")
    axes.set_xticks([0], [f"{m['retained']} of {m['count']} Hamiltonians"])
    offset = 0
    if (
        observable in ("T", "sum_T")
        and v["estimate"] is not None
        and v["plugin"] is not None
    ):
        offset = 0.2
        axes.set_xlim(-0.5, 0.5)
    artists = []
    if v["estimate"] is not None:
        error = " ± 1 descriptive SE" if v["se"] is not None else " (SE unavailable)"
        name = "group-corrected" if paired else "mean"
        if observable in ("T", "sum_T", "delta_T"):
            name = "distinct Hamiltonians"
        artists.append(
            axes.errorbar(
                [-offset], [v["estimate"]], yerr=v["se"], fmt="o", label=name + error
            )
        )
    if v.get("plugin") is not None:
        if "plugin_se" in v:
            error = (
                " ± 1 descriptive SE"
                if v["plugin_se"] is not None
                else " (SE unavailable)"
            )
            artists.append(
                axes.errorbar(
                    [offset],
                    [v["plugin"]],
                    yerr=v["plugin_se"],
                    fmt="x",
                    label="plug-in" + error,
                )
            )
        else:
            artists.extend(axes.plot([0], [v["plugin"]], "x", label="plug-in"))
    if m["status"] != "ok":
        title = m["status"].replace("_", " ")
        if observable == "survival" and v["estimate"] is None:
            reason = ", ".join(x.replace("_", " ") for x in m["unresolved"]) or title
            title = f"Mean unavailable · {reason}"
        if observable == "delta_survival" and v["estimate"] is None:
            issues = [
                "t"
                + "AB"[item["position"]]
                + " "
                + ", ".join(reason.replace("_", " ") for reason in item["reasons"])
                for item in m["unresolved"]
            ]
            title = "Change unavailable · " + ("\n".join(issues) or title)
        if "outside_sum_range" in m and m["status"] != "outside_sum_range":
            title += " · outside sum range"
        axes.set_title(title)
    for prediction in predictions:
        if not isinstance(prediction, Comparison) or prediction != predict(
            result, model=prediction.model, reference=None
        ):
            raise ValueError("Incompatible prediction")
        artists.append(
            axes.axhline(
                prediction.value, label=prediction.model["source"], linestyle="--"
            )
        )
    if artists:
        if observable in ("T", "sum_T", "delta_survival"):
            axes.margins(y=0.3)
        axes.legend()
    return tuple(artists)


def export(result, *, selection, destination):
    if selection != "values_and_errors":
        raise ValueError(
            "Only ensemble values_and_errors are retained. Other measurements require a new run"
        )
    verify(result)
    plan = None
    if isinstance(result, Comparison):
        row = dict(id=result.id, parent_id=result.parent_id, **result.model)
        if row.get("observable") in ("T", "sum_T"):
            plan = load(result.parent_id, store=result.store).metadata["plan"]
    else:
        row = dict(id=result.id, **result.values)
        for field in (
            "units",
            "uncertainty",
            "method",
            "direction",
            "count",
            "retained",
            "groups",
            "status",
        ):
            row[field] = result.metadata[field]
        if result.metadata.get("observable") in ("survival", "delta_survival"):
            single = result.metadata["observable"] == "survival"
            for field in (
                "observable",
                "initial",
                "time" if single else "times",
                "time_unit",
                "measurement_id",
                *(
                    ("coordinate",)
                    if single
                    else ("contrast", "coordinates", "diagnostics")
                ),
                "failures",
                "unresolved",
            ):
                row[field] = result.metadata[field]
        elif "observable" in result.metadata:
            if "outside_sum_range" in result.metadata:
                row["outside_sum_range"] = result.metadata["outside_sum_range"]
            selection_fields = (
                ("channels",)
                if result.metadata["observable"] == "sum_T"
                else ("channel", "contrast")
            )
            for field in (
                "observable",
                *selection_fields,
                "setting_retained",
                "failures",
                "measurement_id",
            ):
                row[field] = result.metadata[field]
            plan = result.metadata["plan"]
    if plan is not None:
        row["multipliers"] = plan["multipliers"]
        row["energy"] = plan["energies"][0]
        if row["observable"] in ("T", "sum_T"):
            row["energy_unit"] = plan["sequence"]["generation"]["energy_unit"]
    with Path(destination).open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
