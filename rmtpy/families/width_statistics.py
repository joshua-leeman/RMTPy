from collections import Counter
from fractions import Fraction
from math import fsum

import numpy as np
import psutil

from ..draws import unsigned
from ..records import WidthResult
from ..theory import widths


def _edges(edges):
    edges = np.asarray(edges)
    if edges.dtype.kind not in "fiu" or edges.ndim != 1 or edges.size < 2 or edges[0] < 0:
        raise ValueError("Require finite nonnegative width edges")
    edges = edges.astype(float)
    if not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
        raise ValueError("Width edges must increase strictly")
    return edges


def _selection(plan, *, state, channel, strength=0):
    state = unsigned(state, bits=64, name="state")
    strength = unsigned(strength, bits=64, name="strength")
    if state not in plan.states or strength >= len(plan.multipliers):
        raise ValueError("State or strength index absent from measurement")
    if channel == "total":
        if not plan.totals:
            raise ValueError("Total widths require all physical channels")
        label = "total"
    else:
        channel = unsigned(channel, bits=64, name="channel")
        if channel not in plan.channels:
            raise ValueError("Physical channel absent from measurement")
        label = plan.contacts.labels[channel]
    return dict(
        state=state,
        channel=channel,
        label=label,
        strength=strength,
        multiplier=plan.multipliers[strength],
    )


def _series(run, selection):
    level = run.plan.states.index(selection["state"])
    channel = selection["channel"]
    strength = selection["strength"]
    if channel == "total":
        return np.array(
            [
                row.intensity[strength, level].sum(dtype=float)
                for row in run.rows
                if row.valid
            ]
        )
    c = run.plan.channels.index(channel)
    return np.array(
        [row.intensity[strength, level, c] for row in run.rows if row.valid], dtype=float
    )


def _centered_norm(samples):
    exponent = np.frexp(np.max(np.abs(samples), axis=0))[1]
    with np.errstate(under="ignore"):
        shifted = np.ldexp(samples, -exponent)
        shifted -= shifted[0]
        shifted -= shifted.mean(axis=0)
        return np.sqrt(np.sum(shifted**2, axis=0)), exponent


def _restore_scale(value, exponent):
    value = np.asarray(value)
    with np.errstate(under="ignore", over="ignore"):
        restored = np.ldexp(value, exponent)
    lost = ~np.isfinite(restored) | ((value != 0) & (restored == 0))
    return np.where(lost, np.nan, restored)


def _average(terms, n):
    try:
        total = fsum(terms)
    except OverflowError:
        total = sum(map(Fraction, terms))
    average = float(total / n)
    return np.nan if total and not average else average


def _paired_deviations(x, y):
    difference = x - y
    if difference.min() < 0 < difference.max():
        return difference
    remainder = np.where(x >= y, (x - difference) - y, x - (difference + y))
    return (difference - difference[0]) + (remainder - remainder[0])


def _summary(samples, paired=None):
    n = len(samples)
    missing = np.array([np.nan])
    if not n:
        return missing, missing, missing
    terms = samples if paired is None else np.concatenate((samples, -paired))
    average = _average(terms, n)
    if n == 1:
        return np.array([average]), missing, missing
    differences = samples if paired is None else _paired_deviations(samples, paired)
    norm, exponent = _centered_norm(differences)
    spread = norm / np.sqrt(n - 1)
    errors = _restore_scale([spread, spread / np.sqrt(n)], exponent)
    return np.array([average]), errors[:1], errors[1:]


def _deleted_means(samples):
    n = len(samples)
    shift = n.bit_length() if samples.max() > np.finfo(float).max / n else 0
    with np.errstate(under="ignore"):
        values = np.ldexp(samples, -shift) if shift else samples
        before = np.r_[0.0, np.cumsum(values[:-1])]
        after = np.r_[np.cumsum(values[:0:-1])[::-1], 0.0]
        averages = (before + after) / (n - 1)
    if shift:
        averages = _restore_scale(averages, shift)
        largest = np.argmax(samples)
        averages[largest] = _average(np.delete(samples, largest), n - 1)
    return averages


def _density(counts, n, edges):
    with np.errstate(over="ignore", under="ignore"):
        density = counts / n / np.diff(edges)
    lost = ~np.isfinite(density) | ((counts != 0) & (density == 0))
    return np.where(lost, np.nan, density)


def _boundaries(edges, scales):
    with np.errstate(over="ignore", under="ignore"):
        boundaries = scales[..., None] * edges
    return np.where(
        (edges > 0) & (boundaries == 0), np.finfo(float).smallest_subnormal, boundaries
    )


def _deleted_counts(samples, edges, scales):
    boundaries = _boundaries(edges, scales)
    lower = np.searchsorted(np.sort(samples), boundaries, side="left")
    lower -= samples[:, None] < boundaries
    return np.diff(lower)


def _jackknife(deletions, shape):
    if deletions is None:
        return np.full(shape, np.nan)
    n = len(deletions)
    norm, exponent = _centered_norm(deletions)
    return _restore_scale(np.sqrt((n - 1) / n) * norm, exponent)


def _density_error(deleted_counts, edges):
    shape = (len(edges) - 1,)
    if deleted_counts is None:
        return np.full(shape, np.nan)
    count_error = _jackknife(deleted_counts, shape)
    return _density(count_error, len(deleted_counts) - 1, edges)


def _distribution(samples, edges, scale):
    n = samples.size
    mean, spread, se = _summary(samples)
    estimated = scale == "mean"
    if estimated:
        divisor = float(mean[0]) if np.isfinite(mean[0]) else None
    else:
        divisor = 1.0 if scale == "raw" else scale
    if not n:
        reason = "no_valid_draws"
    elif divisor is None:
        reason = "unrepresentable_mean"
    else:
        reason = "zero_mean" if divisor == 0 else "ok"
    bins = len(edges) - 1
    counts = np.zeros(bins, dtype=np.int64)
    density = np.full(bins, np.nan)
    below = above = 0
    scales = deleted = None
    error = reason
    if reason == "ok":
        cumulative = np.searchsorted(
            np.sort(samples), _boundaries(edges, np.asarray(divisor)), side="left"
        )
        below, above = int(cumulative[0]), int(n - cumulative[-1])
        counts = np.diff(cumulative)
        density = _density(counts, n, edges)
        if n < 2:
            error = "insufficient_draws"
        else:
            scales = _deleted_means(samples) if estimated else np.full(n, divisor)
            if not np.all(np.isfinite(scales) & (scales > 0)):
                error = (
                    "zero_deleted_mean"
                    if np.count_nonzero(samples) == 1
                    else "unrepresentable_deleted_mean"
                )
                scales = None
            else:
                deleted = _deleted_counts(samples, edges, scales)
    mass = int(counts.sum())
    details = dict(
        divisor=divisor,
        zeros=int((samples == 0).sum()),
        below=below,
        above=above,
        binned=mass,
        visible_mass=mass / n if reason == "ok" else None,
        reason=reason,
        error_reason=error,
    )
    values = dict(
        mean=mean,
        mean_spread=spread,
        mean_se=se,
        counts=counts,
        density=density,
        density_se=_density_error(deleted, edges),
        scale_se=se if estimated else np.zeros(1),
    )
    return details, values, scales, deleted


def _histogram(run, *, edges, state, channel, strength=0, scale="mean"):
    if run.plan.experiment != "widths":
        raise ValueError("Missing width observations")
    edges = _edges(edges)
    work_bytes = 16 * np.dtype(float).itemsize * len(edges) * (len(run.membership) + 1)
    if work_bytes > psutil.virtual_memory().available:
        raise MemoryError("Whole-draw width deletions exceed available memory")
    if scale not in ("mean", "raw"):
        if type(scale) not in (int, float) or not 0 < scale < np.inf:
            raise ValueError("Choose raw, mean or a fixed positive width scale")
        scale = float(scale)
    selection = _selection(run.plan, state=state, channel=channel, strength=strength)
    samples = _series(run, selection)
    details, values, scales, deleted = _distribution(samples, edges, scale)
    details.update(
        selection=selection,
        scale=scale,
        bins="left inclusive, right exclusive",
        denominator="all valid draws",
        invalid_by_reason=dict(Counter(row.reason for row in run.rows if not row.valid)),
    )
    result = dict(
        parent_id=run.id,
        membership=run.membership,
        generation=run.plan.generation,
        retained=len(samples),
        edges=edges,
        unit="E" if scale == "raw" else "1",
        details=details,
        values=values,
    )
    return result, samples, scales, deleted


def estimate(run, *, statistic, uncertainty):
    if uncertainty != "delete_draw" or statistic.get("kind") != "widths":
        raise ValueError("Use widths with whole-draw deletion")
    settings = dict(statistic)
    settings.pop("kind")
    contrast = settings.pop("contrast", None)
    result, samples, _, deleted = _histogram(run, **settings)
    if contrast is not None:
        target = _selection(run.plan, **contrast)
        paired = _series(run, target)
        details, values, _, other = _distribution(
            paired, result["edges"], result["details"]["scale"]
        )
        result["details"]["contrast"] = dict(selection=target, **details)
        primary = result["values"]
        (
            primary["contrast_mean"],
            primary["contrast_mean_spread"],
            primary["contrast_mean_se"],
        ) = _summary(samples, paired)
        if details["reason"] == result["details"]["reason"] == "ok":
            primary["contrast_density"] = _density(
                primary["counts"] - values["counts"], len(samples), result["edges"]
            )
        else:
            primary["contrast_density"] = np.full_like(primary["density"], np.nan)
        diff = None if deleted is None or other is None else deleted - other
        primary["contrast_density_se"] = _density_error(diff, result["edges"])
    return WidthResult(**result, kind="estimate", method="widths")


def predict(run, *, model, reference):
    if reference is not None:
        raise ValueError("A width prediction uses its own physical contacts")
    settings = dict(model)
    law = settings.pop("law")
    result, _, scales, deleted = _histogram(run, **settings)
    details, edges = result["details"], result["edges"]
    selection = details["selection"]
    theory = widths.parameters(
        run.plan, channel=selection["channel"], strength=selection["strength"], law=law
    )
    details["theory"] = theory
    estimate = result["values"]
    prediction = np.full(len(edges) - 1, np.nan)
    replicas = residuals = None
    fixed = details["scale"] != "mean"
    if theory["reason"] == "ok" and (fixed or details["reason"] == "ok"):
        prediction = widths.density(edges, details["divisor"], theory)
        if scales is not None:
            replicas = (
                prediction[None, :] if fixed else widths.density(edges, scales, theory)
            )
            residuals = _density(deleted, len(deleted) - 1, edges) - replicas
    prediction_error = _jackknife(replicas, prediction.shape)
    if fixed and theory["reason"] == "ok":
        prediction_error.fill(0)
    result["values"] = dict(
        density=prediction,
        density_se=prediction_error,
        difference=estimate["density"] - prediction,
        difference_se=_jackknife(residuals, prediction.shape),
        scale_se=estimate["scale_se"],
    )
    return WidthResult(**result, kind="prediction", method=law)


def check_selection(run, result):
    if run.plan.experiment != "widths":
        raise ValueError("Missing width parent")
    for entry in [result.details] + (
        [result.details["contrast"]] if "contrast" in result.details else []
    ):
        selection = entry["selection"]
        if selection != _selection(
            run.plan, **{k: selection[k] for k in ("state", "channel", "strength")}
        ):
            raise ValueError("Changed physical selection")
    if result.details["invalid_by_reason"] != dict(
        Counter(row.reason for row in run.rows if not row.valid)
    ):
        raise ValueError("Changed failure coverage")


def validate(result):
    edges = _edges(result.edges)
    details = result.details
    values = result.values
    if (
        result.coordinate != "width"
        or result.time_unit != "none"
        or result.reference_ids
        or result.excluded
        or result.unit != ("E" if details["scale"] == "raw" else "1")
        or result.edges.dtype != np.float64
        or not 0 <= result.retained <= result.attempted
        or sum(details["invalid_by_reason"].values()) != result.failed
    ):
        raise ValueError("Inconsistent width units or membership")
    bins = {"density", "density_se"}
    scalars = {"scale_se"}
    if result.kind == "estimate" and result.method == "widths":
        bins.add("counts")
        scalars.update(("mean", "mean_se", "mean_spread"))
        if "contrast" in details:
            bins.update(("contrast_density", "contrast_density_se"))
            scalars.update(("contrast_mean", "contrast_mean_se", "contrast_mean_spread"))
    elif result.kind == "prediction" and result.method in (
        "finite_frame",
        "porter_thomas",
    ):
        bins.update(("difference", "difference_se"))
    else:
        raise ValueError("Unknown width statistic")
    if set(values) != bins | scalars:
        raise ValueError("Unexpected width fields")
    for name, array in values.items():
        if (
            array.dtype != (np.int64 if name == "counts" else np.float64)
            or array.shape != ((len(edges) - 1,) if name in bins else (1,))
            or np.isinf(array).any()
            or (
                (
                    name.endswith(("_se", "_spread"))
                    or name in ("counts", "mean", "density")
                )
                and (array < 0).any()
            )
        ):
            raise ValueError(f"Invalid {name} representation")
    if details["reason"] == "ok":
        if (
            not result.retained
            or details["below"] + details["above"] + details["binned"] != result.retained
            or details["visible_mass"] != details["binned"] / result.retained
        ):
            raise ValueError("Inconsistent width coverage")
        if "counts" in values and (
            values["counts"].sum() != details["binned"]
            or not np.array_equal(
                values["density"],
                _density(values["counts"], result.retained, edges),
                equal_nan=True,
            )
        ):
            raise ValueError("Inconsistent width mass")
