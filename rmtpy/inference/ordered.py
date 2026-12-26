from fractions import Fraction
from math import nan, tau

import numpy as np

from . import grouped
from .connected import _ratio, centered
from .transmission import deficit_numerator


def _independent(run, reference, enhancement):
    if reference is None:
        return False
    a, b = run.plan, reference.plan
    if (
        a.generation != b.generation
        or a.contact_record != b.contact_record
        or a.center != b.center
        or a.loss != b.loss
        or a.binding["shift"] != b.binding["shift"]
        or (
            not enhancement
            and (
                a.units != b.units
                or a.gaps != b.gaps
                or a.binding["energies"] != b.binding["energies"]
            )
        )
    ):
        raise ValueError("Incompatible ordered reference")
    if not set(run.membership).intersection(reference.membership):
        return True
    if run.membership != reference.membership or any(
        (x.fingerprint, x.frame_fingerprint, x.coefficient_fingerprint)
        != (y.fingerprint, y.frame_fingerprint, y.coefficient_fingerprint)
        for x, y in zip(run.rows, reference.rows, strict=True)
    ):
        raise ValueError("Require matched draw identities or disjoint samples")
    return False


def _position(plan, slot):
    try:
        return plan.slots.index(slot)
    except ValueError:
        raise ValueError(f"Unmeasured ordered amplitude {slot}") from None


def _tile(plan, amplitudes, m, k, channels, reverse):
    if len(channels) == 2:
        a, b = channels
        if 0.0 not in plan.gaps:
            raise ValueError("Enhancement requires a measured zero gap")
        center = amplitudes[:, m, plan.gaps.index(0.0), 0]
        return tuple(
            center[:, _position(plan, slot)] for slot in ((a, a), (b, b), (a, b))
        )
    a, b, c, f = channels
    first, second = (1, 0) if reverse else (0, 1)
    x = amplitudes[:, m, k, first, _position(plan, (a, b))]
    y = amplitudes[:, m, k, second, _position(plan, (c, f))]
    return x, y


def _contrast(statistics, groups, arms, independent, conditional, enhancement):
    (left, first), (right, second) = arms
    if not independent:
        mask = np.isfinite((*left, *right)).all(axis=0)
        if not np.array_equal(first[0]["labels"] >= 0, mask):
            first = statistics(*(np.where(mask, x, nan) for x in left), groups=groups)
        if not np.array_equal(second[0]["labels"] >= 0, mask):
            second = statistics(*(np.where(mask, x, nan) for x in right), groups=groups)
    return grouped.difference(
        first,
        second,
        independent=independent,
        conditional=conditional,
        enhancement=enhancement,
    )


def _moments(a, b):
    return a, b, a * a + b * b


def _central_amplitude(n, scales, moments):
    a, b, square = moments
    d = scales[0]
    variance = centered(n, square, 0, a, b, a, b)[0]
    series = [
        complex(_ratio(a, n * d), _ratio(b, n * d)),
        _ratio(variance, n * (n - 1) * d * d),
    ]
    for correction in (1, 0):
        count = n * (n - correction)
        numerator = deficit_numerator(count, d * d, a, b, square, correction)
        series.append(grouped.ratio(numerator, count * d * d))
    return series


def _center(plan, amplitudes, groups, values, axes, units, ratios):
    if 0.0 not in plan.gaps:
        return
    slots = plan.slots
    channels = plan.contacts.channels
    nm = len(plan.multipliers)
    S = amplitudes[:, :, plan.gaps.index(0.0), 0, :]
    mean = np.empty((nm, len(slots)), complex)
    variance = np.empty_like(mean.real)
    retained = np.zeros_like(mean.real, dtype=int)
    diagonal = np.empty((groups + 1, nm, channels, 2), dtype=object)
    sizes = np.empty((groups, nm), int)
    labels = np.empty(S.shape[:2], int)
    complete = all((i, i) in slots for i in range(channels))
    for m in range(nm):
        entries = S[:, m]
        if complete:
            common = grouped.support(
                *(entries[:, slots.index((i, i))] for i in range(channels)), groups=groups
            )
            labels[:, m] = common["labels"]
            sizes[:, m] = common["sizes"]
        for j, (a, b) in enumerate(slots):
            data = grouped.support(entries[:, j], groups=groups)
            retained[m, j] = data["retained"]
            moments = grouped.reductions(
                data["labels"], data["sizes"], _moments, entries[:, j]
            )
            mean[m, j], variance[m, j], *full = _central_amplitude(*next(moments))
            if a == b and complete:
                if not np.array_equal(labels[:, m], data["labels"]):
                    moments = grouped.reductions(
                        labels[:, m], sizes[:, m], _moments, entries[:, j]
                    )
                    full = _central_amplitude(*next(moments))[2:]
                diagonal[0, m, a] = full
                diagonal[1:, m, a] = [_central_amplitude(*row)[2:] for row in moments]

    def add(key, data, *dims, unit="1"):
        values[key] = data
        axes[key] = list(dims)
        units[key] = unit

    add("variance", variance, "multiplier", "slot")
    add("mean", mean, "multiplier", "slot")
    add("center_retained", retained, "multiplier", "slot", unit="draws")
    if not complete:
        return
    add("T_labels", labels, "draw", "multiplier")
    add("T_sizes", sizes, "group", "multiplier", unit="draws")
    for j, suffix in enumerate(("", "_plugin")):
        entries = diagonal[..., j]
        totals = np.empty(entries.shape[:2], dtype=object)
        for idx in np.ndindex(totals.shape):
            row = entries[idx]
            totals[idx] = sum(row) if None not in row else None
        scales = dict(sum_T=1, mean_T=Fraction(1, channels))
        if (spacing := plan.binding["spacing"]) is not None:
            scales["width"] = Fraction(spacing) / Fraction(tau)
        for field in ("T", *scales):
            key = field + suffix
            dims = ["multiplier"] + (["channel"] if field == "T" else [])
            series = entries if field == "T" else totals
            points = np.empty(series.shape[1:])
            error = np.empty_like(points)
            pseudo = np.empty(series[1:].shape)
            deviations = np.empty_like(pseudo)
            if field == "mean_T" and ratios:
                joint = np.full(values["F"].shape, nan)
            for idx in np.ndindex(points.shape):
                m = idx[0]
                data = series[(slice(None), *idx)]
                if field != "T":
                    data = [v * scales[field] if v is not None else None for v in data]
                summary = grouped.DeleteGroups(data[0], data[1:], sizes[:, m])
                points[idx] = grouped.number(summary.full)
                error[idx] = summary.se
                pseudo[(slice(None), *idx)] = list(map(grouped.number, summary.pseudo))
                deviations[(slice(None), *idx)] = summary.deviations
                if field == "mean_T" and ratios:
                    for i in range(joint.shape[1]):
                        if np.array_equal(labels[:, m], values["labels"][:, m, i]):
                            joint[m, i] = grouped.number(summary.covariance(ratios[m, i]))
            unit = "E" if field == "width" else "1"
            add(key, points, *dims, unit=unit)
            add(key + "_se", error, *dims, unit=unit)
            add(key + "_pseudovalues", pseudo, "group", *dims, unit=unit)
            add(key + "_deviations", deviations, "group", *dims, unit=unit)
            if field == "mean_T" and ratios:
                add(key + "_covariance", joint, "multiplier", "direction")


def estimate(
    run, *, kind, statistics, selection, groups, reverse, contrast, reference, conditional
):
    from ..families.transmission import probe_counts
    from ..records import Run, SweepResult

    plan = run.plan
    enhancement = kind == "enhancement"
    selection = tuple(tuple(pair) for pair in selection)
    channels = plan.contacts.channels
    if (
        not selection
        or len(set(selection)) != len(selection)
        or any(
            len(pair) != (2 if enhancement else 4)
            or any(type(i) is not int or not 0 <= i < channels for i in pair)
            or (enhancement and pair[0] == pair[1])
            for pair in selection
        )
    ):
        raise ValueError("Specify distinct ordered directions or correlation pairs")
    if type(conditional) is not bool or (
        contrast is None and (reference is not None or conditional)
    ):
        raise ValueError("Specify a contrast for the reference treatment")
    source = reference if reference is not None else run
    independent = _independent(run, reference, enhancement)
    if contrast is not None:
        contrast = tuple(contrast)
        if len(contrast) != 2 or any(
            type(i) is not int or not 0 <= i < len(r.plan.multipliers)
            for i, r in zip(contrast, (run, source), strict=True)
        ):
            raise ValueError("Specify two multiplier positions for a contrast")

    amplitudes = run.amplitudes
    second = amplitudes if source is run else source.amplitudes
    nm = len(plan.multipliers)
    shape = (nm, len(selection)) if enhancement else (nm, len(plan.gaps), len(selection))
    dims = ["multiplier", "direction"] if enhancement else ["multiplier", "gap", "pair"]
    values, axes, units = {}, {}, {}
    retained = np.zeros(len(amplitudes), bool)

    def write(data, index):
        offset = len(shape) - len(index)
        for key, value in data.items():
            array = np.asarray(value)
            if key not in values:
                values[key] = np.empty((*array.shape, *shape[offset:]), dtype=array.dtype)
                leading = []
                if array.ndim:
                    leading = (
                        ["reference_draw" if key == "reference_labels" else "draw"]
                        if key.endswith("labels")
                        else ["group"]
                    )
                axes[key] = leading + dims[offset:]
                units[key] = "draws" if key.endswith(("sizes", "retained")) else "1"
            values[key][(..., *index)] = value

    ratios = {}
    for slot in np.ndindex(shape[1:]):
        i = slot[-1]
        k = 0 if enhancement else slot[0]
        arms = {}
        for m in range(nm):
            left = _tile(plan, amplitudes, m, k, selection[i], reverse)
            result, summaries = statistics(*left, groups=groups)
            write(result, (m, *slot))
            retained |= result["labels"] >= 0
            if enhancement:
                ratios[m, i] = summaries[0]
            if contrast is not None and m in contrast:
                arms[m] = left, (result, summaries)
        if contrast is not None:
            a, b = contrast
            if source is run:
                other = arms[b]
            else:
                right = _tile(source.plan, second, b, k, selection[i], reverse)
                other = right, statistics(*right, groups=groups)
            write(
                _contrast(
                    statistics,
                    groups,
                    (arms[a], other),
                    independent,
                    conditional,
                    enhancement,
                ),
                slot,
            )
    _center(plan, amplitudes, groups, values, axes, units, ratios)
    values["groups"] = np.arange(len(amplitudes)) % groups
    axes["groups"] = ["draw"]
    units["groups"] = "1"
    details = dict(
        measurement_id=plan.measurement_id,
        probe_counts=probe_counts(run) if isinstance(run, Run) else {},
        axes=axes,
        units=units,
        channels=channels,
        effective=plan.contacts.norms.tolist(),
        spacing=plan.binding["spacing"],
        labels=plan.contacts.labels,
        center=plan.center,
        loss=plan.loss,
        gap_unit=plan.units,
        gaps=plan.gaps,
        slots=plan.slots,
        multipliers=plan.multipliers,
        pairs=() if enhancement else selection,
        directions=selection if enhancement else (),
        reverse=reverse,
        groups=groups,
        contrast=contrast,
        conditional=conditional,
        reference_attempted=len(second),
        contrast_multipliers=None
        if contrast is None
        else (plan.multipliers[contrast[0]], source.plan.multipliers[contrast[1]]),
        reference_multipliers=source.plan.multipliers,
        pairing="independent" if independent else "matched",
        support="Cyclic on sorted jointly finite draws per point or paired contrast. -1 excludes a row.",
        excluded_count=int((run.valid & ~retained).sum()),
        uncertainty="Grouped deletions. F and plugin share the approximate leading SE. sd is observation spread.",
        estimators=["grouped jackknife (approximate)", "plugin"]
        if enhancement
        else ["distinct indices", "plugin"],
    )
    return SweepResult(
        parent_id=run.id,
        membership=run.membership,
        generation=plan.generation,
        reference_ids=() if reference is None else (reference.id,),
        retained=int(retained.sum()),
        times=np.asarray(plan.multipliers if enhancement else plan.gaps, dtype=float),
        kind=kind,
        method=kind,
        details=details,
        values=values,
        time_unit="1" if enhancement or plan.units != "energy" else "E",
    )


def point_status(result, name):
    data = result.values
    values = data[name]
    missing = ~np.isfinite(values)
    status = np.where(missing, "numerical_failure", "ok").astype(object)
    if name == "F":
        status[values < 0] = "negative_correction"
    if name in ("T", "T_plugin", "mean_T", "mean_T_plugin"):
        status[(values > 1) | (values < 0)] = "outside_unit_interval"
    if not missing.any():
        return status
    axes = result.details["axes"][name]
    if "slot" in axes:
        n = data["center_retained"]
    elif "direction" in axes or "pair" in axes:
        if name.startswith("difference"):
            n = np.minimum(data["difference_retained"], data["reference_retained"])
        else:
            n = data["retained"]
    else:
        n = data["T_sizes"].sum(axis=0)
        if "channel" in axes:
            n = n[:, None]
    minimum = 2
    if name in (
        "mean",
        "mean_x",
        "mean_y",
        "T_plugin",
        "sum_T_plugin",
        "mean_T_plugin",
        "width_plugin",
        "normal_plugin",
        "anomalous_plugin",
    ):
        minimum = 1
    if name in ("two", "four", "residual_bias") or (
        name.startswith(("residual", "gaussian")) and "plugin" not in name
    ):
        minimum = 4
    if "group" in axes:
        key = (
            "difference_sizes"
            if name.startswith("difference")
            else "sizes"
            if "direction" in axes or "pair" in axes
            else "T_sizes"
        )
        sizes = data[key]
        if "channel" in axes:
            sizes = sizes[..., None]
        status[missing & (sizes == 0)] = "empty_group"
        status[missing & (sizes > 0) & (n - sizes < minimum)] = "insufficient_deletion"
    if name.endswith(("_se", "_covariance")) or name in ("F", "se", "bias"):
        status[missing] = "unavailable_deletions"
    if name in ("difference", "difference_plugin"):
        status[missing] = "unrepresentable_change"
    if name in ("bias", "residual_bias"):
        status[missing & (n >= 3)] = "unrepresentable_bias"
    if name.endswith(("_se", "_covariance")) and "direction" not in axes:
        groups = result.details["groups"]
        smallest = n - (n + groups - 1) // groups
        reason = (
            "unrepresentable_error"
            if name.endswith("_se")
            else "unrepresentable_covariance"
        )
        status[missing & (n >= 3) & (smallest >= minimum)] = reason
    if result.kind == "enhancement" and name in (
        "difference",
        "difference_se",
        "difference_plugin",
    ):
        if name != "difference_plugin":
            status[missing & ~data["difference_available"]] = "unavailable_deletions"
        status[missing & data["difference_available"]] = (
            "unrepresentable_error"
            if name == "difference_se"
            else "unrepresentable_change"
        )
        status[missing & data["difference_zero_denominator"]] = "zero_denominator"
    if result.kind == "enhancement" and name in (
        "plugin",
        "F",
        "bias",
        "se",
        "deleted",
        "pseudovalues",
        "deviations",
    ):
        denom = data["denominator"]
        if "group" in axes:
            status[missing & (data["deleted_denominator"] == 0)] = (
                "zero_deleted_denominator"
            )
        elif name != "plugin":
            status[missing & (data["deleted_denominator"] == 0).any(axis=0)] = (
                "zero_deleted_denominator"
            )
        if name in ("F", "plugin", "bias", "se"):
            status[missing & (denom != 0) & np.isnan(data["plugin"])] = (
                "unrepresentable_ratio"
            )
        if name == "F":
            valid = (
                (n >= 3) & (denom != 0) & ~(data["deleted_denominator"] == 0).any(axis=0)
            )
            status[missing & valid] = "unrepresentable_ratio"
        if name == "se":
            status[missing & np.isfinite(data["F"])] = "unrepresentable_error"
        status[missing & (denom == 0)] = "zero_denominator"
    if name in ("denominator_fractions", "largest_fraction"):
        status[missing & (data["denominator"] == 0)] = "zero_denominator"
    status[missing & (n < minimum)] = "insufficient_draws"
    status[missing & (n == 0)] = "no_usable_draws"
    return status
