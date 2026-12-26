from functools import reduce
from math import atan2, nan, tau

import numpy as np

from ..plans import ensemble_for
from .connected import Statistic, components, connected, sample


def deficit_numerator(count, background, real, imag, trace, correction):
    return count * background - (real * real + imag * imag - correction * trace)


def _deficits(x, *, diagonal=True):
    n = len(x.real)
    unit = x.denominator**2
    background = unit if diagonal else 0
    a, b = sum(x.real), sum(x.imag)
    squares = tuple(u * u + v * v for u, v in zip(x.real, x.imag, strict=True))
    trace = sum(squares)
    for correction in (1, 0):
        count = n * (n - correction)
        remaining = (n - 1) * (n - 1 - correction)
        yield Statistic(
            deficit_numerator(count, background, a, b, trace, correction),
            count * unit,
            tuple(
                deficit_numerator(
                    remaining, background, a - u, b - v, trace - q, correction
                )
                for u, v, q in zip(x.real, x.imag, squares, strict=True)
            ),
            remaining * unit,
        )


def deficit(s, *, valid=None):
    statistics = tuple(_deficits(components(sample(s, valid))))
    return np.array([x.value for x in statistics]), np.array(
        [x.error() for x in statistics]
    )


def kernel_variance(s, *, valid=None):
    x = components(sample(s, valid))
    n = len(x.real)
    if n < 4:
        return nan, "insufficient_draws"
    a, b = sum(x.real), sum(x.imag)
    square = tuple(u * u + v * v for u, v in zip(x.real, x.imag, strict=True))
    rows = tuple(
        u * a + v * b - q for u, v, q in zip(x.real, x.imag, square, strict=True)
    )
    xx = sum(u * u for u in x.real)
    yy = sum(v * v for v in x.imag)
    xy = sum(u * v for u, v in zip(x.real, x.imag, strict=True))
    repeated = xx**2 + 2 * xy**2 + yy**2 - sum(q * q for q in square)
    shared = sum(r * r for r in rows) - repeated
    disjoint = sum(rows) ** 2 - 2 * repeated - 4 * shared
    pairs = n * (n - 1)
    overlap = (2 * repeated + 4 * shared) * (n - 2) * (n - 3)
    numerator = overlap - (2 + 4 * (n - 2)) * disjoint
    denominator = pairs**2 * (n - 2) * (n - 3) * x.denominator**4
    value = Statistic(numerator, denominator, (), 0).value
    if not np.isfinite(value):
        return nan, "numerical_failure"
    return value, "negative_variance" if value < 0 else "ok"


def _sum_channels(series):
    return tuple(reduce(Statistic.combine, group) for group in zip(*series, strict=True))


def _statistics(observations, plan, pairs, columns):
    channels = plan.contacts.channels
    entries = {
        slot: components(values)
        for slot, values in zip(plan.slots, observations.T, strict=True)
    }
    diagonal = [tuple(_deficits(entries[a, a])) for a in range(channels)]
    for a, value in enumerate(diagonal):
        yield "T", (a,), value
    yield "sum_T", (), _sum_channels(diagonal)
    for i, b in enumerate(columns):
        column = [diagonal[b]]
        for a in range(channels):
            if a != b:
                column.append(tuple(_deficits(entries[a, b], diagonal=False)))
        yield "flux", (i,), _sum_channels(column)
    for i, (a, b, c, f) in enumerate(pairs):
        yield "cov", (i,), connected(entries[a, b], entries[c, f])


def _means(values, observations, m, e):
    for i, component in enumerate(observations.T):
        x, y = components(component).means()
        values["mean"][m, e, i] = complex(x.value, y.value)
        values["mean_se"][m, e, i] = x.error(), y.error()
        values["mean_sd"][m, e, i] = x.error(spread=True), y.error(spread=True)
        scale = max(abs(x.numerator), abs(y.numerator))
        values["phase"][m, e, i] = (
            atan2(y.numerator / scale, x.numerator / scale) if scale else nan
        )


def _write(values, position, statistics, reference=None, **options):
    prefix = "" if reference is None else "delta_"
    for name, suffix, estimates in statistics:
        target = prefix + name
        if reference is not None:
            key, index, comparison = next(reference)
            if key != name or index != suffix:
                raise ValueError("Reference components differ")
        for k, statistic in enumerate(estimates):
            other = None if reference is None else comparison[k]
            location = (k, *position, *suffix)
            if name == "cov":
                x, y = statistic
                real, imag = (None, None) if other is None else other
                a, da = x.compare(real, **options)
                b, db = y.compare(imag, **options)
                values[target][location] = complex(a, b)
                values[target + "_se"][location] = da, db
            else:
                value, se = statistic.compare(other, **options)
                values[target][location] = value
                values[target + "_se"][location] = se


def _arrays(plan, pairs, columns, contrast):
    lengths = dict(
        multiplier=len(plan.multipliers),
        energy=len(plan.energies),
        slot=len(plan.slots),
        channel=plan.contacts.channels,
        pair=len(pairs),
        column=len(columns),
        estimator=2,
        component=2,
    )
    axes, units, values = {}, {}, {}

    def add(name, dims, dtype=float, unit="1"):
        axes[name] = list(dims)
        units[name] = unit
        values[name] = np.empty(tuple(lengths[d] for d in dims), dtype=dtype)

    add("density", ("energy",), unit="1/E")
    add("spacing", ("energy",), unit="E")
    add("retained", ("multiplier", "energy"), int, "draws")
    amplitude = ("multiplier", "energy", "slot")
    add("mean", amplitude, complex)
    add("phase", amplitude, unit="rad")
    for name in ("mean_se", "mean_sd"):
        add(name, (*amplitude, "component"))
    for prefix in ("", "delta_") if contrast is not None else ("",):
        if prefix:
            add("delta_retained", ("energy",), int, "draws")
            add("reference_retained", ("energy",), int, "draws")
        grid = (
            ("estimator", "energy") if prefix else ("estimator", "multiplier", "energy")
        )
        for suffix in ("", "_se"):
            add(prefix + "T" + suffix, (*grid, "channel"))
            add(prefix + "sum_T" + suffix, grid)
            add(prefix + "escape" + suffix, grid, unit="spacings")
            add(prefix + "width" + suffix, grid, unit="E")
            if columns and not prefix:
                add("flux" + suffix, (*grid, "column"))
        if pairs:
            add(prefix + "cov", (*grid, "pair"), complex)
            add(prefix + "cov_se", (*grid, "pair", "component"))
    return values, axes, units


def _scales(values, plan):
    model = ensemble_for(plan.generation).spectral_density
    with np.errstate(all="ignore"):
        density = model.weight_pdf(np.asarray(plan.energies))
        values["density"][:] = np.where(
            np.isfinite(density) & (density >= 0), density, np.nan
        )
        spacing = (1 / plan.dimension) / density
        values["spacing"][:] = np.where(
            np.isfinite(spacing) & (spacing > 0), spacing, np.nan
        )
        for prefix in ("", "delta_"):
            if prefix + "sum_T" not in values:
                continue
            for suffix in ("", "_se"):
                total = values[prefix + "sum_T" + suffix]
                escape = total / tau
                escape[(total != 0) & (escape == 0)] = np.nan
                values[prefix + "escape" + suffix][:] = escape
                width = escape * values["spacing"]
                width[(~np.isfinite(width)) | ((escape != 0) & (width == 0))] = np.nan
                values[prefix + "width" + suffix][:] = width


def _independent(run, reference):
    target, source = run.plan, reference.plan
    if (
        source.experiment != "transmission"
        or source.generation != target.generation
        or source.contact_record != target.contact_record
        or source.energies != target.energies
        or source.slots != target.slots
    ):
        raise ValueError("Incompatible transmission reference")
    if not set(run.membership).intersection(reference.membership):
        return True
    if run.membership != reference.membership or any(
        (a.fingerprint, a.frame_fingerprint, a.coefficient_fingerprint)
        != (b.fingerprint, b.frame_fingerprint, b.coefficient_fingerprint)
        for a, b in zip(run.rows, reference.rows, strict=True)
    ):
        raise ValueError("Require matched draw identities or disjoint samples")
    return False


def estimate(
    run, *, contrast=None, columns=None, pairs=None, reference=None, conditional=False
):
    from ..families.transmission import EVIDENCE, REASONS, ROUTES, probe_counts, slots
    from ..records import TransmissionResult, digest

    plan = run.plan
    pairs = plan.pairs if pairs is None else tuple(tuple(pair) for pair in pairs)
    columns = plan.columns if columns is None else tuple(columns)
    requested = slots(plan.contacts.channels, pairs, columns)
    if not set(requested).issubset(plan.slots):
        raise ValueError("Unmeasured amplitude or incomplete incoming channel")
    if type(conditional) is not bool or (
        contrast is None and (conditional or reference is not None)
    ):
        raise ValueError("Specify a contrast for the reference treatment")
    independent = False if reference is None else _independent(run, reference)
    source = run if reference is None else reference
    if contrast is not None:
        contrast = tuple(contrast)
        if len(contrast) != 2 or any(
            type(i) is not int or not 0 <= i < len(parent.plan.multipliers)
            for i, parent in zip(contrast, (run, source), strict=True)
        ):
            raise ValueError("Select two strength positions for the difference")
    values, axes, units = _arrays(plan, pairs, columns, contrast)
    rows = run.rows
    valid = np.stack([row.evidence[..., 0] == 0 for row in rows])
    values["retained"][:] = valid.sum(axis=0)
    for m, e in np.ndindex(plan.amplitude_shape[:2]):
        observations = _select(rows, valid[:, m, e], m, e, plan)
        _means(values, observations, m, e)
        _write(values, (m, e), _statistics(observations, plan, pairs, columns))
    if contrast is not None:
        a, b = contrast
        reference_rows = source.rows
        for e in range(len(plan.energies)):
            left = valid[:, a, e]
            right = np.array([row.evidence[b, e, 0] == 0 for row in reference_rows])
            if not independent:
                left = right = left & right
            values["delta_retained"][e] = left.sum()
            values["reference_retained"][e] = right.sum()
            x = _select(rows, left, a, e, plan)
            y = _select(reference_rows, right, b, e, source.plan)
            _write(
                values,
                (e,),
                _statistics(x, plan, pairs, ()),
                _statistics(y, source.plan, pairs, ()),
                independent=independent,
                conditional=conditional,
            )
    _scales(values, plan)
    details = dict(
        axes=axes,
        units=units,
        columns=columns,
        pairs=pairs,
        slots=plan.slots,
        labels=plan.contacts.labels,
        contact_digest=digest(plan.contacts.record),
        multipliers=plan.multipliers,
        contrast=contrast,
        conditional=conditional,
        contrast_multipliers=None
        if contrast is None
        else (plan.multipliers[contrast[0]], source.plan.multipliers[contrast[1]]),
        reference_multipliers=source.plan.multipliers,
        reference_attempted=len(source.membership),
        excluded_count=sum(
            row.valid and not mask.any() for row, mask in zip(rows, valid, strict=True)
        ),
        pairing="independent" if independent else "matched",
        estimators=["corrected", "plugin"],
        components=["real", "imaginary"],
        spacing_reference="ensemble weight pdf at each probe",
        level_count=plan.dimension,
        multiplicity=plan.generation.multiplicity,
        evidence=EVIDENCE,
        probe_counts=probe_counts(run),
        reasons_by_index=REASONS,
        routes_by_index=ROUTES,
        support="successful channel solves per setting, joint intersection for matched differences",
    )
    return TransmissionResult(
        parent_id=run.id,
        membership=run.membership,
        generation=plan.generation,
        reference_ids=() if reference is None else (reference.id,),
        retained=int(np.any(valid, axis=(1, 2)).sum()),
        times=np.asarray(plan.energies),
        kind="transmission",
        method="transmission",
        details=details,
        values=values,
        time_unit="E",
    )


def _select(rows, mask, m, e, plan):
    observations = np.empty((int(mask.sum()), len(plan.slots)), complex)
    for i, j in enumerate(np.flatnonzero(mask)):
        observations[i] = rows[j].amplitudes[m, e]
    return observations


def point_status(result, name):
    values = result.payload[name]
    missing = np.isnan(values)
    status = np.where(missing, "numerical_failure", "ok").astype(object)
    if name in ("T", "flux"):
        status[(values < 0) | (values > 1)] = "outside_unit_interval"
    if not missing.any():
        return status
    axes = result.details["axes"][name]

    def expand(x, dimensions):
        sizes = dict(zip(dimensions, x.shape, strict=True))
        return x.reshape(tuple(sizes.get(d, 1) for d in axes))

    if name in ("density", "spacing"):
        if name == "spacing":
            status[result.values["density"] == 0] = "outside_density_support"
        return status
    if name.startswith("delta_"):
        n = expand(result.values["delta_retained"], ["energy"])
        ref = expand(result.values["reference_retained"], ["energy"])
    else:
        n = expand(result.values["retained"], ["multiplier", "energy"])
        ref = n
    minimum = (
        1 + np.array([1, 0]).reshape((2,) + (1,) * (values.ndim - 1))
        if "estimator" in axes
        else 1
    )
    if name.endswith(("_se", "_sd")):
        too_few = (n <= minimum) | (
            (ref <= minimum) & (not result.details["conditional"])
        )
        status[missing & too_few] = "insufficient_deletions"
    if name == "phase":
        status[result.values["mean"] == 0] = "zero_mean"
    if "width" in name:
        status[missing & (expand(result.values["density"], ["energy"]) == 0)] = (
            "outside_density_support"
        )
    status[missing & ((n < minimum) | (ref < minimum))] = "insufficient_draws"
    status[missing & ((n == 0) | (ref == 0))] = "no_usable_draws"
    return status
