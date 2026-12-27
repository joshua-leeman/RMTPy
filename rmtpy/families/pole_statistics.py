from fractions import Fraction
from math import ldexp, sqrt

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..plans import ensemble_for
from ..records import ResonanceResult
from ..store import load
from . import open_powers, resonances


def select(run, index):
    if type(index) is not int or not 0 <= index < len(run.plan.multipliers):
        raise ValueError("Select an opening by position")
    return [resonances.opening(row, index) for row in run.rows]


def grid(values, *, edges=False):
    x = resonances.coordinates(values)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Specify a finite real vector")
    x = x.astype(float)
    if edges and (len(x) < 2 or not (x[1:] > x[:-1]).all()):
        raise ValueError("Require increasing bin edges")
    return x


def result(
    run,
    index,
    method,
    axis,
    values,
    *,
    details,
    retained,
    coordinate="raw",
    unit="1",
    axis_unit="1",
    prediction=False,
):
    details.update(
        opening=index,
        multiplier=run.plan.multipliers[index],
        channel_count=run.plan.contacts.channels,
    )
    return ResonanceResult(
        parent_id=run.id,
        membership=run.membership,
        generation=run.plan.generation,
        retained=retained,
        times=np.asarray(axis, dtype=float),
        kind="resonance_prediction" if prediction else "resonances",
        method=method,
        values=values,
        coordinate=coordinate,
        unit=unit,
        time_unit=axis_unit,
        details=details,
    )


def divide(a, b):
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=np.asarray(b) > 0,
    )


def jackknife(deletions):
    n = len(deletions)
    if n < 2:
        return np.full(deletions.shape[1:], np.nan)
    offsets = deletions - deletions[0]
    return np.hypot.reduce(offsets - offsets.mean(axis=0), axis=0) * np.sqrt((n - 1) / n)


def remaining(values):
    partial = np.zeros_like(values)
    np.cumsum(values[:-1], axis=0, out=partial[1:])
    partial[:-1] += np.cumsum(values[:0:-1], axis=0)[::-1]
    return partial


def ratio(numerator, denominator):
    return divide(numerator.sum(axis=0), denominator.sum(axis=0)), jackknife(
        divide(remaining(numerator), remaining(denominator))
    )


def local_widths(ensemble, centers, widths, *, scale=None):
    density = ensemble.spectral_density.weight_pdf(centers)
    divisor = np.ones_like(centers) if scale is None else scale(centers)
    valid = (density > 0) & np.isfinite(density) & (divisor > 0) & np.isfinite(divisor)
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (
            widths[valid] * (ensemble.dimension * density[valid]) / divisor[valid]
        )
    lost = (widths[valid] > 0) & (
        (normalized < np.finfo(float).tiny)
        | ~np.isfinite(normalized)
        | (widths[valid] * density[valid] < np.finfo(float).tiny)
    )
    indices = np.flatnonzero(valid)
    for i in np.flatnonzero(lost):
        k = indices[i]
        exact = (
            Fraction(widths[k])
            * ensemble.dimension
            * Fraction(density[k])
            / Fraction(divisor[k])
        )
        normalized[i] = _representable(exact)
    keep = np.isfinite(normalized)
    valid[indices[~keep]] = False
    return normalized[keep], valid


def normalization_for(run, index, identifier):
    ref = load(identifier, store=run.store)
    if (
        not isinstance(ref, ResonanceResult)
        or ref.parent_id != run.id
        or ref.method != "weisskopf"
        or ref.kind != "resonance_prediction"
        or ref.details["opening"] != index
    ):
        raise ValueError("Wrong saved width reference")
    return PchipInterpolator(ref.times, ref.values["weisskopf"], extrapolate=False)


def binned(samples, edges):
    counts = np.zeros((len(samples), len(edges) - 1), dtype=np.int64)
    sizes = np.array([len(x) for x in samples], dtype=np.int64)
    for i, x in enumerate(samples):
        counts[i] = np.histogram(x, edges)[0]
    mass, se = ratio(counts, sizes[:, None])
    widths = np.diff(edges)
    details = dict(
        eligible=int(sizes.sum()),
        included=int(counts.sum()),
        underflow=sum(int((x < edges[0]).sum()) for x in samples),
        overflow=sum(int((x > edges[-1]).sum()) for x in samples),
        edge_rule="left inclusive, final right inclusive",
    )
    values = dict(
        edges=edges,
        counts=counts.sum(0),
        density=mass / widths,
        density_se=se / widths,
        draw_counts=counts,
        draw_eligible=sizes,
    )
    return values, details


def histogram(
    run,
    *,
    observable,
    opening,
    edges,
    coordinate="raw",
    degree=None,
    affine=None,
    normalization=None,
):
    poles = select(run, opening)
    edges = grid(edges, edges=True)
    ensemble = ensemble_for(run.plan.generation)
    details = dict(reference_id=normalization, observable=observable)
    samples = []
    positions = []
    rejected = 0
    unit = "E"
    if observable in ("centers", "gaps"):
        levels, mapping = open_powers.mapped(
            run, opening, coordinate=coordinate, degree=degree, affine=affine
        )
        unit = mapping["unit"]
        details.update(
            mapping=mapping,
            reference="resonance density" if coordinate != "raw" else None,
        )
        for i, x in levels.items():
            positions.append(i)
            samples.append(x if observable == "centers" else poles[i].gaps(x))
    elif observable == "coefficient":
        if type(degree) is not int or degree < 1:
            raise ValueError("Select a positive coefficient degree")
        density = open_powers.reference(run.plan.generation, degree).density
        unit = "1"
        details.update(degree=degree, reference="resonance density")
        for i, p in enumerate(poles):
            if p.valid:
                c = density.compute_variate_coeffs(p.poles.real)
                if np.isfinite(c[degree]):
                    positions.append(i)
                    samples.append(c[degree : degree + 1])
    elif observable == "widths":
        scale = None
        if normalization is not None:
            scale = normalization_for(run, opening, normalization)
            unit = "1"
            details.update(reference="closed density and ensemble Weisskopf scale")
        for i, p in enumerate(poles):
            if p.valid:
                w = p.widths
                if scale is not None:
                    w, valid = local_widths(ensemble, p.poles.real, w, scale=scale)
                    rejected += int((~valid).sum())
                positions.append(i)
                samples.append(w)
        details["zero_width_count"] = sum(int(np.count_nonzero(x == 0)) for x in samples)
    else:
        raise ValueError("Choose centers, gaps, coefficient or widths")
    if (normalization is not None and observable != "widths") or (
        observable in ("coefficient", "widths")
        and (
            coordinate != "raw"
            or affine is not None
            or (observable == "widths" and degree is not None)
        )
    ):
        raise ValueError("Incompatible width or map request")
    values, coverage = binned(samples, edges)
    if observable == "coefficient" and samples:
        c = np.concatenate(samples)
        std = np.std(c, ddof=1) if len(c) > 1 else np.nan
        values.update(
            mean=np.array([c.mean()]),
            spread=np.array([std]),
            mean_se=np.array([std / np.sqrt(len(c))]),
        )
    n = len(samples)
    details.update(
        **coverage,
        positions=positions,
        excluded_count=sum(int(p.valid) for p in poles) - n,
        excluded_values=rejected,
        reasons=dict(
            density="no_eligible_values",
            density_se="insufficient_draws" if n < 2 else "empty_deletion",
        ),
        axes=dict(
            edges=["edge"],
            counts=["bin"],
            density=["bin"],
            density_se=["bin"],
            draw_counts=["draw", "bin"],
            draw_eligible=["draw"],
        ),
        units=dict(edges=unit, counts="1", draw_counts="1", draw_eligible="1"),
    )
    return result(
        run,
        opening,
        "resonance_histogram",
        edges[:-1] + np.diff(edges) / 2,
        values,
        details=details,
        retained=n,
        coordinate=coordinate,
        unit="1/" + unit if unit != "1" else "1",
        axis_unit=unit,
    )


def _complex_bins(p, ensemble, x, y):
    widths, valid = local_widths(ensemble, p.poles.real, p.widths)
    centers = p.poles.real[valid] / ensemble.spectral_radius
    inside = (centers >= x[0]) & (centers <= x[-1])
    detail = dict(
        excluded_values=int((~valid).sum()),
        zero_width_count=int((inside & (widths == 0)).sum()),
        outside_centers=int((~inside).sum()),
        underflow=int((inside & (widths > 0) & (widths < y[0])).sum()),
        overflow=int((inside & (widths > y[-1])).sum()),
    )
    return np.histogram2d(centers, widths, bins=(x, y))[0].astype(np.int64), detail


def complex_histogram(run, *, opening, edges, width_edges):
    poles = select(run, opening)
    x = grid(edges, edges=True)
    y = grid(width_edges, edges=True)
    if y[0] <= 0:
        raise ValueError("Logarithmic widths require positive edges")
    ensemble = ensemble_for(run.plan.generation)
    occupied = np.zeros((len(x) - 1, len(y) - 1), np.int64)
    representatives = np.sqrt(y[:-1]) * np.sqrt(y[1:])
    positions = [i for i, p in enumerate(poles) if p.valid]
    totals = np.zeros((len(positions), len(x) - 1))
    per_bin = np.zeros_like(totals)
    zero = excluded = under = over = outside = 0
    for row, i in enumerate(positions):
        p = poles[i]
        bins, detail = _complex_bins(p, ensemble, x, y)
        zero += detail["zero_width_count"]
        excluded += detail["excluded_values"]
        outside += detail["outside_centers"]
        under += detail["underflow"]
        over += detail["overflow"]
        occupied += bins
        totals[row] = bins @ representatives
        per_bin[row] = bins.sum(axis=1)
    mass = divide(occupied, occupied.sum())
    mean, error = ratio(totals, per_bin)
    constant = np.count_nonzero(occupied, axis=1) == 1
    mean[constant] = representatives[occupied[constant].argmax(axis=1)]
    error[constant & np.isfinite(error)] = 0.0
    area = np.diff(x)[:, None] * np.diff(y)
    values = dict(
        edges=x,
        width_edges=y,
        counts=occupied,
        conditional_mass=mass,
        density=mass / area,
        log_density=mass / (np.diff(x)[:, None] * np.diff(np.log10(y))),
        conditional_mean=mean,
        conditional_mean_se=error,
    )
    details = dict(
        positions=positions,
        reference="closed density",
        width_normalization="local_mean_spacing",
        eligible=len(positions) * run.plan.dimension - excluded,
        included=int(occupied.sum()),
        zero_width_count=zero,
        excluded_values=excluded,
        underflow=under,
        overflow=over,
        outside_centers=outside,
        representative="geometric bin center",
        mass_denominator="included positive widths",
        count_scope="width tails and zeros inside the center range",
        axes={k: ["center", "width"] if a.ndim == 2 else [k] for k, a in values.items()},
        reasons=dict(
            conditional_mean="empty_bin",
            conditional_mean_se="insufficient_draws"
            if len(positions) < 2
            else "empty_deletion",
        ),
    )
    return result(
        run,
        opening,
        "complex_histogram",
        x[:-1] + np.diff(x) / 2,
        values,
        details=details,
        retained=len(positions),
    )


def endpoints(ensemble, center, separations):
    low, high = ensemble.spectral_support
    midpoint = resonances.coordinates((low + high) / 2 if center is None else center)
    if midpoint.ndim or not np.isfinite(midpoint):
        raise ValueError("Require a finite real midpoint")
    center = float(midpoint)
    separations = grid(separations)
    density = float(ensemble.spectral_density.weight_pdf(np.array([center]))[0])
    if not low < center < high or not np.isfinite(density) or density <= 0:
        raise ValueError("Require a midpoint with positive finite closed density")
    d = 1 / (ensemble.dimension * density)
    with np.errstate(over="raise", invalid="raise"):
        shift = separations * d / 2
        first, second = center - shift, center + shift
    if np.any((separations != 0) & ((first == center) | (second == center))):
        raise ValueError("Nonzero separation collapses a probe onto the midpoint")
    probes = np.r_[first, second, center]
    if not (np.min(probes) > low and np.max(probes) < high):
        raise ValueError("Delay correlation probes must lie inside spectral support")
    return center, d, probes


def _representable(value, exponent=0):
    try:
        restored = ldexp(float(value), int(exponent))
    except OverflowError:
        return np.nan
    return np.nan if value and not restored else restored


def _delay_summary(traces, channels):
    n, probes = traces.shape
    if not n:
        return np.full((4, probes), np.nan)
    exponent = np.frexp(traces.max(axis=0))[1]
    smallest = traces.min(axis=0, where=traces > 0, initial=np.inf)
    wide = exponent - np.frexp(smallest)[1] > 1021
    if not wide.any():
        return _scaled_summary(traces, exponent, channels)
    summary = np.empty((4, probes))
    summary[:, ~wide] = _scaled_summary(traces[:, ~wide], exponent[~wide], channels)
    for j in np.flatnonzero(wide):
        scale = Fraction(traces[:, j].max())
        relative = [Fraction(x) / scale for x in traces[:, j]]
        mean = sum(relative) / n
        variance = sum((x - mean) ** 2 for x in relative) / (n - 1)
        spread = scale * Fraction(sqrt(variance)) / channels
        summary[:, j] = (
            _representable(scale * mean),
            _representable(scale * mean / channels),
            _representable(spread),
            _representable(spread / Fraction(sqrt(n))),
        )
    return summary


def _scaled_summary(traces, exponent, channels):
    n = len(traces)
    scaled = np.ldexp(traces, -exponent)
    origin = scaled.min(axis=0)
    offsets = scaled - origin
    average = offsets.mean(axis=0)

    def restore(values):
        return np.array(
            [_representable(v, k) for v, k in zip(values, exponent, strict=True)]
        )

    mean = origin + average
    trace_mean = restore(mean)
    delay = restore(mean / channels)
    if n == 1:
        missing = np.full_like(mean, np.nan)
        return trace_mean, delay, missing, missing
    norm = np.hypot.reduce(offsets - average, axis=0)
    spread = norm / np.sqrt(n - 1) / channels
    return trace_mean, delay, restore(spread), restore(spread / np.sqrt(n))


def _exact_correlation(first, second, center):
    n = len(first)
    a, b, d = (list(map(Fraction, column)) for column in (first, second, center))
    total_a, total_b, total_d = sum(a), sum(b), sum(d)
    total_ab = sum(x * y for x, y in zip(a, b, strict=True))

    def ratio(count, x, y, xy, z):
        covariance = (xy - x * y / count) / (count - 1)
        return covariance / (z / count) ** 2

    value = ratio(n, total_a, total_b, total_ab, total_d)
    if n < 3 or max(d) == total_d:
        return _representable(value), np.nan
    deleted = [
        ratio(n - 1, total_a - x, total_b - y, total_ab - x * y, total_d - z)
        for x, y, z in zip(a, b, d, strict=True)
    ]
    offsets = [r - deleted[0] for r in deleted]
    scale = max(map(abs, offsets))
    if not scale:
        return _representable(value), 0.0
    relative = np.array([float(x / scale) for x in offsets])
    error = scale * Fraction(jackknife(relative))
    return _representable(value), _representable(error)


def _scaled_correlation(first, second, center):
    n = len(first)
    a = first - first.min(axis=0)
    b = second - second.min(axis=0)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    products = a * b
    h = center.mean()
    total = products.sum(axis=0)
    value = total / (n - 1) / h**2
    scale = np.hypot.reduce(a, axis=0) * np.hypot.reduce(b, axis=0)
    sensitive = abs(total) < scale / 4096
    if n < 3 or np.count_nonzero(center) < 2:
        return value, np.full_like(value, np.nan), sensitive
    means = remaining(center)[:, None] / (n - 1)
    if means.min() < h / 8:
        sensitive |= scale > 0
    offsets = center - center.min()
    shift = (offsets - offsets.mean())[:, None] / (n - 1)
    change = total * (shift * (h + means) / h**2) - n / (n - 1) * products
    error = jackknife(change / (n - 2) / means**2)
    sensitive |= error < scale / (n - 1) / h**2 / np.sqrt(n) / 4096
    return value, error, sensitive


def correlation(first, second, center):
    value = np.full(first.shape[1:], np.nan)
    error = value.copy()
    if len(first) < 2 or not np.any(center):
        return value, error
    exponent = np.frexp(center.max())[1]

    def comparable(values):
        distance = abs(np.frexp(values)[1] - exponent)
        return np.all((values == 0) | (distance <= 180), axis=0)

    regular = comparable(first) & comparable(second) & comparable(center)
    if regular.any():
        value[regular], error[regular], sensitive = _scaled_correlation(
            np.ldexp(first[:, regular], -exponent),
            np.ldexp(second[:, regular], -exponent),
            np.ldexp(center, -exponent),
        )
        regular[regular] = ~sensitive
    for j in np.flatnonzero(~regular):
        value[j], error[j] = _exact_correlation(first[:, j], second[:, j], center)
    return value, error


def delays(run, *, opening, energies=None, separations=None, center=None):
    poles = select(run, opening)
    channels = run.plan.contacts.channels
    ensemble = ensemble_for(run.plan.generation)
    details = dict(assumptions="fixed contacts, lossless, trivial background")
    if separations is not None:
        if energies is not None:
            raise ValueError("Supply separations or physical energies")
        axis = grid(separations)
        center, d, probes = endpoints(ensemble, center, axis)
        details.update(
            center=center,
            spacing=d,
            normalization="sample covariance / squared measured center mean",
            ratio_bias=True,
        )
    else:
        if center is not None:
            raise ValueError("Only a correlation has a midpoint")
        axis = probes = grid(energies)
    traces = np.asarray([p.trace(probes) for p in poles])
    usable = np.isfinite(traces).all(axis=1)
    n = int(usable.sum())
    details.update(
        positions=np.flatnonzero(usable).tolist(),
        excluded_count=sum(int(p.valid) for p in poles) - n,
    )
    values = dict(probes=probes, trace=traces)
    retained = traces[usable]
    if separations is None:
        values["density_reference"] = (
            2
            * np.pi
            * ensemble.dimension
            * ensemble.spectral_density.weight_pdf(axis)
            / channels
        )
        trace_mean, mean, spread, error = _delay_summary(retained, channels)
        values.update(
            delay=mean,
            delay_spread=spread,
            delay_se=error,
            trace_mean=trace_mean,
        )
        details.update(
            reasons=dict(
                delay="no_visible_trace" if not n else "unrepresentable",
                trace_mean="no_visible_trace" if not n else "unrepresentable",
                delay_se="insufficient_draws" if n < 2 else "unrepresentable",
                delay_spread="insufficient_draws" if n < 2 else "unrepresentable",
            ),
            units=dict(probes="E"),
        )
        return result(
            run,
            opening,
            "visible_delay",
            axis,
            values,
            details=details,
            retained=n,
            unit="1/E",
            axis_unit="E",
        )
    first, second = np.split(retained[:, :-1], 2, axis=1)
    middle = retained[:, -1]
    estimate, error = correlation(first, second, middle)
    tiny = (middle > 0) & (middle < np.finfo(float).tiny * channels)
    center_delay = np.divide(middle, channels, where=~tiny, out=np.empty_like(middle))
    for i in np.flatnonzero(tiny):
        center_delay[i] = _representable(Fraction(middle[i]) / channels)
    values.update(correlation=estimate, correlation_se=error, center_delay=center_delay)
    details.update(
        reasons=dict(
            center_delay="unrepresentable",
            correlation="insufficient_draws"
            if n < 2
            else "zero_center_delay"
            if not middle.any()
            else "unrepresentable",
            correlation_se="insufficient_draws"
            if n < 3
            else "zero_center_delay_in_deletion"
            if np.count_nonzero(middle) < 2
            else "unrepresentable",
        ),
        units=dict(probes="E", trace="1/E", center_delay="1/E"),
    )
    return result(
        run, opening, "delay_correlation", axis, values, details=details, retained=n
    )
