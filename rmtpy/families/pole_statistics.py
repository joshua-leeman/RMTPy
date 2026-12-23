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
    x = np.asarray(values)
    if x.dtype.kind not in "fiu" or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Specify a finite real vector")
    x = x.astype(float)
    if edges and (len(x) < 2 or not (np.diff(x) > 0).all()):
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
    if not np.all(np.isfinite(normalized)):
        raise FloatingPointError("Unrepresentable normalized pole width")
    return normalized, valid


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
        widths, valid = local_widths(ensemble, p.poles.real, p.widths)
        centers = p.poles.real[valid] / ensemble.spectral_radius
        excluded += int((~valid).sum())
        inside = (centers >= x[0]) & (centers <= x[-1])
        zero += int((inside & (widths == 0)).sum())
        outside += int((~inside).sum())
        under += int((inside & (widths > 0) & (widths < y[0])).sum())
        over += int((inside & (widths > y[-1])).sum())
        bins = np.histogram2d(centers, widths, bins=(x, y))[0].astype(np.int64)
        occupied += bins
        totals[row] = bins @ representatives
        per_bin[row] = bins.sum(axis=1)
    mass = divide(occupied, occupied.sum())
    mean, error = ratio(totals, per_bin)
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
    center = (low + high) / 2 if center is None else float(center)
    density = float(ensemble.spectral_density.weight_pdf(np.array([center]))[0])
    if not low < center < high or not np.isfinite(density) or density <= 0:
        raise ValueError("Require a midpoint with positive finite closed density")
    d = 1 / (ensemble.dimension * density)
    shift = separations * d / 2
    if not (np.min(center - abs(shift)) > low and np.max(center + abs(shift)) < high):
        raise ValueError("Delay correlation probes must lie inside spectral support")
    return center, d, np.r_[center - shift, center + shift, center]


def correlation(first, second, center):
    n = len(first)
    empty = np.full(first.shape[1:], np.nan)
    if n < 2 or center.mean() <= 0:
        return empty, empty.copy()
    a = first - np.median(first, axis=0)
    b = second - np.median(second, axis=0)
    h = center.mean()
    value = ((a - a.mean(0)) * (b - b.mean(0))).sum(0) / (n - 1) / h / h
    if n == 2:
        return value, empty
    deleted = (remaining(a * b) - remaining(a) / (n - 1) * remaining(b)) / (n - 2)
    means = remaining(center) / (n - 1)
    return value, jackknife(divide(divide(deleted, means[:, None]), means[:, None]))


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
    h = traces[usable] / channels
    if separations is None:
        values["density_reference"] = (
            2
            * np.pi
            * ensemble.dimension
            * ensemble.spectral_density.weight_pdf(axis)
            / channels
        )
        mean = h.mean(0) if n else np.full_like(axis, np.nan)
        spread = h.std(axis=0, ddof=1) if n > 1 else np.full_like(mean, np.nan)
        values.update(
            delay=mean,
            delay_spread=spread,
            delay_se=spread / np.sqrt(max(n, 1)),
            trace_mean=mean * channels,
        )
        details.update(
            reasons=dict(
                delay="no_visible_trace",
                delay_se="insufficient_draws",
                delay_spread="insufficient_draws",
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
    first, second = np.split(h[:, :-1], 2, axis=1)
    middle = h[:, -1]
    estimate, error = correlation(first, second, middle)
    values.update(correlation=estimate, correlation_se=error, center_delay=middle)
    details.update(
        reasons=dict(
            correlation="insufficient_draws" if n < 2 else "zero_center_delay",
            correlation_se="insufficient_draws"
            if n < 3
            else "zero_center_delay_in_deletion",
        ),
        units=dict(probes="E", trace="1/E", center_delay="1/E"),
    )
    return result(
        run, opening, "delay_correlation", axis, values, details=details, retained=n
    )
