from fractions import Fraction

import numpy as np
from scipy.interpolate import PchipInterpolator

from .coordinates import _minimum_polynomial
from .density import build_cdf_interpolator_from_pdf
from .families.resonances import coordinates
from .plans import ensemble_for
from .theory.transmission import predict_contacts


def transmissions(plan, energies, transmission):
    grid = coordinates(energies)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all():
        raise ValueError("Specify finite ordered physical energies")
    shape = len(plan.multipliers), len(grid), plan.contacts.channels
    if isinstance(transmission, str):
        if (
            transmission not in ("semicircle", "self_consistent")
            or plan.generation.law == "fixed"
        ):
            raise ValueError("Unsupported ensemble transmission model")
        predicted = []
        for multiplier in plan.multipliers:
            prediction = predict_contacts(
                ensemble=plan.generation,
                contacts=plan.contacts,
                multiplier=multiplier,
                energies=grid,
                reference_model="optical"
                if transmission == "semicircle"
                else transmission,
            )
            predicted.append(prediction.transmission_coefficients.T)
        values = np.stack(predicted)
    else:
        values = coordinates(transmission)
    if values.shape != shape or np.any((values < 0) | (values > 1)):
        raise ValueError(
            "Require T in [0,1] or NaN by strength, energy and physical channel"
        )
    return values.astype(float)


def heisenberg_time(plan, energies, spacing=None):
    grid = coordinates(energies)
    if spacing is not None:
        d = coordinates(spacing).astype(float)
        if d.shape not in ((), grid.shape) or not np.isfinite(d).all() or np.any(d <= 0):
            raise ValueError("Expected a positive local level spacing in physical units")
        with np.errstate(over="ignore"):
            times = 2 * np.pi / np.broadcast_to(d, grid.shape)
    elif plan.generation.law == "fixed":
        times = np.full(grid.shape, np.nan)
    else:
        density = ensemble_for(plan.generation).spectral_density
        times = 2 * np.pi * density.dimension * density.weight_pdf(grid)
    return np.where(np.isfinite(times) & (times > 0), times, np.nan)


def _supported(times, centers, radius, support):
    low, high = support
    margin = np.minimum(centers - low, high - centers)
    inside = np.array(radius < margin)
    for i in np.flatnonzero((radius == margin) & np.isfinite(radius)):
        center = Fraction(float(centers.flat[i]))
        half = Fraction(1, 2) / Fraction(float(times.flat[i]))
        inside.flat[i] = low <= center - half and center + half <= high
    return inside


def _terminal_slope(cdf, distance):
    a, b, c = cdf.c[:3, -1]
    if len(cdf.x) == 2:
        return c
    previous, h = np.diff(cdf.x[-3:])
    secant = (a * h + b) * h + c
    prior = (cdf.c[-1, -1] - cdf.c[-1, -2]) / previous
    if (2 * h + previous) * secant < h * prior * (1 - 32 * np.finfo(float).eps):
        return 0.0
    slope = (3 * a * h + 2 * b) * h + c
    if abs(slope) < 2.0**-16 * secant:
        width = Fraction(cdf.x[-1]) - Fraction(cdf.x[-2])
        if (3 * Fraction(a) * width + 2 * Fraction(b)) * width + Fraction(c) == 0:
            return 0.0
        return np.where(distance < 2.0**-16 * h, np.nan, slope)
    return slope


def _cubic_mass(cdf, cell, left, right, span):
    a, b, c = cdf.c[:3, cell]
    derivative = (3 * a * left + 2 * b) * left + c
    reverse = right < left
    if reverse.any():
        i = cell[reverse]
        h = cdf.x[i + 1] - cdf.x[i]
        linear = 2 * b[reverse] + 6 * a[reverse] * h
        d = right[reverse]
        slope = np.empty_like(h)
        inner = i + 1 < len(cdf.x) - 1
        slope[inner] = cdf.c[2, i[inner] + 1]
        if not inner.all():
            slope[~inner] = _terminal_slope(cdf, d[~inner])
        derivative[reverse] = (3 * a[reverse] * d - linear) * d + slope
    return span * (derivative + a * span * span / 4)


def _partial_span(times, radius, low, high):
    span = radius + (high - low)
    for i in np.flatnonzero(abs(span) < radius * 2.0**-16):
        half = Fraction(1, 2) / Fraction(float(times[i]))
        span[i] = float(half + Fraction(float(high[i])) - Fraction(float(low[i])))
    return span


def _interval_mass(cdf, times, centers, radius):
    left, right = centers - radius, centers + radius
    if not isinstance(cdf, PchipInterpolator):
        lower, upper = cdf(left), cdf(right)
        mass = upper - lower
        precision = np.sqrt(np.sqrt(np.finfo(float).eps))
        resolved = (mass > precision * (abs(upper) + abs(lower))) & (
            radius > precision * abs(centers)
        )
        return np.where(resolved, mass, np.nan)

    knots = cdf.x
    first = np.maximum(np.searchsorted(knots, left, side="left") - 1, 0)
    last = np.minimum(np.searchsorted(knots, right, side="right") - 1, len(knots) - 2)
    start = _partial_span(times, radius, centers, knots[first + 1])
    end = _partial_span(times, radius, knots[last], centers)
    move = start < 0
    first[move] += 1
    start[move] += knots[first[move] + 1] - knots[first[move]]
    move = end < 0
    last[move] -= 1
    end[move] += knots[last[move] + 1] - knots[last[move]]
    single = first == last
    mass = np.empty_like(radius)
    cell = first[single]
    mass[single] = _cubic_mass(
        cdf,
        cell,
        centers[single] - knots[cell],
        knots[cell + 1] - centers[single],
        2 * radius[single],
    )

    i, j = first[~single], last[~single]
    start, end = start[~single], end[~single]
    middle = cdf.c[-1, j] - cdf.c[-1, i + 1]
    mass[~single] = (
        _cubic_mass(cdf, i, knots[i + 1] - knots[i] - start / 2, start / 2, start)
        + middle
        + _cubic_mass(cdf, j, end / 2, knots[j + 1] - knots[j] - end / 2, end)
    )
    return mass


def unfold(values, *, energies, cdf, support, dimension):
    times, centers = np.broadcast_arrays(values, energies)
    result = np.full(times.shape, np.nan)
    positive = (times > 0) & np.isfinite(times)
    if isinstance(cdf, PchipInterpolator):
        support = max(support[0], cdf.x[0]), min(support[1], cdf.x[-1])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        radius = np.divide(
            0.5, times, dtype=float, where=positive, out=np.full_like(result, np.nan)
        )
        interior = _supported(times, centers, radius, support)
        width = dimension * _interval_mass(
            cdf, times[interior], centers[interior], radius[interior]
        )
    resolved = (width > 0) & np.isfinite(width)
    with np.errstate(over="ignore"):
        result[interior] = np.divide(
            1.0, width, where=resolved, out=np.full_like(width, np.nan)
        )
    result[~np.isfinite(result)] = np.nan
    return result


def map_times(run, samples, reference, *, coordinate, degree):
    if coordinate not in ("raw", "ensemble", "fit") or (degree is not None) != (
        coordinate == "fit"
    ):
        raise ValueError("Only a fitted coordinate requires a polynomial degree")
    if coordinate == "raw":
        return {}, {}, samples, reference
    generation = run.plan.generation
    if generation.law == "fixed":
        raise ValueError("No ensemble density bound to this physical matrix")
    density = ensemble_for(generation).spectral_density
    if degree is not None and (
        type(degree) is not int or not 1 <= degree <= density.max_polynomial_degree
    ):
        raise ValueError("Degree outside the bound polynomial basis")
    grid = np.linspace(*density.plot_range, density.num_lerp_pts)
    basis = density.evaluate_orthonormal_polynomials(grid)[: (degree or 0) + 1]
    weight = density.weight_pdf(grid)
    coeff = np.full((len(run.rows), len(basis)), np.nan)
    status = []
    mapped = np.full_like(samples, np.nan)
    mapped_reference = np.full_like(reference, np.nan)
    energies = np.array(run.plan.energies)
    for i, row in enumerate(run.rows):
        if degree is None:
            coeff[i] = 1
            cdf = density._weight_cdf_interpolator
        else:
            levels = row.energies
            if (
                not np.isfinite(levels).all()
                or levels[0] < density.support[0]
                or levels[-1] > density.support[1]
            ):
                status.append("spectrum outside support")
                continue
            coeff[i] = density.compute_variate_coeffs(levels)[: degree + 1]
            try:
                minimum = _minimum_polynomial(density, coeff[i])
            except np.linalg.LinAlgError, ValueError, FloatingPointError:
                status.append("unresolved polynomial")
                continue
            if not np.isfinite(minimum) or minimum < 0:
                status.append("invalid fitted density")
                continue
            pdf = weight * np.sum(coeff[i, :, None] * basis, axis=0)
            cdf = build_cdf_interpolator_from_pdf(lambda _, pdf=pdf: pdf, lerp_pts=grid)
        if not np.isfinite(cdf(grid)).all() or np.any(np.diff(cdf(grid)) < 0):
            status.append("nonmonotone or nonfinite count")
            continue
        status.append("ok")
        mapping = dict(cdf=cdf, support=density.support, dimension=density.dimension)
        mapped[i] = unfold(samples[i], energies=energies[:, None], **mapping)
        mapped_reference[i] = unfold(reference[i], energies=energies, **mapping)
    details = dict(
        cdf_family=f"{generation.law} orthonormal polynomials",
        support=list(map(float, density.support)),
        map_status=status,
        integration="cumulative trapezoid, PCHIP, no extrapolation",
    )
    return (
        dict(coefficients=coeff, cdf_grid=grid, cdf_basis=basis, cdf_weight=weight),
        details,
        mapped,
        mapped_reference,
    )
