import numpy as np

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


def unfold(values, *, energies, cdf, support, dimension):
    times, centers = np.broadcast_arrays(values, energies)
    result = np.full(times.shape, np.nan)
    positive = (times > 0) & np.isfinite(times)
    with np.errstate(over="ignore", invalid="ignore"):
        radius = np.divide(0.5, times, where=positive, out=np.full_like(result, np.nan))
        left, right = centers - radius, centers + radius
    interior = (left >= support[0]) & (right <= support[1]) & (left < right)
    width = dimension * (cdf(right[interior]) - cdf(left[interior]))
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
            cdf = density.weight_cdf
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
