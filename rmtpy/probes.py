import numpy as np

from .contacts import validate_multipliers
from .families.resonances import coordinates
from .plans import ensemble_for
from .records import digest
from .theory import placement
from .theory.placement import _full


def _real(values, dimension):
    x = coordinates(values)
    if x.ndim != dimension or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite real probe coordinates")
    return x.astype(float)


def local_spacing(generation, center):
    density = ensemble_for(generation).spectral_density
    if not density.support[0] < center < density.support[1]:
        return None
    weight = float(density.weight_pdf(np.array([center]))[0])
    if not np.isfinite(weight) or weight <= 0:
        return None
    d = (1 / generation.dimension) / weight
    return d if 0 < d < np.inf else None


def endpoints(center, gaps, scale):
    """Convert full signed gaps into physical separations and energy pairs.

    Return the outer product of the setting scales with gaps and the corresponding
    endpoints in the order center−Δ/2, center+Δ/2. The last axis indexes the two
    endpoints. Reject overflow or any collapse of required distinct probes.
    """
    with np.errstate(over="ignore", under="ignore"):
        physical = np.multiply.outer(scale, gaps)
        half = physical / 2
        energies = np.stack([center - half, center + half], axis=-1)
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(physical)):
        raise ValueError("Unrepresentable physical energy or gap")
    distinct = len(np.unique(abs(gaps)))
    if any(len(np.unique(abs(row))) != distinct for row in physical):
        raise ValueError("Distinct gaps collapsed in physical units")
    offsets = np.r_[0.0, physical.ravel(), -physical.ravel()]
    values = np.r_[center, energies[..., 1].ravel(), energies[..., 0].ravel()]
    if len(np.unique(values)) != len(np.unique(offsets)) or np.any(
        (gaps != 0) & (half == 0)
    ):
        raise ValueError("Distinct probes collapsed at this center")
    return physical, energies


def _geometry(generation, contacts, multipliers, center, gaps, units, loss, law):
    center = float(_real(center, 0))
    loss = float(_real(loss, 0))
    requested = _real(gaps, 1)
    strengths = _real(multipliers, 1)
    validate_multipliers(contacts, multipliers)
    if units not in ("energy", "spacing", "width") or loss < 0:
        raise ValueError("Specify energy, spacing or width and nonnegative loss")
    if units == "width":
        law = "self_consistent" if law is None else law
        if law not in ("optical", "self_consistent"):
            raise ValueError("Unknown width model")
    elif law is not None:
        raise ValueError("Only width units use a placement model")
    try:
        d = local_spacing(generation, center)
    except ValueError, RuntimeError, ArithmeticError:
        if loss or units != "energy":
            raise
        d = None
    if d is None and (loss or units != "energy"):
        raise ValueError("Positive finite local spacing required")
    shift = loss * (d / (4 * np.pi)) if loss else 0.0
    if loss and not 0 < shift < np.inf:
        raise ValueError("Unrepresentable absorptive shift")
    return dict(
        generation=generation.digest.hex(),
        contacts=digest(contacts.record),
        multipliers=strengths.tolist(),
        center=center,
        requested=requested.tolist(),
        units=units,
        loss=loss,
        law=law,
        spacing=d,
        shift=shift,
    )


def _place(inputs, t, radius):
    units = inputs["units"]
    width = None
    if units == "width":
        width = np.asarray(t).sum(axis=1) / (2 * np.pi) * inputs["spacing"]
        if not np.all((width > 0) & np.isfinite(width)):
            raise ValueError("Positive finite predicted width required")
        scale = width
    else:
        scale = np.full(
            len(inputs["multipliers"]), inputs["spacing"] if units == "spacing" else 1.0
        )
    gaps, energies = endpoints(inputs["center"], np.array(inputs["requested"]), scale)
    if units == "width" and np.any(abs(energies) >= radius):
        raise ValueError("Width-scaled probes must lie inside the spectral support")
    return dict(
        width=None if width is None else width.tolist(),
        gaps=gaps.tolist(),
        energies=energies.tolist(),
    )


def bind(
    *,
    generation,
    contacts,
    multipliers,
    center=0.0,
    gaps=(0.0,),
    units="width",
    loss=0.0,
    law=None,
):
    inputs = _geometry(generation, contacts, multipliers, center, gaps, units, loss, law)
    t = diagnostics = solvers = None
    if units == "width":
        t, diagnostics, solvers = [], [], []
        for multiplier in inputs["multipliers"]:
            mean, values, row, trace = placement.solve(
                generation,
                contacts,
                multiplier,
                inputs["center"],
                inputs["law"],
                fallback=_full,
            )
            trace.update(real=mean.real.tolist(), imag=mean.imag.tolist())
            t.append(values.tolist())
            diagnostics.append(row.tolist())
            solvers.append(trace)
    return (
        inputs
        | _place(inputs, t, generation.radius)
        | dict(T=t, diagnostics=diagnostics, solvers=solvers)
    )


def validate(plan):
    b = plan.binding
    inputs = _geometry(
        plan.generation,
        plan.contacts,
        plan.multipliers,
        plan.center,
        plan.gaps,
        plan.units,
        plan.loss,
        plan.law,
    )
    try:
        t, diagnostics, solvers = b["T"], b["diagnostics"], b["solvers"]
        if plan.units == "width":
            for _, values, row, solver in zip(
                plan.multipliers, t, diagnostics, solvers, strict=True
            ):
                mean = np.array(solver["real"]) + 1j * np.array(solver["imag"])
                error = placement.verify_result(
                    mean, np.array(values), np.array(row), channels=plan.contacts.channels
                )
                placement.verify_trace(solver, row, inputs["law"], error)
        elif any(item is not None for item in (t, diagnostics, solvers)):
            raise ValueError("Unexpected width calculation")
        expected = (
            inputs
            | _place(inputs, t, plan.generation.radius)
            | dict(T=t, diagnostics=diagnostics, solvers=solvers)
        )
        if digest(expected) != digest(b):
            raise ValueError("Inconsistent physical probes")
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Invalid probe binding") from error
