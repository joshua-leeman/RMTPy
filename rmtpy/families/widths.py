import numpy as np

from .. import contacts, solves
from ..draws import Draw, check_input, component_digest
from ..records import Observation, WidthPlan


def intensities(vectors, plan):
    """Project closed eigenvectors onto the selected physical contact columns.

    For eigenvector u and column W_a return |m u†W_a|² in E. Axes follow
    multiplier, selected state and selected channel order. For a total, sum
    intensities across all channels after this step. Nonfinite selected widths or
    requested totals raise FloatingPointError.
    """
    start = plan.states[0]
    stop = start + len(plan.states)
    states = (
        slice(start, stop) if plan.states == tuple(range(start, stop)) else plan.states
    )
    selected = vectors[:, states]
    amplitudes = contacts.project(selected, plan.contacts)[:, plan.channels]
    with np.errstate(over="raise", invalid="raise"):
        scaled = np.asarray(plan.multipliers)[:, None, None] * amplitudes.astype(
            np.complex128, copy=False
        )
        intensity = np.abs(scaled) ** 2
        if not np.isfinite(intensity).all() or (
            plan.totals and not np.isfinite(intensity.sum(axis=-1)).all()
        ):
            raise FloatingPointError("Nonfinite partial or total width")
    return intensity


def measure(draw: Draw, *, plan: WidthPlan, workspace=None) -> Observation:
    if not isinstance(plan, WidthPlan) or workspace is not None:
        raise ValueError("Require a bound width plan and owned buffers")
    check_input(draw, plan)
    matrix = draw.matrix
    scale = float(np.abs(matrix).max())
    solved = solves.eigensystem(matrix, vectors=True)
    reason = solved.reason
    if reason == "ok":
        energies = (solved.energies if draw.levels is None else draw.levels).astype(float)
        try:
            intensity = intensities(solved.vectors, plan)
        except FloatingPointError:
            reason = "projection"
    if reason != "ok":
        energies = np.full(plan.dimension, np.nan)
        intensity = np.full(plan.intensity_shape, np.nan)
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=energies,
        key_digest=component_digest(draw.key),
        status=solved.status,
        reason=reason,
        scale=scale,
        intensity=intensity,
        coefficient_fingerprint=draw.coefficient_fingerprint,
        frame_digest=component_digest(draw.frame_key)
        if draw.frame_key is not None
        else None,
        frame_fingerprint=draw.frame_fingerprint,
    )


def validate(row: Observation, plan: WidthPlan):
    values = row.intensity
    if (
        values is None
        or values.shape != plan.intensity_shape
        or values.dtype != np.float64
        or row.residual is not None
    ):
        raise ValueError("Missing or malformed intensity row")
    if not row.valid:
        if not np.isnan(values).all():
            raise ValueError("Failed solve contributed intensities")
        return
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (plan.totals and not np.isfinite(values.sum(axis=-1)).all())
    ):
        raise ValueError("Invalid partial or total width")
    norms = np.asarray(plan.contacts.norms, dtype=float)[list(plan.channels)]
    strengths = np.asarray(plan.multipliers)
    if (values[strengths == 0] != 0).any():
        raise ValueError("Nonzero width at zero coupling")
    expected = np.abs(strengths[:, None] * norms)
    observed = np.linalg.norm(np.sqrt(values), axis=1)
    allowance = 64 * plan.dimension * np.finfo(plan.generation.precision).eps * expected
    if (observed > expected + allowance).any() or (
        len(plan.states) == plan.dimension and (observed < expected - allowance).any()
    ):
        raise ValueError("Physical channel norm disagrees with intensity sum")
