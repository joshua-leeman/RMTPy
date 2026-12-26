import numpy as np

from . import solves
from .families.resonances import coordinates

REASONS = (
    "verified",
    "unsupported",
    "one_sided",
    "disagreement",
    "divergence",
    "inconclusive",
    "side_solve",
    "analytic_mismatch",
)
DERIVATION = "One visible diagonal level h with width g = |B|². The visible Gram value g / ((E-h)² + g²/4) extends continuously across a decoupled level."


def verdict(offsets, sides, *, candidate, supported=True):
    if not supported:
        return "unsupported"
    offsets, sides = np.asarray(offsets), np.asarray(sides)
    if (
        offsets.shape != sides.shape
        or offsets.dtype.kind not in "fiu"
        or sides.dtype.kind not in "fiu"
        or not np.isfinite(offsets).all()
    ):
        return "inconclusive"
    if not (np.any(offsets < 0) and np.any(offsets > 0)):
        return "one_sided"
    if (
        offsets.ndim != 2
        or offsets.shape[1] != 2
        or len(offsets) < 3
        or np.any(offsets[:, 0] >= 0)
        or np.any(offsets[:, 1] <= 0)
        or np.any(np.diff(abs(offsets), axis=0) >= 0)
        or not np.isfinite(sides).all()
        or not np.isfinite(candidate)
    ):
        return "inconclusive"
    magnitude = abs(sides[-3:])
    if np.any(np.all(magnitude[1:] > 2 * magnitude[:-1], axis=0)):
        return "divergence"
    scale = max(abs(candidate), np.finfo(float).tiny)
    eps = np.finfo(float).eps
    if abs(sides[-1, 0] - sides[-1, 1]) > 32 * np.sqrt(eps) * scale:
        return "disagreement"
    errors = abs(sides[-3:] - candidate)
    if np.any(errors[-1] > 16 * np.sqrt(eps) * scale) or np.any(
        np.diff(errors, axis=0) > 128 * eps * scale
    ):
        return "inconclusive"
    return "verified"


def visible_values(H, B, *, center, probes):
    levels = H.diagonal().real
    visible = np.flatnonzero(B[:, 0])
    if (
        np.array_equal(np.diag(levels), H)
        and len(visible) == 1
        and np.any((levels == center) & (B[:, 0] == 0))
    ):
        j = visible[0]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            width = abs(B[j, 0]) ** 2
            candidate = width / ((center - levels[j]) ** 2 + (width / 2) ** 2)
            analytic = width / ((probes - levels[j]) ** 2 + (width / 2) ** 2)
        return candidate, analytic
    return None


def dark_limit(H, B, *, energy, steps):
    H = coordinates(H, hamiltonian=True)
    B = coordinates(B, hamiltonian=True)
    steps = coordinates(steps)
    center = coordinates(energy)
    if (
        H.ndim != 2
        or H.shape != (len(H), len(H))
        or B.shape != (len(H), 1)
        or not np.isfinite(H).all()
        or not np.isfinite(B).all()
        or not np.array_equal(H, H.conj().T)
        or center.ndim
        or not np.isfinite(center)
        or steps.ndim != 1
        or not np.isfinite(steps).all()
        or np.any(steps <= 0)
        or not steps.size
    ):
        raise ValueError(
            "Require a Hermitian system, one physical channel and positive real steps"
        )
    H = H.astype(complex)
    B = B.astype(complex)
    steps = steps.astype(float)
    center = float(energy)
    with np.errstate(over="raise"):
        probes = center + steps[:, None] * np.array([-1.0, 1.0])
    offsets = probes - center
    sides = np.full_like(probes, np.nan)
    condition = np.full_like(probes, np.nan)
    residual = np.full_like(probes, np.nan)
    analytic = np.full_like(probes, np.nan)
    candidate = np.nan
    reason = "unsupported"
    values = visible_values(H, B, center=center, probes=probes)
    if values is not None:
        candidate, analytic = values
        for slot, z in np.ndenumerate(probes):
            try:
                solved = solves.open_response(H, B, energies=[z], delay=True)
            except solves.ResponseError as failure:
                probe = failure.diagnostics[-1]
            else:
                probe = solved.diagnostics[0]
                sides[slot] = solved.gram.item().real
            if probe.equations:
                equation = probe.equations[-1]
                condition[slot] = equation.reciprocal_condition
                residual[slot] = equation.residual
        reason = verdict(offsets, sides, candidate=candidate)
        if not np.isfinite(sides).all():
            reason = "side_solve"
        elif not candidate > 0 or not np.all(analytic > 0):
            reason = "inconclusive"
        elif not np.allclose(analytic, sides, rtol=128 * np.finfo(float).eps, atol=0):
            reason = "analytic_mismatch"
    verified = reason == "verified"
    return {
        "verified": np.asarray(verified),
        "reason": np.asarray(REASONS.index(reason)),
        "limit": np.asarray(candidate if verified else np.nan),
        "candidate": np.asarray(candidate),
        "steps": steps,
        "offsets": offsets,
        "probes": probes,
        "sides": sides,
        "analytic": analytic,
        "errors": abs(sides - candidate),
        "conditioning": condition,
        "residual": residual,
    }
