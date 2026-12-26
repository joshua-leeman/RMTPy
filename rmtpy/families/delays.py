from math import isqrt

import numpy as np
from scipy.linalg.lapack import zpptrf

from .. import contacts, solves
from ..draws import Draw, check_input, component_digest
from ..records import Observation
from .transmission import ROUTES, _positions

REASONS = (
    "ok",
    "eigensystem",
    "projection",
    "singular",
    "conditioning",
    "residual",
    "range",
    "solver",
    "closed_pole",
    "skew",
    "cancellation",
    "negative_mode",
)
EQUATIONS = ("left", "right", "internal", "bordered")
ATTEMPT = ("equation", "dimension", "status", "reciprocal_condition", "residual")
EVIDENCE = (
    "reason",
    "route",
    "fallback",
    "energy",
    "equations",
    "skew",
    "cancellation",
    "optical_residual",
    "open_residual",
    "internal_scale",
    "K_scale",
    "K_refined",
    "K2_scale",
    "K2_refined",
    "packing_skew",
    *(f"{name}_{n}" for n in range(1, 4) for name in ATTEMPT),
)


def pack(Q):
    Q = np.asarray(Q)
    if (
        Q.ndim < 2
        or not (c := Q.shape[-1])
        or Q.shape[-2] != c
        or Q.dtype.kind not in "fiuc"
    ):
        raise ValueError("Require square channel matrices")
    tolerance = 128 * c * np.finfo(np.result_type(Q.dtype, np.float32)).eps
    size = abs(Q).max(axis=(-2, -1))
    skew = abs(Q - Q.swapaxes(-1, -2).conj()).max(axis=(-2, -1))
    if not np.isfinite(Q).all() or np.any(skew > tolerance * size):
        raise ValueError("Require finite Hermitian channel matrices")
    return _pack_hermitian(Q)


def _pack_hermitian(Q):
    c = Q.shape[-1]
    result = np.empty((*Q.shape[:-2], c * c), dtype=Q.real.dtype)
    result[..., :c] = Q.diagonal(axis1=-2, axis2=-1).real
    a, b = np.triu_indices(c, 1)
    upper = Q[..., a, b]
    result[..., c::2] = upper.real
    result[..., c + 1 :: 2] = upper.imag
    return result


def unpack(packed):
    packed = np.asarray(packed)
    if packed.ndim == 0 or packed.dtype.kind not in "fiu":
        raise ValueError("Require packed real coordinates")
    c = isqrt(packed.shape[-1])
    if not c or c * c != packed.shape[-1]:
        raise ValueError("Expected C squared entries per probe")
    Q = np.empty(
        (*packed.shape[:-1], c, c), dtype=np.result_type(packed.dtype, np.complex64)
    )
    channels = np.arange(c)
    Q[..., channels, channels] = packed[..., :c]
    a, b = np.triu_indices(c, 1)
    Q[..., a, b] = packed[..., c::2] + 1j * packed[..., c + 1 :: 2]
    Q[..., b, a] = Q[..., a, b].conj()
    return Q


def workspace(plan):
    channels = plan.contacts.channels
    return solves.ChannelWorkspace(
        (min(plan.tile, len(plan.energies)), channels, channels), np.complex128
    )


def _reason(message):
    if not message:
        return 0
    for fragment, reason in (
        ("Closed pole", "closed_pole"),
        ("Singular", "singular"),
        ("skew", "skew"),
        ("delay modes", "negative_mode"),
        ("cancellation", "cancellation"),
        ("delay product", "cancellation"),
        ("condition", "conditioning"),
        ("residual", "residual"),
        ("optical", "residual"),
        ("flow", "range"),
        ("representable", "range"),
        ("finite", "range"),
    ):
        if fragment in message:
            return REASONS.index(reason)
    return REASONS.index("solver")


def _evidence(probe, skew, energy, coordinate_fallback):
    reason = _reason(probe.reason)
    if reason and probe.equations and (probe.equations[-1].status or 0) > 0:
        reason = REASONS.index("singular")
    record = np.full(len(EVIDENCE), np.nan)
    record[:10] = (
        reason,
        ROUTES.index(probe.route),
        REASONS.index("range") if coordinate_fallback else _reason(probe.fallback),
        energy,
        len(probe.equations),
        probe.skew,
        probe.cancellation,
        probe.optical_residual,
        probe.open_residual,
        probe.internal_scale,
    )
    for i, term in enumerate(probe.contractions[:2]):
        record[10 + 2 * i : 12 + 2 * i] = term.scale, term.refined_entries
    record[14] = skew
    attempts = record[15:].reshape(-1, len(ATTEMPT))
    for i, equation in enumerate(probe.equations):
        attempts[i] = (
            EQUATIONS.index(equation.name),
            equation.dimension,
            equation.status,
            equation.reciprocal_condition,
            equation.residual,
        )
    return record


def _point(H, W, energy, strength, pair, work, *, coordinate_fallback=False):
    try:
        if pair is None:
            direct = solves.open_response(
                H, W, energies=[energy], delay=True, multiplier=strength
            )
            Q, probe = direct.gram[0], direct.diagnostics[0]
        else:
            Q = solves.wigner_smith(pair, multiplier=strength, workspace=work)[0]
            probe = work.diagnostics[0]
    except solves.ResponseError as error:
        return np.nan, _evidence(error.diagnostics[-1], None, energy, coordinate_fallback)
    if Q.shape != work.shape[1:] or Q.dtype != work.dtype or not np.isfinite(Q).all():
        raise ValueError("Invalid physical Wigner–Smith matrix")
    size = abs(Q).max()
    skew = abs(Q - Q.conj().T).max() / size if size else 0.0
    if skew > 128 * len(Q) * np.finfo(float).eps:
        probe.reason = "Excess packing skew"
    elif np.any(Q.diagonal().real < 0):
        probe.reason = "Invalid delay modes"
    elif strength and np.any((Q.diagonal().real == 0) & (W.norms > 0)):
        probe.reason = "Delay underflow"
    return (np.nan if probe.reason else _pack_hermitian(Q)), _evidence(
        probe, skew, energy, coordinate_fallback
    )


def _measure(H, levels, projected, plan, work, packed, evidence, *, origin):
    if work is None:
        work = workspace(plan)
    if (
        work.shape[1:] != (plan.contacts.channels,) * 2
        or work.dtype != np.complex128
        or work.shape[0] > plan.tile
    ):
        raise ValueError("Require a matching bounded binary64 channel workspace")
    slots = _positions(plan.energies)
    strengths = _positions(map(abs, plan.multipliers))
    probes = np.array(tuple(slots))
    if origin:
        with np.errstate(over="ignore"):
            relative = probes - origin
            exact = np.isfinite(relative) & (relative + origin == probes)
        for energy in probes[~exact]:
            for m, rows in strengths.items():
                destination = np.ix_(rows, slots[energy])
                packed[destination], evidence[destination] = _point(
                    H, plan.contacts, energy, m, None, work, coordinate_fallback=True
                )
        probes = probes[exact]
    for start in range(0, len(probes), work.shape[0]):
        tile = probes[start : start + work.shape[0]]
        coordinates = tile - origin if origin else tile
        reaction = None
        if plan.route == "auto":
            reaction = solves.reactions(
                levels, projected, energies=coordinates, workspace=work, derivative=True
            )
        for m, rows in strengths.items():
            factor, scaled = m, reaction
            if reaction is not None and m and not 2.0**-500 <= m <= 2.0**500:
                factor = 1.0
                scaled = solves.reactions(
                    levels,
                    projected * m,
                    energies=coordinates,
                    workspace=work,
                    derivative=True,
                )
            for i, energy in enumerate(tile):
                destination = np.ix_(rows, slots[energy])
                pair = None if scaled is None else scaled[i : i + 1]
                packed[destination], evidence[destination] = _point(
                    H, plan.contacts, energy, factor, pair, work
                )


def _common_origin(plan):
    H = plan.fixed_matrix
    if H is None or plan.route != "auto":
        return 0.0
    diagonal = H.diagonal().real
    origin = diagonal[abs(diagonal).argmin()]
    if (
        not origin
        or np.any(np.signbit(diagonal) != np.signbit(origin))
        or abs(diagonal).max() / 2 > abs(origin)
        or np.count_nonzero(H) == len(H)
    ):
        return 0.0
    return float(origin)


def measure(draw: Draw, *, plan, workspace=None) -> Observation:
    from ..records import DelayPlan

    if not isinstance(plan, DelayPlan):
        raise ValueError("Expected a delay plan")
    check_input(draw, plan)
    H = draw.matrix
    scale = float(np.abs(H).max())
    reduced = plan.route == "auto"
    origin = _common_origin(plan)
    matrix = H.copy(order="F")
    if origin:
        matrix[np.diag_indices(len(H))] -= origin
    solved = solves.eigensystem(matrix, vectors=reduced)
    del matrix
    packed = np.full(plan.packed_shape, np.nan)
    evidence = np.full(plan.evidence_shape, np.nan)
    levels = np.full(plan.dimension, np.nan)
    reason = solved.reason
    if reason == "ok":
        try:
            projected = None
            if plan.route == "auto":
                with np.errstate(over="raise", invalid="raise"):
                    projected = contacts.project(solved.vectors, plan.contacts).astype(
                        complex, copy=False
                    )
        except FloatingPointError:
            reason = "projection"
        else:
            levels = (solved.energies if draw.levels is None else draw.levels).astype(
                float
            )
            _measure(
                H, levels, projected, plan, workspace, packed, evidence, origin=origin
            )
            if origin:
                with np.errstate(over="ignore"):
                    levels += origin
                if not np.isfinite(levels).all():
                    raise ValueError("Absolute fixed levels exceed binary64 range")
    if reason != "ok":
        evidence[..., :2] = (
            REASONS.index("projection" if reason == "projection" else "eigensystem"),
            0,
        )
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=levels,
        key_digest=component_digest(draw.key),
        status=solved.status,
        reason=reason,
        scale=scale,
        packed=packed,
        evidence=evidence,
        coefficient_fingerprint=draw.coefficient_fingerprint,
        frame_digest=component_digest(draw.frame_key)
        if draw.frame_key is not None
        else None,
        frame_fingerprint=draw.frame_fingerprint,
    )


def _validate_point(point, values, plan, *, coordinate_fallback):
    reason, route, fallback, _, count, skew, cancellation, optical, residual = point[:9]
    attempts = point[15:].reshape(-1, len(ATTEMPT))
    if (
        reason not in (0, *range(3, len(REASONS)))
        or route not in (1, 2, 3)
        or fallback not in (0, *range(3, len(REASONS)))
        or count not in (0, 1, 2, 3)
        or (plan.route == "open" and (route != 3 or fallback or count > 1))
        or (plan.route == "auto" and route != 1 and not fallback)
        or (route == 1 and fallback and not reason)
        or not np.isnan(attempts[int(count) :]).all()
    ):
        raise ValueError("Inconsistent delay route")
    c = plan.contacts.channels
    d = plan.dimension
    eps = np.finfo(float).eps
    for i, (name, size, status, _rcond, _error) in enumerate(attempts[: int(count)]):
        if (
            name not in range(len(EQUATIONS))
            or not 1 <= size <= d + c
            or size != int(size)
            or (name < 2 and (size != c or name != i))
            or (name == 2 and size != d)
            or (name == 3 and size < c)
            or (name >= 2 and i != count - 1)
            or (
                not np.isnan(status)
                and (not np.isfinite(status) or status != int(status))
            )
        ):
            raise ValueError("Invalid delay equation")
    if coordinate_fallback and (
        route != 3 or fallback != REASONS.index("range") or count > 1
    ):
        raise ValueError("Missing pointwise recovery of an unrepresentable shifted probe")
    if plan.route == "open" or coordinate_fallback:
        if not np.isnan(point[10:14]).all():
            raise ValueError("Explicit open solve used reaction data")
    elif any(n not in range(c * c + 1) for n in point[11:14:2]):
        raise ValueError("Invalid reaction refinement")
    if reason:
        if not np.isnan(values).all() or reason == REASONS.index("closed_pole"):
            raise ValueError("Failed delay contributed data")
        if (
            reason == REASONS.index("singular")
            and route == 3
            and (not count or not attempts[int(count) - 1, 2] > 0)
        ):
            raise ValueError("Missing singular internal equation")
        return
    if (
        not np.isfinite(values).all()
        or np.any(values[:c] < 0)
        or not 0 <= point[14] <= 128 * c * eps
        or not count
    ):
        raise ValueError("Invalid packed delay")
    if route == 1:
        if (
            count != 2
            or not np.array_equal(attempts[:2, 0], [0, 1])
            or not 0 <= skew <= 128 * c * eps
            or not 0 <= cancellation * eps <= eps ** (2 / 3)
            or any(
                not (0 <= scale < np.inf or (np.isnan(scale) and refined > 0))
                for scale, refined in point[10:14].reshape(2, 2)
            )
        ):
            raise ValueError("Invalid channel delay evidence")
        successful = attempts[:2]
    else:
        successful = attempts[int(count) - 1 : int(count)]
        if (
            successful[0, 0] != (2 if route == 3 else 3)
            or not 0 <= optical <= 128 * max(c, d) * eps
            or (route == 2 and not 0 <= residual <= 32 * d * eps)
        ):
            raise ValueError("Invalid open delay evidence")
    for _, size, status, rcond, error in successful:
        if (
            status != 0
            or not size * eps < rcond <= 1 + 128 * size * eps
            or not 0 <= error <= 32 * size * eps
        ):
            raise ValueError("Invalid delay solve evidence")


def _check_gram(values, c, diagonal):
    scale = abs(values).max()
    if not scale:
        return
    lower = np.empty(len(diagonal), complex)
    normalized = values / scale
    lower[diagonal] = normalized[:c] + 128 * c * np.finfo(float).eps * max(
        1.0, normalized[:c].sum()
    )
    lower[~diagonal] = normalized[c::2] - 1j * normalized[c + 1 :: 2]
    _, status = zpptrf(c, lower, lower=1, overwrite_ap=True)
    if status != 0:
        raise ValueError("Packed delay violates the positive Gram condition")


def validate(row: Observation, plan):
    packed, evidence = row.packed, row.evidence
    if (
        packed is None
        or packed.shape != plan.packed_shape
        or packed.dtype != np.float64
        or evidence is None
        or evidence.shape != plan.evidence_shape
        or evidence.dtype != np.float64
        or row.residual is not None
    ):
        raise ValueError("Missing or malformed delay data")
    if not row.valid:
        failure = "projection" if row.reason == "projection" else "eigensystem"
        if (
            not np.isnan(packed).all()
            or not np.isnan(evidence[..., 2:]).all()
            or np.any(evidence[..., :2] != (REASONS.index(failure), 0))
        ):
            raise ValueError("Failed draw contributed a delay measurement")
        return
    c = plan.contacts.channels
    diagonal = np.zeros(c * (c + 1) // 2, dtype=bool)
    column_lengths = np.arange(c, 0, -1)
    diagonal[np.cumsum(column_lengths) - column_lengths] = True
    origin = _common_origin(plan)
    for i, strength in enumerate(plan.multipliers):
        for j, energy in enumerate(plan.energies):
            point = evidence[i, j]
            values = packed[i, j]
            if point[3] != energy:
                raise ValueError("Mismatched physical probe")
            _validate_point(
                point,
                values,
                plan,
                coordinate_fallback=(energy - origin) + origin != energy,
            )
            if point[0]:
                continue
            if c > 1:
                _check_gram(values, c, diagonal)
            if (not strength or not np.any(plan.contacts.norms)) and values.any():
                raise ValueError("Nonzero delay with zero opening")
    for axis, grid in enumerate((map(abs, plan.multipliers), plan.energies)):
        for slots in _positions(grid).values():
            for slot in slots[1:]:
                for data in (packed, evidence):
                    if not np.array_equal(
                        data.take(slot, axis=axis),
                        data.take(slots[0], axis=axis),
                        equal_nan=True,
                    ):
                        raise ValueError("Inconsistent repeated delay")
