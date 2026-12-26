from fractions import Fraction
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
EQUATIONS = ("left", "right", "internal", "bordered", "exact_internal")
_SENSITIVITY = 32 * np.sqrt(np.finfo(float).eps)
_EXACT_SIZE = 16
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


def equation_names(evidence):
    exact = EQUATIONS.index("exact_internal")
    if np.any(evidence[..., EVIDENCE.index("equation_2")] == exact):
        return EQUATIONS
    return EQUATIONS[:exact]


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


def _real_block(matrix):
    rational = np.vectorize(Fraction, otypes=[object])
    real = rational(matrix.real.astype(float, copy=False))
    imag = rational(matrix.imag.astype(float, copy=False))
    return np.block([[real, -imag], [imag, real]])


def _times_i(matrix):
    real, imag = np.split(matrix, 2)
    return np.vstack((-imag, real))


def _exact_open(H, W, energy, strength, probe):
    d, c = W.shape
    B = _real_block(W) * Fraction(strength)
    gap = Fraction(float(energy)) * np.eye(2 * d, dtype=int) - _real_block(H)
    L = gap + _times_i(B @ B.T) / 2
    augmented = np.hstack((L, B))
    bound = np.full(2 * d, Fraction(1), dtype=object)
    probe.reason = ""
    probe.optical_residual = None
    for k in range(2 * d):
        pivot = k + abs(augmented[k:, k]).argmax()
        if not augmented[pivot, k]:
            probe.equations.append(
                solves.Equation("exact_internal", d, k + 1, None, None, "rational")
            )
            probe.reason = "Singular exact internal equation"
            return None
        augmented[[k, pivot]] = augmented[[pivot, k]]
        bound[[k, pivot]] = bound[[pivot, k]]
        bound[k] /= abs(augmented[k, k])
        augmented[k] /= augmented[k, k]
        factors = augmented[:, k].copy()
        factors[k] = 0
        augmented -= factors[:, None] * augmented[k]
        bound += abs(factors) * bound[k]
    X = augmented[:, 2 * d :]
    rcond = float(1 / (abs(L).sum(axis=1).max() * bound.max()))
    residual = float(not np.array_equal(L @ X, B))
    probe.equations.append(
        solves.Equation("exact_internal", d, 0, rcond, residual, "rational")
    )
    probe.open_residual = residual
    identity = np.eye(2 * c, dtype=int)
    S = identity - _times_i(B.T @ X)
    probe.optical_residual = float(not np.array_equal(S.T @ S, identity))
    if residual or probe.optical_residual:
        probe.reason = "Failed exact open residual"
        return None
    gram = X.T @ X[:, :c]
    try:
        return gram[:c].astype(float) + 1j * gram[c:].astype(float)
    except OverflowError:
        probe.reason = "Delay overflow"
        return None


def _direct(H, W, energy, strength, *, sensitive):
    H = H.astype(np.result_type(H, np.float64), copy=False)
    try:
        direct = solves.open_response(
            H, W, energies=[energy], delay=True, multiplier=strength
        )
        probe = direct.diagnostics[0]
        if probe.equations[-1].reciprocal_condition > _SENSITIVITY:
            return direct.gram[0], probe
    except solves.ResponseError as error:
        probe = error.diagnostics[-1]
        if not sensitive or len(probe.equations) != 1:
            return None, probe
        first = probe.equations[0]
        if not (
            (first.status or 0) > 0
            or first.reciprocal_condition is not None
            and first.reciprocal_condition <= _SENSITIVITY
        ):
            return None, probe
    if max(len(H), W.channels) > _EXACT_SIZE:
        probe.reason = probe.reason or "Unresolved internal conditioning"
        return None, probe
    return _exact_open(H, W.matrix, energy, strength, probe), probe


def _point(
    H, W, energy, strength, pair, work, *, coordinate_fallback=False, sensitive=False
):
    try:
        if pair is None or sensitive:
            Q, probe = _direct(
                H, W, energy, strength, sensitive=sensitive or coordinate_fallback
            )
            if pair is not None:
                probe.contractions = pair.contractions[0]
                probe.fallback = (
                    "Closed pole"
                    if np.any(pair.energies[0] == pair.levels)
                    else "Uncertain spectral conditioning"
                )
            if Q is None:
                return np.nan, _evidence(probe, None, energy, coordinate_fallback)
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
    mixed = plan.generation.law != "Poisson" and (
        np.count_nonzero(H) > np.count_nonzero(H.diagonal())
    )
    uncertainty = max(_SENSITIVITY, 64 * np.finfo(H.dtype).eps) * abs(levels).max()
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
        sensitive = np.zeros(len(tile), dtype=bool)
        if mixed:
            with np.errstate(over="ignore"):
                sensitive = np.array(
                    [abs(z - levels).min() <= uncertainty for z in coordinates]
                )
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
                    H,
                    plan.contacts,
                    energy,
                    m if sensitive[i] else factor,
                    pair,
                    work,
                    sensitive=sensitive[i],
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


def _validate_exact(point, attempts, plan, coordinate_fallback):
    reason, route, fallback = point[:3]
    optical, residual = point[7:9]
    d = plan.dimension
    name, _, info, estimate, initial_error = attempts[0]
    _, _, status, rcond, error = attempts[1]
    if (
        route != 3
        or name != 2
        or max(d, plan.contacts.channels) > _EXACT_SIZE
        or plan.generation.law == "Poisson"
        or (
            plan.route == "auto"
            and not coordinate_fallback
            and fallback
            not in (REASONS.index("conditioning"), REASONS.index("closed_pole"))
        )
    ):
        raise ValueError("Invalid exact open route")
    if info == 0:
        if not 0 <= estimate <= _SENSITIVITY or not 0 <= initial_error <= 1:
            raise ValueError("Missing sensitive internal equation")
    elif not 1 <= info <= d or not np.isnan([estimate, initial_error]).all():
        raise ValueError("Invalid initial factorization failure")
    if status != 0:
        if (
            not 1 <= status <= 2 * d
            or reason != REASONS.index("singular")
            or not np.isnan([rcond, error, residual, optical]).all()
        ):
            raise ValueError("Invalid singular exact equation")
    elif (
        not 0 <= rcond <= 1
        or error != residual
        or error not in (0, 1)
        or optical not in (0, 1)
        or bool(error or optical) != (reason == REASONS.index("residual"))
    ):
        raise ValueError("Invalid exact open residual")


def _validate_point(point, values, plan, *, coordinate_fallback):
    reason, route, fallback, _, count, skew, cancellation, optical, residual = point[:9]
    attempts = point[15:].reshape(-1, len(ATTEMPT))
    exact = count == 2 and attempts[1, 0] == EQUATIONS.index("exact_internal")
    if (
        reason not in (0, *range(3, len(REASONS)))
        or route not in (1, 2, 3)
        or fallback not in (0, *range(3, len(REASONS)))
        or count not in (0, 1, 2, 3)
        or (plan.route == "open" and (route != 3 or fallback or count > 1 and not exact))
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
            or (name in (2, 4) and size != d)
            or (name == 3 and size < c)
            or (name >= 2 and i != count - 1 and not exact)
            or (name == 4 and not (exact and i == 1))
            or (
                not np.isnan(status)
                and (not np.isfinite(status) or status != int(status))
            )
        ):
            raise ValueError("Invalid delay equation")
    if coordinate_fallback and (
        route != 3 or fallback != REASONS.index("range") or count > 1 and not exact
    ):
        raise ValueError("Missing pointwise recovery of an unrepresentable shifted probe")
    if exact:
        _validate_exact(point, attempts, plan, coordinate_fallback)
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
    if exact:
        return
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
