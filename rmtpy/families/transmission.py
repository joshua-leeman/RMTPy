import numpy as np

from .. import contacts, solves
from ..draws import Draw, check_input, component_digest
from ..records import AmplitudePlan, Observation, SweepPlan

EVIDENCE = (
    "reason",
    "route",
    "fallback",
    "equations",
    "status",
    "dimension",
    "reciprocal_condition",
    "residual",
    "optical_residual",
    "open_residual",
    "refined_entries",
    "contraction_scale",
)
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
)
ROUTES = ("unavailable", "channel", "bordered", "open")


def slots(channels, pairs, columns=()):
    if any(
        len(pair) != 4 or any(type(i) is not int or not 0 <= i < channels for i in pair)
        for pair in pairs
    ):
        raise ValueError("Specify two ordered channel pairs per covariance")
    if len(set(columns)) != len(columns) or any(
        type(i) is not int or not 0 <= i < channels for i in columns
    ):
        raise ValueError("Specify distinct incoming channels")
    selected = dict.fromkeys((a, a) for a in range(channels))
    for a, b, c, f in pairs:
        selected[a, b] = selected[c, f] = None
    for b in columns:
        for a in range(channels):
            selected[a, b] = None
    return tuple(selected)


def workspace(plan):
    channels = plan.contacts.channels
    return solves.ChannelWorkspace(
        (min(plan.tile, len(plan.energies)), channels, channels), np.complex128
    )


def _reason(message):
    if not message:
        return 0
    if "Closed pole" in message:
        return REASONS.index("closed_pole")
    if "Singular" in message:
        return REASONS.index("singular")
    if "conditioning" in message or "conditioned" in message:
        return REASONS.index("conditioning")
    if any(word in message for word in ("residual", "optical", "unitarity")):
        return REASONS.index("residual")
    if any(word in message for word in ("flow", "finite", "representable")):
        return REASONS.index("range")
    return REASONS.index("solver")


def _evidence(probe):
    equation = probe.equations[-1] if probe.equations else None
    contraction = probe.contractions[0]
    reason = _reason(probe.reason)
    if equation and equation.status and equation.status > 0:
        reason = REASONS.index("singular")
    return (
        reason,
        ROUTES.index(probe.route),
        _reason(probe.fallback),
        len(probe.equations),
        equation.status if equation else None,
        equation.dimension if equation else None,
        equation.reciprocal_condition if equation else None,
        equation.residual if equation else None,
        probe.optical_residual,
        probe.open_residual,
        contraction.refined_entries,
        contraction.scale,
    )


def _positions(values):
    positions = {}
    for i, value in enumerate(values):
        positions.setdefault(value, []).append(i)
    return positions


def _destinations(plan):
    if isinstance(plan, SweepPlan):
        positions = _positions(plan.requests)
        destinations = {}
        for (m, z), indices in positions.items():
            destinations.setdefault(z, {})[m] = np.unravel_index(
                indices, plan.amplitude_shape[:-1]
            )
        return destinations
    strengths = _positions(map(abs, plan.multipliers))
    return {
        z: {m: np.ix_(rows, indices) for m, rows in strengths.items()}
        for z, indices in _positions(plan.energies).items()
    }


def _measure(levels, projected, plan, work, amplitudes, evidence):
    if work is None:
        work = workspace(plan)
    if work.shape[1:] != (plan.contacts.channels,) * 2 or work.dtype != np.complex128:
        raise ValueError("Require a matching binary64 channel workspace")
    destinations = _destinations(plan)
    energies = tuple(destinations)
    probes = np.array(tuple(energies))
    outgoing, incoming = np.array(plan.slots).T
    for start in range(0, len(probes), work.shape[0]):
        tile = probes[start : start + work.shape[0]]
        reaction = solves.reactions(levels, projected, energies=tile, workspace=work)
        for m in dict.fromkeys(map(abs, plan.multipliers)):
            if not any(m in destinations[z] for z in tile):
                continue
            factor = m
            scaled = reaction
            if m and not 2.0**-500 <= m <= 2.0**500:
                factor = 1.0
                scaled = solves.reactions(
                    levels, projected.astype(complex) * m, energies=tile, workspace=work
                )
            for i, energy in enumerate(tile):
                if m not in destinations[energy]:
                    continue
                destination = destinations[energy][m]
                try:
                    S = solves.amplitudes(
                        scaled[i : i + 1], multiplier=factor, workspace=work
                    )
                except solves.ResponseError as failure:
                    probe = failure.diagnostics[-1]
                else:
                    if (
                        S.shape != (1, *work.shape[1:])
                        or S.dtype != work.dtype
                        or not np.isfinite(S).all()
                    ):
                        raise ValueError("Malformed physical scattering matrix")
                    probe = work.diagnostics[0]
                    amplitudes[destination] = S[0, outgoing, incoming]
                evidence[destination] = _evidence(probe)


def measure(draw: Draw, *, plan: AmplitudePlan, workspace=None) -> Observation:
    if not isinstance(plan, AmplitudePlan):
        raise ValueError("Expected a transmission plan")
    check_input(draw, plan)
    scale = float(np.abs(draw.matrix).max())
    solved = solves.eigensystem(draw.matrix.copy(order="F"), vectors=True)
    amplitudes = np.full(plan.amplitude_shape, complex(np.nan, np.nan))
    evidence = np.full(plan.evidence_shape, np.nan)
    levels = np.full(plan.dimension, np.nan)
    reason = solved.reason
    if reason != "ok":
        evidence[..., :2] = REASONS.index("eigensystem"), 0
    else:
        try:
            with np.errstate(over="raise", invalid="raise"):
                projected = contacts.project(solved.vectors, plan.contacts)
        except FloatingPointError:
            reason = "projection"
            evidence[..., :2] = REASONS.index(reason), 0
        else:
            levels = (solved.energies if draw.levels is None else draw.levels).astype(
                float
            )
            _measure(levels, projected, plan, workspace, amplitudes, evidence)
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=levels,
        key_digest=component_digest(draw.key),
        status=solved.status,
        reason=reason,
        scale=scale,
        amplitudes=amplitudes,
        evidence=evidence,
        coefficient_fingerprint=draw.coefficient_fingerprint,
        frame_digest=component_digest(draw.frame_key)
        if draw.frame_key is not None
        else None,
        frame_fingerprint=draw.frame_fingerprint,
    )


def validate(row: Observation, plan: AmplitudePlan):
    S, evidence = row.amplitudes, row.evidence
    if (
        S is None
        or S.shape != plan.amplitude_shape
        or S.dtype != np.complex128
        or evidence is None
        or evidence.shape != plan.evidence_shape
        or evidence.dtype != np.float64
        or row.residual is not None
    ):
        raise ValueError("Missing or malformed transmission row")
    reason, route, fallback, count, status, size, condition, residual, optical = (
        np.moveaxis(evidence[..., :9], -1, 0)
    )
    valid = reason == 0
    if (
        not np.isfinite(S[valid]).all()
        or not np.isnan(S[~valid].real).all()
        or not np.isnan(S[~valid].imag).all()
    ):
        raise ValueError("Amplitude validity disagrees with diagnostics")
    if not row.valid:
        failure = "projection" if row.reason == "projection" else "eigensystem"
        if (
            np.any(reason != REASONS.index(failure))
            or route.any()
            or not np.isnan(evidence[..., 2:]).all()
        ):
            raise ValueError("Failed draw contributed a channel calculation")
        return
    eps = np.finfo(float).eps
    c = plan.contacts.channels
    lossless = not isinstance(plan, SweepPlan) or plan.binding["shift"] == 0
    if (
        not np.isin(reason, (0, 3, 4, 5, 6, 7)).all()
        or not np.isin(route, (1, 2, 3)).all()
        or not np.isin(fallback, (0, 3, 4, 5, 6, 7, 8)).all()
        or not np.isin(count, (0, 1, 2)).all()
        or np.any((route == 1) != (fallback == 0))
        or np.any(valid & ((status != 0) | (count < 1)))
        or not np.isfinite(evidence[valid, :8]).all()
        or np.any(valid & (lossless | (route != 1)) & ~np.isfinite(optical))
        or np.any(valid & ((size < 1) | (size > plan.dimension + c)))
        or np.any(valid & (condition <= size * eps))
        or np.any(
            valid & (route == 1) & ((condition <= eps**0.25) | (size != c) | (count != 1))
        )
        or np.any(valid & (route == 3) & (size != plan.dimension))
        or np.any(valid & (route == 2) & ~(evidence[..., 9] <= 32 * plan.dimension * eps))
        or np.any(
            ~np.isfinite(evidence[..., 10])
            | (evidence[..., 10] < 0)
            | (evidence[..., 10] > c * c)
        )
        or np.any(valid & ((residual < 0) | (residual > 32 * size * eps)))
        or np.any(
            valid & ((optical < 0) | (optical > 128 * max(plan.dimension, c) * eps))
        )
    ):
        raise ValueError("Invalid channel solve evidence")
    for settings in _destinations(plan).values():
        for indices in settings.values():
            for data in (S, evidence):
                selected = data[indices].reshape(-1, data.shape[-1])
                if len(selected) > 1 and not np.array_equal(
                    selected, np.broadcast_to(selected[0], selected.shape), equal_nan=True
                ):
                    raise ValueError("Inconsistent repeated measurement")
    zero = valid & (
        np.asarray(plan.multipliers).reshape((-1,) + (1,) * (valid.ndim - 1)) == 0
    )
    if np.any(S[zero] != np.array([a == b for a, b in plan.slots])):
        raise ValueError("Nontrivial scattering at zero opening")
    columns = [[] for _ in range(c)]
    for i, (_, incoming) in enumerate(plan.slots):
        columns[incoming].append(i)
    for column in columns:
        norm = np.sum(abs(S[..., column]) ** 2, axis=-1)
        tolerance = 256 * max(plan.dimension, c) * eps
        if np.any(norm > 1 + tolerance) or (
            lossless and len(column) == c and np.any(norm < 1 - tolerance)
        ):
            raise ValueError("Inconsistent lossless flux")
