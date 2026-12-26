from math import hypot, sqrt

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
    "sensitivity",
    "recovery",
    "response_scale",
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
    "sensitive",
    "size_limit",
)
RECOVERY = ("reduced", "physical", "exact", "unresolved")
_SCREEN = sqrt(np.finfo(float).eps) / 32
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
    if message == "size_limit":
        return REASONS.index(message)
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


def _evidence(probe, sensitivity, recovery, response_scale=None):
    equation = probe.equations[-1] if probe.equations else None
    contraction = probe.contractions[0] if probe.contractions else None
    reason = _reason(probe.reason)
    if equation and equation.status and equation.status > 0:
        reason = REASONS.index("singular")
    return (
        reason,
        ROUTES.index(probe.route),
        REASONS.index("sensitive") if recovery else _reason(probe.fallback),
        len(probe.equations),
        equation.status if equation else None,
        equation.dimension if equation else None,
        equation.reciprocal_condition if equation else None,
        equation.residual if equation else None,
        probe.optical_residual,
        probe.open_residual,
        contraction.refined_entries if contraction else None,
        contraction.scale if contraction else None,
        sensitivity,
        recovery,
        response_scale,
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


def _resolution(plan):
    return max(_SCREEN, 16 * float(np.finfo(plan.generation.precision).eps))


def _sensitivity(levels, plan, destinations):
    eps = float(np.finfo(plan.generation.precision).eps)
    rounding = 4 * len(levels) * eps
    scale = float(abs(levels).max())
    norm = hypot(*plan.contacts.norms)
    scores = {}
    for z, strengths in destinations.items():
        with np.errstate(over="ignore"):
            distance = float(abs(z - levels).min())
        displacement = rounding * max(scale, abs(complex(z)))
        for m in strengths:
            if not m or not norm:
                score = 0.0
            elif distance <= displacement:
                score = 1.0
            else:
                ratio = norm * m / sqrt(distance - displacement)
                score = min(
                    1.0,
                    ratio * ratio * (displacement / distance + rounding * (2 + rounding)),
                )
            scores[z, m] = score
    return scores


def _direct_error(d, c, magnitude):
    return 8 * max(d, c) * np.finfo(float).eps * (1 + magnitude) * (1 + magnitude)


def _physical(H, frame, contacts, energy, m, sensitivity):
    d, c = len(H), contacts.channels
    bounded = max(d, c) <= solves.EXACT_SIZE
    if sensitivity < 1 or not bounded:
        W = contacts.matrix
        if frame is None:
            matrix = H.astype(np.result_type(H, np.float64), copy=False)
        else:
            matrix = np.diag(H)
            W = frame.conj().T @ W.astype(complex, copy=False)
        try:
            direct = solves.open_response(matrix, W, energies=[energy], multiplier=m)
        except solves.ResponseError:
            pass
        else:
            probe = direct.diagnostics[0]
            equation = probe.equations[0]
            magnitude = (
                float(contacts.norms.max())
                * m
                * sqrt(float(direct.gram[0].diagonal().real.max()))
            )
            with np.errstate(over="ignore"):
                error = _direct_error(d, c, magnitude)
            if error <= _SCREEN * equation.reciprocal_condition:
                return direct.amplitudes[0], _evidence(probe, sensitivity, 1, magnitude)

    probe = solves.Probe(0, energy, "open", [])
    if not bounded:
        probe.reason = "size_limit"
        return None, _evidence(probe, sensitivity, 3)
    response = solves.exact_response(H, contacts.matrix, energy, m, probe, frame=frame)
    S = None
    if response is not None:
        block, _ = response
        S = block[:c, :c].astype(float) + 1j * block[c:, :c].astype(float)
    return S, _evidence(probe, sensitivity, 2)


def _measure(H, frame, levels, projected, plan, work, amplitudes, evidence):
    if work is None:
        work = workspace(plan)
    if (
        work.shape[1:] != (plan.contacts.channels,) * 2
        or work.dtype != np.complex128
        or work.shape[0] > plan.tile
    ):
        raise ValueError("Require a matching binary64 channel workspace")
    destinations = _destinations(plan)
    scores = _sensitivity(levels, plan, destinations)
    resolution = _resolution(plan)
    energies = tuple(destinations)
    probes = np.array(tuple(energies))
    outgoing, incoming = np.array(plan.slots).T
    for start in range(0, len(probes), work.shape[0]):
        tile = probes[start : start + work.shape[0]]
        reaction = None
        for m in dict.fromkeys(map(abs, plan.multipliers)):
            if not any(m in destinations[z] for z in tile):
                continue
            factor = m
            scaled = reaction
            if m and not 2.0**-500 <= m <= 2.0**500:
                factor = 1.0
                scaled = None
            for i, energy in enumerate(tile):
                if m not in destinations[energy]:
                    continue
                destination = destinations[energy][m]
                sensitivity = scores[energy, m]
                if sensitivity > resolution:
                    S, record = _physical(H, frame, plan.contacts, energy, m, sensitivity)
                    evidence[destination] = record
                    if S is not None:
                        amplitudes[destination] = S[outgoing, incoming]
                    continue
                if scaled is None:
                    columns = projected if factor == m else projected.astype(complex) * m
                    scaled = solves.reactions(
                        levels, columns, energies=tile, workspace=work
                    )
                    if factor == m:
                        reaction = scaled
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
                evidence[destination] = _evidence(probe, sensitivity, 0)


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
            H = draw.matrix if draw.levels is None else levels
            frame = None if draw.levels is None else solved.vectors
            _measure(H, frame, levels, projected, plan, workspace, amplitudes, evidence)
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
    sensitivity, recovery, magnitude = np.moveaxis(evidence[..., -3:], -1, 0)
    ordinary = recovery == 0
    direct = recovery == 1
    exact = recovery == 2
    unresolved = recovery == 3
    bounded = max(plan.dimension, c) <= solves.EXACT_SIZE
    singular = reason == REASONS.index("singular")
    if (
        not np.isin(recovery, np.arange(len(RECOVERY))).all()
        or np.any((sensitivity > _resolution(plan)) != ~ordinary)
        or np.any((fallback == REASONS.index("sensitive")) != ~ordinary)
        or np.any(~ordinary & (route != ROUTES.index("open")))
        or np.any(~ordinary & (size != plan.dimension) & ~unresolved)
        or not np.isnan(evidence[~ordinary, 10:12]).all()
        or np.any(unresolved != (reason == REASONS.index("size_limit")))
        or np.any(unresolved & (bounded | (count != 0)))
        or not np.isnan(evidence[unresolved, 4:10]).all()
        or np.any(direct & (~valid | (bounded & (sensitivity >= 1))))
        or not np.isnan(magnitude[~direct]).all()
        or not np.isnan(evidence[direct, 9]).all()
        or not np.all(magnitude[direct] >= 0)
        or np.any(
            _direct_error(plan.dimension, c, magnitude[direct])
            > _SCREEN * condition[direct]
        )
        or np.any((exact | direct) & (count != 1))
        or np.any(exact & (not bounded))
        or np.any(exact & ~(valid | singular))
        or np.any(
            exact
            & valid
            & (
                (residual != 0)
                | (optical != 0)
                | (evidence[..., 9] != 0)
                | (condition < 0)
            )
        )
        or np.any(
            exact
            & singular
            & ~(
                (status >= 1)
                & (status <= 2 * plan.dimension)
                & (status == np.floor(status))
            )
        )
        or not np.isnan(evidence[exact & singular, 6:10]).all()
    ):
        raise ValueError("Inconsistent physical recovery evidence")
    lossless = not isinstance(plan, SweepPlan) or plan.binding["shift"] == 0
    if (
        not np.isin(reason, (0, 3, 4, 5, 6, 7, 10)).all()
        or not np.isin(route, (1, 2, 3)).all()
        or not np.isin(fallback, (0, 3, 4, 5, 6, 7, 8, 9)).all()
        or not np.isin(count, (0, 1, 2)).all()
        or np.any((route == 1) != (fallback == 0))
        or np.any(valid & ((status != 0) | (count < 1)))
        or not np.isfinite(evidence[valid, :8]).all()
        or np.any(valid & (lossless | (route != 1)) & ~np.isfinite(optical))
        or np.any(valid & ((size < 1) | (size > plan.dimension + c)))
        or np.any(valid & (condition > 1 + 32 * size * eps))
        or np.any(valid & ~exact & (condition <= size * eps))
        or np.any(
            valid & (route == 1) & ((condition <= eps**0.25) | (size != c) | (count != 1))
        )
        or np.any(valid & (route == 3) & (size != plan.dimension))
        or np.any(valid & (route == 2) & ~(evidence[..., 9] <= 32 * plan.dimension * eps))
        or np.any(
            ~np.isfinite(evidence[ordinary, 10])
            | (evidence[ordinary, 10] < 0)
            | (evidence[ordinary, 10] > c * c)
        )
        or np.any(valid & ((residual < 0) | (residual > 32 * size * eps)))
        or np.any(
            valid & ((optical < 0) | (optical > 128 * max(plan.dimension, c) * eps))
        )
    ):
        raise ValueError("Invalid channel solve evidence")
    destinations = _destinations(plan)
    scores = _sensitivity(row.energies, plan, destinations)
    for energy, settings in destinations.items():
        for m, indices in settings.items():
            if not np.all(sensitivity[indices] == scores[energy, m]):
                raise ValueError("Invalid scattering sensitivity")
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


def probe_counts(run):
    counts = {}
    for row in run.rows:
        reasons = row.evidence[..., 0]
        for code, reason in enumerate(REASONS[1:], 1):
            n = int(np.count_nonzero(reasons == code))
            if n:
                counts[reason] = counts.get(reason, 0) + n
        for code, method in enumerate(RECOVERY[:-1]):
            n = int(np.count_nonzero((reasons == 0) & (row.evidence[..., -2] == code)))
            if n:
                counts[method] = counts.get(method, 0) + n
    return counts


def probe_note(details):
    counts = details.get("probe_counts", {})
    events = [
        f"{count} {name.replace('_', ' ')}"
        for name, count in sorted(counts.items())
        if name != "reduced"
    ]
    return "\nParent probes · " + ", ".join(events) if events else ""


def _support(run, kind):
    valid = np.stack([row.evidence[..., 0] == 0 for row in run.rows])
    if kind == "enhancement":
        return valid[:, :, run.plan.gaps.index(0.0), 0]
    if kind == "correlations":
        return valid.all(axis=-1)
    return valid


def validate_support(run, result, reference):
    def check(field, expected, repeats=None):
        if repeats is not None:
            expected = np.broadcast_to(expected[..., None], (*expected.shape, repeats))
        actual = result.values.get(field)
        if (
            actual is None
            or actual.dtype.kind not in "iu"
            or not np.array_equal(actual, expected)
        ):
            raise ValueError(f"Inconsistent scattering support for {field}")

    def check_groups(prefix, mask, repeats=None):
        labels = np.where(mask, (mask.cumsum(axis=0) - 1) % groups, -1)
        quotient, extra = divmod(mask.sum(axis=0), groups)
        order = np.arange(groups).reshape((groups,) + (1,) * quotient.ndim)
        check(prefix + "labels", labels, repeats)
        check(prefix + "sizes", quotient + (order < extra), repeats)

    valid = _support(run, result.kind)
    if result.retained != np.count_nonzero(valid.reshape(len(valid), -1).any(axis=1)):
        raise ValueError("Inconsistent scattering draw support")
    settings = result.details
    ordered = isinstance(run.plan, SweepPlan)
    repeats = None
    if ordered:
        groups = settings["groups"]
        if (
            type(groups) is not int
            or groups < 3
            or groups != result.values["sizes"].shape[0]
        ):
            raise ValueError("Inconsistent deletion group count")
        check("groups", np.arange(len(valid)) % groups)
        repeats = len(settings["directions" if result.kind == "enhancement" else "pairs"])
        check_groups("", valid, repeats)
        if 0.0 in run.plan.gaps:
            center = (
                valid
                if result.kind == "enhancement"
                else valid[:, :, run.plan.gaps.index(0.0)]
            )
            check("center_retained", center.sum(axis=0), len(run.plan.slots))
            if "T" in result.values:
                check_groups("T_", center)
    check("retained", valid.sum(axis=0), repeats)

    contrast = settings.get("contrast")
    if contrast is None:
        if reference is not run or "reference_retained" in result.values:
            raise ValueError("Unexpected reference support")
        return
    a, b = contrast
    other = valid if reference is run else _support(reference, result.kind)
    left, right = valid[:, a], other[:, b]
    if settings["pairing"] == "matched":
        left = right = left & right
    if ordered:
        check_groups("difference_", left, repeats)
        check_groups("reference_", right, repeats)
    check(
        "difference_retained" if ordered else "delta_retained", left.sum(axis=0), repeats
    )
    check("reference_retained", right.sum(axis=0), repeats)
