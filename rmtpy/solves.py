from dataclasses import dataclass
from fractions import Fraction
from math import ulp
from time import perf_counter

import numpy as np
from scipy.linalg.lapack import cheev, dsyev, get_lapack_funcs, ssyev, zheev


class SolveError(RuntimeError):
    def __init__(self, index: int, reason: str, status: int | None):
        self.index = index
        self.reason = reason
        self.status = status
        super().__init__(index, reason, status)


@dataclass(frozen=True)
class Eigensystem:
    energies: np.ndarray
    vectors: np.ndarray | None
    status: int
    reason: str


def eigensystem(matrix: np.ndarray, *, vectors: bool) -> Eigensystem:
    dimension = len(matrix)
    solve = {"f": ssyev, "d": dsyev, "F": cheev, "D": zheev}.get(matrix.dtype.char)
    if (
        matrix.shape != (dimension, dimension)
        or dimension == 0
        or solve is None
        or not matrix.dtype.isnative
        or not matrix.flags.owndata
        or not matrix.flags.writeable
    ):
        raise ValueError("Require an owned writable native precision square matrix")
    if type(vectors) is not bool:
        raise TypeError("Request vectors with a boolean")
    if not all(np.isfinite(column).all() for column in matrix.T):
        raise ValueError("Nonfinite matrix")

    energies, columns, status = solve(
        matrix, lower=1, compute_v=int(vectors), overwrite_a=True
    )
    if type(status) is not int:
        raise ValueError("Missing LAPACK status")
    if status != 0:
        reason = "solver_status"
    elif energies.shape != (dimension,) or (vectors and columns.shape != matrix.shape):
        reason = "shape"
    elif energies.dtype != matrix.real.dtype or (
        vectors and columns.dtype != matrix.dtype
    ):
        reason = "precision"
    elif not np.isfinite(energies).all() or (
        vectors and not all(np.isfinite(column).all() for column in columns.T)
    ):
        reason = "nonfinite"
    elif np.any(energies[:-1] > energies[1:]):
        reason = "unsorted"
    else:
        return Eigensystem(energies, columns if vectors else None, status, "ok")
    return Eigensystem(
        np.full(dimension, np.nan, dtype=matrix.real.dtype), None, status, reason
    )


@dataclass(frozen=True, slots=True)
class Equation:
    name: str
    dimension: int
    status: int | None
    reciprocal_condition: float | None
    residual: float | None
    precision: str


@dataclass(frozen=True, slots=True)
class Contraction:
    name: str
    scale: float | None
    promoted: bool
    refined_entries: int
    reason: str


@dataclass(slots=True)
class Probe:
    index: int
    energy: complex | None
    route: str
    equations: list[Equation]
    reason: str = ""
    fallback: str = ""
    fallback_seconds: float = 0.0
    skew: float | None = None
    optical_residual: float | None = None
    open_residual: float | None = None
    cancellation: float | None = None
    internal_scale: float | None = None
    contractions: tuple[Contraction, ...] = ()


class ResponseError(np.linalg.LinAlgError):
    def __init__(self, diagnostics: list[Probe]):
        self.diagnostics = tuple(diagnostics)
        probe = diagnostics[-1]
        super().__init__(f"Probe {probe.index}, {probe.route}: {probe.reason}")


@dataclass(frozen=True, slots=True)
class OpenResponse:
    amplitudes: np.ndarray
    gram: np.ndarray
    diagnostics: tuple[Probe, ...]


@dataclass(frozen=True, slots=True)
class Reactions:
    K: np.ndarray
    K2: np.ndarray | None
    levels: np.ndarray
    projected: np.ndarray
    energies: np.ndarray
    contractions: tuple[tuple[Contraction, ...], ...]

    def __getitem__(self, route: slice | np.ndarray) -> Reactions:
        return Reactions(
            self.K[route],
            None if self.K2 is None else self.K2[route],
            self.levels,
            self.projected,
            self.energies[route],
            tuple(self.contractions[i] for i in np.arange(len(self.K))[route]),
        )


class ChannelWorkspace:
    def __init__(self, shape: tuple[int, int, int], dtype: np.dtype):
        if len(shape) != 3 or min(shape) <= 0 or shape[1] != shape[2]:
            raise ValueError("Require a positive probe capacity and square channels")
        self.shape = shape
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValueError("Require native complex64 or complex128")
        self.identity = np.eye(shape[1], dtype=self.dtype)
        self.resolvent = np.empty((0, 0))
        self.diagnostics: list[Probe] = []

    def reciprocals(self, levels: np.ndarray, energies: np.ndarray) -> np.ndarray:
        shape = (self.shape[0], len(levels))
        dtype = np.result_type(energies, levels)
        if self.resolvent.shape != shape or self.resolvent.dtype != dtype:
            self.resolvent = np.empty(shape, dtype=dtype)
        tile = self.resolvent[: len(energies)]
        np.subtract(energies[:, None], levels, out=tile)
        np.reciprocal(tile, out=tile)
        return tile


def _numeric(array, rank):
    values = np.asarray(array)
    if (
        values.ndim != rank
        or not values.size
        or values.dtype.kind not in "fciu"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Require a finite nonempty rank-{rank} numerical array")
    return values


def _coordinates(values, dtype):
    native = dtype if np.iscomplexobj(values) else np.empty((), dtype).real.dtype
    wide = np.complex128 if np.iscomplexobj(values) else np.float64
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for precision in (native, wide):
            coordinates = values.astype(precision)
            if coordinates.dtype == values.dtype or np.array_equal(
                coordinates.astype(values.dtype), values
            ):
                return coordinates
    raise ValueError("Unrepresentable energy or absorption in double precision")


def _probes(energies, dtype, delay):
    values = _numeric(energies, 1)
    if type(delay) is not bool or (delay and np.iscomplexobj(values)):
        raise ValueError("Require real energies for lossless delays")
    if np.any(values.imag < 0):
        raise ValueError("Require nonnegative absorption")
    return _coordinates(values, dtype)


_UNITS_PER_ONE = ulp(0.0).as_integer_ratio()[1]


def _subnormal_units(value):
    numerator, denominator = float(value).as_integer_ratio()
    return numerator * (_UNITS_PER_ONE // denominator)


def _refined_entry(levels, A, z, a, b, power, *, tiny):
    unit = _UNITS_PER_ONE
    guard = len(levels) << 32
    if tiny:
        guard *= unit**3
    energy = _subnormal_units(z.real)
    absorption = _subnormal_units(z.imag)
    real = imag = 0
    for level, left, right in zip(levels, A[:, a], A[:, b], strict=True):
        if not left or not right:
            continue
        gap = energy - _subnormal_units(level)
        p, q = _subnormal_units(left.real), _subnormal_units(left.imag)
        x, y = _subnormal_units(right.real), _subnormal_units(right.imag)
        u, v = p * x + q * y, p * y - q * x
        if power == 1:
            u, v = u * gap + v * absorption, v * gap - u * absorption
        else:
            u, v = u * unit, v * unit
        denominator = 2 * (gap * gap + absorption * absorption)
        real += (guard * u) // denominator
        imag += (guard * v) // denominator
    value = complex(real / (guard * unit), imag / (guard * unit))
    if not value and max(abs(real), abs(imag)) > len(levels):
        raise FloatingPointError("Reaction entry underflow")
    return value


def _check_contraction(matrix, scale, levels, A, z, power, probe):
    name = "K" if power == 1 else "K2"
    reason = ""
    promoted = False
    refined = 0
    single = matrix.dtype == np.complex64
    limit = 32 if single else 1024
    suspect = (scale / limit > abs(matrix)) | ~np.isfinite(matrix) | ~np.isfinite(scale)
    tiny = scale < np.finfo(matrix.dtype).tiny
    if tiny.any():
        support = A != 0
        tiny &= support.T @ support
        suspect |= tiny
    if suspect.any():
        if np.any(z == levels):
            reason = "closed pole"
        else:
            if single:
                promoted = True
                columns = A.astype(complex)
                weighted = columns / (z - levels.astype(float))[:, None]
                left = columns if power == 1 else weighted
                candidate = left.conj().T @ weighted / 2
                matrix[:] = candidate
                scale = abs(left).T @ abs(weighted) / 2
                suspect = (
                    (scale / 1024 > abs(candidate))
                    | ~np.isfinite(matrix)
                    | ~np.isfinite(scale)
                    | tiny
                )
            for a, b in zip(*np.nonzero(suspect), strict=True):
                refined += 1
                try:
                    value = _refined_entry(levels, A, z, a, b, power, tiny=tiny[a, b])
                    matrix[a, b] = value
                    if not np.isfinite(matrix[a, b]):
                        raise OverflowError
                    if value and not matrix[a, b]:
                        raise FloatingPointError
                except (OverflowError, FloatingPointError) as error:
                    cause = (
                        "overflow" if isinstance(error, OverflowError) else "underflow"
                    )
                    reason = f"Unrepresentable {name}[{a},{b}] after refinement ({cause})"
                    matrix[a, b] = np.nan
    peak = float(scale.max())
    probe.contractions += (
        Contraction(name, peak if np.isfinite(peak) else None, promoted, refined, reason),
    )
    if reason and not probe.reason:
        probe.reason = reason


def _contract(levels, A, energies, R, power, workspace):
    K = np.einsum("ad,nd,db->nab", A.conj().T, R, A, optimize=True) / 2
    K = K.astype(workspace.dtype, copy=False)
    magnitudes = abs(A)
    scales = (
        np.einsum("ad,nd,db->nab", magnitudes.T, abs(R), magnitudes, optimize=True) / 2
    )
    if power == 2:
        largest_gap = np.maximum(
            abs(energies - levels.min()), abs(energies - levels.max())
        )
        subnormal_square = largest_gap > 1 / np.sqrt(np.finfo(R.dtype).tiny)
        for i in np.flatnonzero(subnormal_square):
            weighted = A / (energies[i] - levels)[:, None]
            K[i] = weighted.conj().T @ weighted / 2
            scales[i] = abs(weighted).T @ abs(weighted) / 2
    for i, probe in enumerate(workspace.diagnostics):
        _check_contraction(K[i], scales[i], levels, A, energies[i], power, probe)
    return K


def reactions(
    levels, projected, *, energies, workspace: ChannelWorkspace, derivative: bool = False
) -> Reactions:
    levels = _numeric(levels, 1)
    projected = _numeric(projected, 2)
    if np.iscomplexobj(levels) or projected.shape != (len(levels), workspace.shape[1]):
        raise ValueError("Require real levels and one projected row per level")
    energies = _probes(energies, workspace.dtype, derivative)
    if len(energies) > workspace.shape[0]:
        raise ValueError("Probe count exceeds tile capacity")
    levels = _coordinates(levels, workspace.dtype)
    A = projected.astype(np.result_type(projected, workspace.dtype))
    if A.dtype.char not in "FD" or not np.isfinite(A).all():
        raise ValueError("Unrepresentable projected contacts")
    workspace.diagnostics = [
        Probe(i, complex(z), "closed", []) for i, z in enumerate(energies)
    ]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        R = workspace.reciprocals(levels, energies)
        K = _contract(levels, A, energies, R, 1, workspace)
        K2 = None
        if derivative:
            np.square(R, out=R)
            K2 = _contract(levels, A, energies, R, 2, workspace)
    return Reactions(
        K, K2, levels, A, energies, tuple(p.contractions for p in workspace.diagnostics)
    )


def _strength(multiplier):
    value = np.asarray(multiplier)
    if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value):
        raise ValueError("Require a finite real amplitude multiplier")
    return float(value)


def _norm(matrix):
    return float(np.linalg.norm(matrix, 1))


def _ratio(numerator, denominator):
    if denominator == 0:
        return 0.0 if numerator == 0 else np.inf
    return float(numerator / denominator)


def _solve(factor, rhs, probe, name):
    if not np.isfinite(factor).all() or not np.isfinite(rhs).all():
        raise np.linalg.LinAlgError("Nonfinite equation")
    n = len(factor)
    eps = np.finfo(factor.dtype).eps
    scale = _norm(factor)
    gesv, gecon = get_lapack_funcs(("gesv", "gecon"), (factor,))
    lu, _, solution, info = gesv(
        factor.copy(order="F"), rhs.copy(order="F"), overwrite_a=True, overwrite_b=True
    )
    if type(info) is not int or info:
        probe.equations.append(
            Equation(
                name,
                n,
                info if type(info) is int else None,
                None,
                None,
                factor.dtype.name,
            )
        )
        raise np.linalg.LinAlgError(f"{name} solver status {info}")
    if (
        solution.shape != rhs.shape
        or solution.dtype != rhs.dtype
        or not np.isfinite(solution).all()
        or not np.isfinite(lu).all()
    ):
        probe.equations.append(Equation(name, n, info, None, None, factor.dtype.name))
        raise np.linalg.LinAlgError(f"Invalid {name} solution")
    rcond, status = gecon(lu, scale)
    residual = _ratio(
        _norm(factor @ solution - rhs), scale * _norm(solution) + _norm(rhs)
    )
    probe.equations.append(Equation(name, n, info, rcond, residual, factor.dtype.name))
    if type(status) is not int or status:
        raise np.linalg.LinAlgError(f"{name} condition status {status}")
    if not np.isfinite(rcond) or rcond <= n * eps:
        raise np.linalg.LinAlgError(f"Unresolved {name} conditioning")
    if not np.isfinite(residual) or residual > 32 * n * eps:
        raise np.linalg.LinAlgError(f"Failed {name} scaled residual")
    return solution


def _open_matrices(B, X, z, probe):
    identity = np.eye(B.shape[1], dtype=B.dtype)
    S = identity - 1j * B.conj().T @ X
    gram = X.conj().T @ X
    optical = identity - S.conj().T @ S - 2 * z.imag * gram
    probe.optical_residual = _norm(optical)
    eps = np.finfo(B.dtype).eps
    if (
        not np.isfinite(gram).all()
        or not probe.optical_residual <= 128 * max(B.shape) * eps
    ):
        raise np.linalg.LinAlgError("Failed open optical identity")
    return S, gram


def internal_response(H, B, z, probe, *, opening=None):
    factor = 0.5j * (B @ B.conj().T if opening is None else opening)
    diagonal = np.diag_indices(len(H))
    if H.ndim == 2:
        diagonal_shift = factor[diagonal]
        factor -= H
        factor[diagonal] = (z - H.diagonal()) + diagonal_shift
    else:
        factor[diagonal] += z - H
    X = _solve(factor, B, probe, "internal")
    eps = np.finfo(B.dtype).eps
    rcond = probe.equations[-1].reciprocal_condition
    if rcond <= eps**0.25:
        if B.dtype == np.complex64:
            del factor, X
            return internal_response(
                H, B.astype(np.complex128), z.astype(np.complex128), probe
            )
        probe.internal_scale = float((np.abs(B).T @ np.abs(X)).max())
        if probe.internal_scale > eps**-0.125:
            raise np.linalg.LinAlgError(
                "Unresolved internal conditioning and cancellation"
            )
    S, gram = _open_matrices(B, X, z, probe)
    return S, gram, X


def open_response(
    H, W, *, energies, delay: bool = False, multiplier: float = 1.0
) -> OpenResponse:
    from . import contacts

    H = _numeric(H, 2)
    prepared = W if isinstance(W, contacts.Contacts) else None
    W = _numeric(prepared.matrix if prepared is not None else W, 2)
    if H.shape != (len(H), len(H)) or len(H) != len(W):
        raise ValueError("Require square H and one contact row per state")
    dtype = np.result_type(H.dtype, W.dtype, np.complex64)
    if dtype.char not in "FD":
        raise ValueError("Require native single or double precision")
    if H.dtype.kind in "iu":
        H = _coordinates(H, dtype)
    if _norm(H - H.conj().T) > 8 * len(H) * np.finfo(dtype).eps * _norm(H):
        raise ValueError("Require a Hermitian Hamiltonian")
    energies = _probes(energies, dtype, delay)
    m = _strength(multiplier)
    B = W.astype(np.result_type(dtype, energies.dtype)) * m
    opening = (
        contacts.opening(prepared, dtype=B.dtype) * m * m
        if prepared is not None
        else B @ B.conj().T
    )
    S = np.empty((len(energies), B.shape[1], B.shape[1]), dtype=dtype)
    gram = np.empty_like(S)
    diagnostics = []
    for i, z in enumerate(energies):
        probe = Probe(i, complex(z), "open", [])
        diagnostics.append(probe)
        try:
            with np.errstate(over="raise", invalid="raise"):
                S[i], gram[i] = internal_response(H, B, z, probe, opening=opening)[:2]
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            probe.reason = str(error)
            raise ResponseError(diagnostics) from error
    return OpenResponse(S, gram, tuple(diagnostics))


EXACT_SIZE = 16


def _real_block(matrix):
    rational = np.vectorize(Fraction, otypes=[object])
    real = rational(matrix.real.astype(float, copy=False))
    imag = rational(matrix.imag.astype(float, copy=False))
    return np.block([[real, -imag], [imag, real]])


def _times_i(matrix):
    real, imag = np.split(matrix, 2)
    return np.vstack((-imag, real))


def exact_response(H, W, energy, strength, probe, *, frame=None):
    d, c = W.shape
    if max(d, c) > EXACT_SIZE:
        raise ValueError("Exact response exceeds the state or channel limit")
    B = _real_block(W) * Fraction(strength)
    if frame is not None:
        B = _real_block(frame).T @ B
        H = np.diag(H)
    identity = np.eye(2 * d, dtype=int)
    gap = Fraction(float(energy.real)) * identity - _real_block(H)
    loss = Fraction(float(energy.imag))
    L = gap + _times_i(B @ B.T / 2 + loss * identity)
    augmented = np.hstack((L, B))
    bound = np.full(2 * d, Fraction(1), dtype=object)
    probe.reason = ""
    probe.optical_residual = None
    for k in range(2 * d):
        pivot = k + abs(augmented[k:, k]).argmax()
        if not augmented[pivot, k]:
            probe.equations.append(
                Equation("exact_internal", d, k + 1, None, None, "rational")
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
    probe.equations.append(Equation("exact_internal", d, 0, rcond, residual, "rational"))
    probe.open_residual = residual
    identity = np.eye(2 * c, dtype=int)
    S = identity - _times_i(B.T @ X)
    flux = S.T @ S
    if loss:
        flux += 2 * loss * (X.T @ X)
    probe.optical_residual = float(not np.array_equal(flux, identity))
    if residual or probe.optical_residual:
        probe.reason = "Failed exact open residual"
        return None
    return S, X


def pole_response(levels, B, z, probe):
    gaps = z - levels
    B = B.astype(np.result_type(B, gaps), copy=False)
    widths = (np.abs(B) ** 2).sum(axis=1)
    near = np.abs(gaps) <= widths * np.finfo(B.dtype).eps ** (1 / 6)
    count = int(near.sum())
    channels = B.shape[1]
    if len(levels) <= max(2 * channels, count + channels):
        probe.route = "open"
        return internal_response(levels, B, z, probe)

    probe.route = "bordered"
    identity = np.eye(channels, dtype=B.dtype)
    columns = B[~near]
    distant = columns / gaps[~near, None]
    reaction = columns.conj().T @ distant / 2
    _check_contraction(
        reaction, abs(columns).T @ abs(distant) / 2, levels[~near], columns, z, 1, probe
    )
    if probe.reason:
        raise np.linalg.LinAlgError(probe.reason)
    M = identity + 1j * reaction
    scale = np.sqrt(widths[near])
    if np.any(scale == 0):
        raise np.linalg.LinAlgError("Singular open equation at a dark level")
    rows = B[near] / scale[:, None]
    factor = np.block(
        [[np.diag(gaps[near] / widths[near]), -rows], [0.5j * rows.conj().T, M]]
    )
    rhs = np.zeros((count + channels, channels), dtype=B.dtype)
    rhs[count:] = identity
    solution = _solve(factor, rhs, probe, "bordered")
    X = np.empty_like(B)
    X[near] = solution[:count] / scale[:, None]
    X[~near] = distant @ solution[count:]
    residual = gaps[:, None] * X + 0.5j * B @ (B.conj().T @ X) - B
    scale = (float(np.max(abs(gaps))) + 0.5 * _norm(B) * _norm(B.conj().T)) * _norm(
        X
    ) + _norm(B)
    probe.open_residual = _ratio(_norm(residual), scale)
    if not probe.open_residual <= 32 * len(B) * np.finfo(B.dtype).eps:
        raise np.linalg.LinAlgError("Failed reconstructed open residual")
    return *_open_matrices(B, X, z, probe), X


def _channel(K, K2, scale, identity, probe):
    eps = np.finfo(K.dtype).eps
    M = identity + 1j * scale * K
    if K2 is None:
        S = _solve(M, identity - 1j * scale * K, probe, "amplitudes")
        if probe.equations[-1].reciprocal_condition <= eps**0.25:
            raise np.linalg.LinAlgError("Ill-conditioned channel amplitudes")
        if probe.energy is not None and not probe.energy.imag:
            probe.optical_residual = _norm(identity - S.conj().T @ S)
            if not probe.optical_residual <= 128 * len(K) * eps:
                raise np.linalg.LinAlgError("Failed unitarity")
        return S
    adjoint = M.conj().T.copy()
    rhs = scale * K2
    left = _solve(adjoint, rhs, probe, "left")
    product = _solve(M.T, left.T, probe, "right").T
    size = _norm(product)
    probe.skew = _ratio(_norm(product - product.conj().T), size)
    left_condition = probe.equations[-2].reciprocal_condition
    right_condition = probe.equations[-1].reciprocal_condition
    inverse_norm = 1 / (_norm(adjoint) * min(left_condition, right_condition))
    probe.cancellation = _ratio(_norm(rhs) * inverse_norm**2, size)
    if not probe.skew <= 128 * len(K) * eps:
        raise np.linalg.LinAlgError("Excess pre-assembly skew")
    if not probe.cancellation * eps <= eps ** (2 / 3):
        raise np.linalg.LinAlgError("Loss of precision in delay product")
    Q = product + product.conj().T
    if not np.isfinite(Q).all() or np.linalg.eigvalsh(Q)[0] < -64 * len(K) * eps * size:
        raise np.linalg.LinAlgError("Invalid delay modes")
    return Q


def _response(reaction, K2, multiplier, workspace):
    physical = isinstance(reaction, Reactions)
    K = reaction.K if physical else np.asarray(reaction)
    if (
        K.ndim != 3
        or K.shape[1:] != workspace.shape[1:]
        or not 0 < len(K) <= workspace.shape[0]
        or K.dtype != workspace.dtype
    ):
        raise ValueError("Mismatched reaction tile")
    if K2 is not None and (K2.shape != K.shape or K2.dtype != K.dtype):
        raise ValueError("Mismatched second reaction tile")
    m = _strength(multiplier)
    matrices = np.empty_like(K)
    workspace.diagnostics = []
    for i, k in enumerate(K):
        z = reaction.energies[i] if physical else None
        probe = Probe(i, None if z is None else complex(z), "channel", [])
        if physical:
            probe.contractions = reaction.contractions[i]
        workspace.diagnostics.append(probe)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if physical and (
                    not np.isfinite(k).all()
                    or (K2 is not None and not np.isfinite(K2[i]).all())
                ):
                    if np.any(z == reaction.levels):
                        raise np.linalg.LinAlgError("Closed pole")
                    cause = next(
                        (c.reason for c in probe.contractions if c.reason),
                        "Nonfinite contraction",
                    )
                    raise np.linalg.LinAlgError(cause)
                matrices[i] = _channel(
                    k, None if K2 is None else K2[i], m * m, workspace.identity, probe
                )
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            if not physical:
                probe.reason = str(error)
                raise ResponseError(workspace.diagnostics) from error
            probe.fallback = str(error)
            start = perf_counter()
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    S, gram = pole_response(
                        reaction.levels, m * reaction.projected, z, probe
                    )[:2]
                    matrices[i] = S if K2 is None else gram
            except (np.linalg.LinAlgError, FloatingPointError, MemoryError) as failure:
                probe.reason = str(failure) or type(failure).__name__
                raise ResponseError(workspace.diagnostics) from failure
            finally:
                probe.fallback_seconds = perf_counter() - start
    return matrices


def amplitudes(
    reaction: Reactions | np.ndarray,
    *,
    workspace: ChannelWorkspace,
    multiplier: float = 1.0,
) -> np.ndarray:
    return _response(reaction, None, multiplier, workspace)


def wigner_smith(
    reaction: Reactions | np.ndarray,
    K2: np.ndarray | None = None,
    *,
    workspace: ChannelWorkspace,
    multiplier: float = 1.0,
) -> np.ndarray:
    if isinstance(reaction, Reactions):
        if K2 is not None or np.iscomplexobj(reaction.energies):
            raise ValueError("Use one lossless reaction pair")
        K2 = reaction.K2
    if K2 is None:
        raise ValueError("Require a second reaction matrix")
    return _response(reaction, K2, multiplier, workspace)
