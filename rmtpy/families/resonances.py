from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from math import frexp, fsum
from numbers import Real

import numpy as np
from scipy.linalg.lapack import zgeev
from scipy.sparse import issparse

from .. import contacts, solves
from ..coordinates import distinct_gaps
from ..draws import Draw, SYKGeneration, check_input, component_digest
from ..records import Observation, ResonancePlan, readonly

EVIDENCE = (
    "status",
    "reason",
    "trace_h",
    "trace_width",
    "scale",
    "residual",
    "reciprocal_condition",
    "forward_error",
    "projected_width",
    "width",
    "visibility",
    "structure",
    "root_group",
    "center_group",
    "multiplicity",
    "gap_after",
)
_REASONS = (
    "ok",
    "solver_status",
    "shape",
    "precision",
    "nonfinite",
    "residual",
    "passivity",
    "trace",
    "frame",
    "range",
    "missing_status",
    "center_range",
)
_EPS = np.finfo(float).eps


class Structure(IntEnum):
    GENERAL = 0
    DIAGONAL = 1
    SELF_DUAL = 2
    DEFECTIVE_PAIR = 3
    COMMON_CENTER = 4
    COMPLEMENTARY_CONTACTS = 5


@dataclass(frozen=True, eq=False)
class Solution:
    poles: np.ndarray
    evidence: np.ndarray

    def column(self, name):
        return self.evidence[:, EVIDENCE.index(name)]

    @property
    def structure(self):
        return Structure(self.column("structure")[0])

    @property
    def status(self):
        return int(self.column("status")[0])

    @property
    def reason(self):
        return _REASONS[int(self.column("reason")[0])]

    @property
    def valid(self):
        return self.reason == "ok"

    @property
    def widths(self):
        return self.column("width")

    @property
    def visible(self):
        return self.column("visibility") == 1

    @property
    def groups(self):
        return self.column("center_group").astype(int)

    @property
    def root_groups(self):
        return self.column("root_group").astype(int)

    @property
    def multiplicity(self):
        return int(self.column("multiplicity")[0])

    @property
    def phase_error(self):
        return float(self.column("forward_error").max())

    def gaps(self, levels=None):
        return distinct_gaps(
            self.poles.real if levels is None else coordinates(levels), groups=self.groups
        )

    def trace(self, energies):
        return self.delay(energies, channel_count=1)

    def delay(self, energies, *, channel_count):
        grid = coordinates(energies)
        if (
            grid.ndim != 1
            or not grid.size
            or not np.isfinite(grid).all()
            or type(channel_count) is not int
            or channel_count <= 0
        ):
            raise ValueError("Require real probe energies and a physical channel count")
        if not self.valid or np.any(self.column("visibility") < 0):
            return np.full(grid.shape, np.nan)
        grid = grid.astype(float, copy=False)
        values = np.zeros_like(grid)
        centers = self.poles.real[self.visible]
        widths = self.widths[self.visible]
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            for start in range(0, len(grid), 256):
                tile = slice(start, start + 256)
                radius = np.hypot(grid[tile, None] - centers, widths / 2)
                values[tile] = ((widths / radius / channel_count) / radius).sum(axis=1)
                if self.structure != Structure.DIAGONAL:
                    errors = self.column("forward_error")[self.visible]
                    values[tile][np.any(radius <= errors, axis=1)] = np.nan
        values[~np.isfinite(values)] = np.nan
        return values


def coordinates(values, *, hamiltonian=False):
    x = np.asarray(values)
    if x.dtype.kind not in ("fciu" if hamiltonian else "fiu"):
        raise ValueError("Require numerical Hamiltonian entries or real coordinates")
    if (x.dtype.kind in "iu" or isinstance(values, (list, tuple))) and x.size:
        source = x if x.dtype.kind in "iu" else np.asarray(values, dtype=object)
        for value in source.flat:
            if np.asarray(value).dtype.kind in "iu" and int(value) != float(value):
                raise ValueError("Unrepresentable integer coordinate in double precision")
    if x.dtype.kind in "iu":
        return x.astype(float)
    if x.real.dtype.itemsize > 8:
        return solves._coordinates(x, np.complex128)
    return x


def opening(row, i):
    return Solution(row.poles[i], row.evidence[i])


def _failed(dimension, reason, status=0):
    evidence = np.zeros((dimension, len(EVIDENCE)))
    evidence[:, :2] = status, _REASONS.index(reason)
    evidence[:, 5:11] = np.nan
    return Solution(
        readonly(np.full(dimension, np.nan + 1j * np.nan)), readonly(evidence)
    )


def _tiles(n):
    return (slice(i, i + 64) for i in range(0, n, 64))


def _self_dual(matrix, generation, *, complement=False):
    dimension = len(matrix)
    if dimension % 2:
        return False
    if isinstance(generation, SYKGeneration):
        if generation.model.dyson_index != 4:
            return False
        basis = generation.model.majorana_fermion_basis
        charge = basis.charge_conjugation_unitary[basis.parity_block_slice].tocsr()
        if np.any(np.diff(charge.indptr) != 1):
            return False
        partners, phase = charge.indices, charge.data
    else:
        half = dimension // 2
        partners = np.roll(np.arange(dimension), half)
        phase = np.repeat([-1, 1], half)
    if complement:
        weights = matrix.diagonal()
        return (
            np.count_nonzero(matrix) == np.count_nonzero(weights)
            and np.all((weights != 0) != (weights[partners] != 0))
            and np.all(weights + weights[partners] == weights.max())
        )
    for tile in _tiles(dimension):
        dual = matrix[partners[tile, None], partners].conj()
        dual *= phase[tile, None] * phase.conj()
        if not np.array_equal(dual, matrix[tile]):
            return False
    return True


def _structure(h, opening, generation, frame_structure):
    if np.count_nonzero(h) == np.count_nonzero(h.diagonal()) and (
        np.count_nonzero(opening) == np.count_nonzero(opening.diagonal())
    ):
        return Structure.DIAGONAL
    if frame_structure is not None:
        return frame_structure
    if _self_dual(h, generation):
        if _self_dual(opening, generation):
            return Structure.SELF_DUAL
        if _self_dual(opening, generation, complement=True):
            return Structure.COMPLEMENTARY_CONTACTS
    return Structure.GENERAL


def _two_level_structure(operator):
    a, b, c, d = operator.ravel()
    x, y = (
        (Fraction(a.real) - Fraction(d.real)) / 2,
        (Fraction(a.imag) - Fraction(d.imag)) / 2,
    )
    br, bi, cr, ci = map(Fraction, (b.real, b.imag, c.real, c.imag))
    if 2 * x * y + br * ci + bi * cr:
        return Structure.GENERAL
    discriminant = x * x - y * y + br * cr - bi * ci
    if not discriminant:
        return Structure.DEFECTIVE_PAIR
    return Structure.COMMON_CENTER if discriminant < 0 else Structure.GENERAL


def _groups(poles, error, structure):
    n = len(poles)
    groups = np.arange(1, n + 1)
    roots = groups.copy()
    if structure == Structure.DIAGONAL:
        groups = 1 + np.r_[0, np.cumsum(np.diff(poles.real) != 0)]
        roots = 1 + np.r_[0, np.cumsum(np.diff(poles) != 0)]
    elif structure in (Structure.DEFECTIVE_PAIR, Structure.COMMON_CENTER):
        groups.fill(1)
        if structure == Structure.DEFECTIVE_PAIR:
            roots.fill(1)
    else:
        upper = np.maximum.accumulate(poles.real + error)
        lower = np.minimum.accumulate((poles.real - error)[::-1])[::-1]
        boundaries = np.r_[0, np.flatnonzero(upper[:-1] < lower[1:]) + 1, n]
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            size = stop - start
            if size == 1 and structure not in (
                Structure.SELF_DUAL,
                Structure.COMPLEMENTARY_CONTACTS,
            ):
                continue
            block = slice(start, stop)
            if (
                size == 2
                and structure == Structure.SELF_DUAL
                and abs(poles[start] - poles[start + 1]) <= error[block].sum()
            ):
                groups[block] = roots[block] = start + 1
                continue
            groups[block] = 0
            if structure == Structure.COMPLEMENTARY_CONTACTS and size == 2:
                groups[block] = start + 1
            if structure == Structure.SELF_DUAL:
                roots[block] = 0
                continue
            for i in range(start, stop):
                close = abs(poles[block] - poles[i]) <= error[block] + error[i]
                if np.count_nonzero(close) > 1:
                    roots[i] = 0
    counts = np.unique(roots, return_counts=True)[1]
    g = (
        int(counts[0])
        if (
            structure != Structure.DEFECTIVE_PAIR
            and groups.all()
            and roots.all()
            and np.all(counts == counts[0])
        )
        else 0
    )
    adjacency = np.where((groups[1:] == 0) | (groups[:-1] == 0), -1, np.diff(groups) != 0)
    return roots, groups, g, np.r_[adjacency, 0]


def _couplings(w, multiplier, dimension):
    if isinstance(w, contacts.Contacts):
        rows, columns = w._rows, w._columns
        if dimension != w._dimension:
            raise ValueError("Contact and Hamiltonian dimensions differ")
    else:
        rows, columns = None, np.asarray(w)
        if (
            columns.ndim != 2
            or columns.shape[0] != dimension
            or not columns.shape[1]
            or columns.dtype.kind not in "fciu"
            or not np.isfinite(columns).all()
        ):
            raise ValueError("Expected a finite physical contact matrix")
    with np.errstate(under="raise"):
        B = columns.astype(np.complex128, copy=False) * multiplier
    data = B.data if issparse(B) else B
    width_sum = float(np.sum(np.abs(data) ** 2))
    if (
        not np.isfinite(width_sum)
        or (
            multiplier
            and (columns.data if issparse(columns) else columns).any()
            and not width_sum
        )
        or np.any((np.abs(data) ** 2 == 0) & (data != 0))
    ):
        raise FloatingPointError("Opening outside binary64 range")
    matrix = np.zeros((dimension, dimension), dtype=complex, order="F")
    if rows is not None:
        matrix[rows, rows] = np.abs(B) ** 2
    elif issparse(B):
        matrix[:] = (B @ B.conj().T).toarray()
    else:
        np.matmul(B, B.conj().T, out=matrix)
    return matrix, rows, B, width_sum


def _residuals(operator, poles, left, right, rows, B):
    n = len(poles)
    residual = np.empty(n)
    overlap = np.empty(n)
    projected = np.empty(n)
    adjoint = B.conj().T
    for tile in _tiles(n):
        u, v, z = left[:, tile], right[:, tile], poles[tile]
        u_norm = np.linalg.norm(u, axis=0)
        v_norm = np.linalg.norm(v, axis=0)
        if np.any(abs(u_norm - 1) > 32 * n * _EPS) or np.any(
            abs(v_norm - 1) > 32 * n * _EPS
        ):
            raise FloatingPointError("Malformed eigenvectors")
        overlap[tile] = np.abs((u.conj() * v).sum(axis=0)) / (u_norm * v_norm)
        residual[tile] = np.maximum(
            np.hypot.reduce(np.abs(operator @ v - v * z), axis=0),
            np.hypot.reduce(
                np.abs(u.conj().T @ operator - z[:, None] * u.conj().T), axis=1
            ),
        )
        amplitude = adjoint @ v if rows is None else adjoint[:, None] * v[rows]
        projected[tile] = np.sum(np.abs(amplitude) ** 2, axis=0) / v_norm**2
    return residual, overlap, projected


def _widths(poles, projected, scale, trace_width, structure):
    signed = -2 * poles.imag
    noise = 64 * len(poles) * _EPS * scale
    if np.any(signed < -noise) or np.any(np.abs(projected - signed) > noise):
        raise ValueError("Inadmissible pole")
    widths = np.where(signed <= noise, projected, signed)
    visibility = np.where(widths == 0, 0, 1)
    if structure != Structure.DIAGONAL:
        unresolved = (64 * len(poles) * _EPS) ** 2 * trace_width
        visibility[(widths > 0) & (widths <= unresolved)] = -1
    return widths, visibility


def _check_trace(poles, widths, scale, trace_h, trace_width):
    n = len(poles)
    allowance = 64 * n * _EPS * scale
    if (
        abs(fsum(poles.real) - trace_h) > n * allowance
        or abs(-2 * fsum(poles.imag) - trace_width) > n * allowance
        or abs(fsum(widths) - trace_width) > 128 * n * _EPS * trace_width + n * allowance
    ):
        raise ValueError("Open trace differs from input")


def _shift_energy(values, exponent):
    shifted = np.empty_like(values)
    with np.errstate(under="raise"):
        np.ldexp(values.real, exponent, out=shifted.real)
        np.ldexp(values.imag, exponent, out=shifted.imag)
    return shifted


def _solver_input(operator, scale):
    limit = 400
    if scale == 0 or 2.0**-limit <= scale <= 2.0**limit:
        return operator, 0
    exponent = frexp(scale)[1]
    try:
        return _shift_energy(operator, -exponent), exponent
    except FloatingPointError:
        if exponent < 0:
            raise
    exponent -= limit
    return _shift_energy(operator, -exponent), exponent


def _diagonalize(h, w, multiplier, generation, frame_structure):
    n = len(h)
    operator, rows, B, trace_width = _couplings(w, multiplier, n)
    if (
        isinstance(w, contacts.Contacts)
        and w.preserves_antiunitary
        and w.record.get("partners") is not None
        and generation is not None
        and generation.multiplicity == 2
    ):
        frame_structure = Structure.SELF_DUAL if _self_dual(h, generation) else None
    structure = _structure(h, operator, generation, frame_structure)
    trace_h = fsum(h.diagonal().real)
    with np.errstate(under="raise"):
        operator *= -0.5j
    operator += h
    scale = float(np.linalg.norm(operator, np.inf))
    if not np.isfinite(scale):
        return _failed(n, "range")
    if n == 2 and not structure:
        structure = _two_level_structure(operator)
    matrix, exponent = _solver_input(operator, scale)
    solved = zgeev(
        matrix, compute_vl=1, compute_vr=1, overwrite_a=int(matrix is not operator)
    )
    del matrix
    if not isinstance(solved, tuple) or len(solved) != 4:
        return _failed(n, "shape")
    poles, left, right, status = solved
    if type(status) is not int or not -(2**31) <= status < 2**31:
        return _failed(n, "missing_status")
    if status:
        return _failed(n, "solver_status", status)
    for result, shape in ((poles, (n,)), (left, h.shape), (right, h.shape)):
        if not isinstance(result, np.ndarray) or result.shape != shape:
            return _failed(n, "shape")
        if result.dtype != np.complex128:
            return _failed(n, "precision")
        if not np.isfinite(result).all():
            return _failed(n, "nonfinite")
    if exponent:
        poles = _shift_energy(poles, exponent)
    center_bound = max(
        float(np.sum(np.abs(h[tile]), axis=1, dtype=float).max()) for tile in _tiles(n)
    )
    if center_bound and np.any(np.abs(poles.real) > center_bound * (1 + 64 * n * _EPS)):
        return _failed(n, "center_range")
    if np.any(poles.imag > 32 * n * _EPS * scale):
        return _failed(n, "passivity")
    try:
        residual, overlap, projected = _residuals(operator, poles, left, right, rows, B)
    except FloatingPointError:
        return _failed(n, "residual")
    if structure == Structure.DIAGONAL and not np.array_equal(
        np.sort_complex(poles), np.sort_complex(operator.diagonal())
    ):
        return _failed(n, "residual")
    if np.any(residual > 64 * n * _EPS * scale):
        return _failed(n, "residual")
    try:
        widths, visibility = _widths(poles, projected, scale, trace_width, structure)
    except ValueError:
        return _failed(n, "passivity")
    try:
        _check_trace(poles, widths, scale, trace_h, trace_width)
    except ValueError:
        return _failed(n, "trace")
    error = (residual + 8 * n * _EPS * scale) / np.maximum(overlap, _EPS)
    if structure == Structure.DEFECTIVE_PAIR:
        error = np.abs(poles - operator.trace() / 2) + 8 * n * _EPS * scale
    order = np.lexsort((poles.imag, poles.real))
    poles = poles[order]
    evidence = np.zeros((n, len(EVIDENCE)))
    evidence[:, 2:5] = trace_h, trace_width, scale
    evidence[:, 5:11] = np.column_stack(
        (residual, overlap, error, projected, widths, visibility)
    )[order]
    evidence[:, 11] = structure
    roots, centers, g, gaps = _groups(poles, error[order], structure)
    evidence[:, 12:] = np.column_stack((roots, centers, np.full(n, g), gaps))
    return Solution(readonly(poles), readonly(evidence))


def solve(h, w, *, multiplier=1.0, generation=None, _frame_structure=None):
    h = coordinates(h, hamiltonian=True)
    if h.ndim != 2 or not len(h) or h.shape[1] != len(h) or not np.isfinite(h).all():
        raise ValueError("Expected a finite Hermitian Hamiltonian")
    if any(not np.array_equal(h[tile], h[:, tile].conj().T) for tile in _tiles(len(h))):
        skew = np.linalg.norm(h - h.conj().T, np.inf)
        if skew > 8 * len(h) * _EPS * np.linalg.norm(h, np.inf):
            raise ValueError("Require a Hermitian Hamiltonian")
        h = h / 2 + h.conj().T / 2
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, Real)
        or not np.isfinite(multiplier)
    ):
        raise ValueError("Expected a finite real amplitude multiplier")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            return _diagonalize(h, w, float(multiplier), generation, _frame_structure)
        except FloatingPointError, OverflowError:
            return _failed(len(h), "range")


def _measure_columns(draw, plan):
    if draw.levels is None:
        for m in plan.multipliers:
            yield solve(
                draw.matrix, plan.contacts, multiplier=m, generation=plan.generation
            )
        return
    is_paired = plan.generation.multiplicity == 2 and _self_dual(
        draw.matrix, plan.generation
    )
    frame = solves.eigensystem(draw.matrix.astype(np.complex128, copy=True), vectors=True)
    if frame.reason != "ok":
        for _ in plan.multipliers:
            yield _failed(plan.dimension, "frame", frame.status)
        return
    prepared = plan.contacts
    if prepared._rows is None:
        projected = (prepared._columns.conj().T @ frame.vectors).conj().T
    else:
        projected = frame.vectors[prepared._rows, :].T.conj() * prepared._columns
    structure = Structure.GENERAL
    if is_paired:
        if prepared.preserves_antiunitary and (
            prepared._rows is not None or prepared.record.get("partners") is not None
        ):
            structure = Structure.SELF_DUAL
        else:
            opening = contacts.opening(prepared, dtype=complex)
            if _self_dual(opening, plan.generation):
                structure = Structure.SELF_DUAL
            elif _self_dual(opening, plan.generation, complement=True):
                structure = Structure.COMPLEMENTARY_CONTACTS
            del opening
    h = np.diag(draw.levels)
    for m in plan.multipliers:
        yield solve(h, projected, multiplier=m, _frame_structure=structure)


def measure(draw: Draw, *, plan: ResonancePlan, workspace=None) -> Observation:
    if not isinstance(plan, ResonancePlan) or workspace is not None:
        raise ValueError("Require a bound resonance plan and owned buffers")
    check_input(draw, plan)
    solutions = list(_measure_columns(draw, plan))
    failed = next((item for item in solutions if not item.valid), None)
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=solutions[0].poles.real,
        key_digest=component_digest(draw.key),
        status=failed.status if failed else 0,
        reason="failed_opening" if failed else "ok",
        scale=float(np.abs(draw.matrix).max()),
        poles=np.stack([item.poles for item in solutions]),
        evidence=np.stack([item.evidence for item in solutions]),
        coefficient_fingerprint=draw.coefficient_fingerprint,
        frame_digest=component_digest(draw.frame_key)
        if draw.frame_key is not None
        else None,
        frame_fingerprint=draw.frame_fingerprint,
    )


def _validate_solution(solution, expected):
    poles, evidence = solution.poles, solution.evidence
    n = len(poles)
    if (
        not np.isfinite(evidence).all()
        or not np.isfinite(poles).all()
        or not np.array_equal(poles, np.sort_complex(poles))
        or np.any(evidence[:, :2] != 0)
        or np.any(evidence[:, 2:5] != evidence[0, 2:5])
        or np.any(evidence[:, 11] != evidence[0, 11])
    ):
        raise ValueError("Invalid poles or solve metadata")
    trace_h, trace_width, scale = evidence[0, 2:5]
    residual, overlap, error, projected = evidence[:, 5:9].T
    structure = evidence[0, 11]
    if (
        structure not in Structure
        or (structure in (Structure.DEFECTIVE_PAIR, Structure.COMMON_CENTER) and n != 2)
        or not np.isfinite(expected)
        or np.any(evidence[:, 3:10] < 0)
        or abs(trace_width - expected) > 128 * n * _EPS * expected
        or np.any(residual > 64 * n * _EPS * scale)
        or np.any(overlap > 1 + 32 * n * _EPS)
        or np.any(abs(poles) > scale * (1 + 64 * n * _EPS))
        or np.any(error < 8 * n * _EPS * scale / (1 + 32 * n * _EPS))
    ):
        raise ValueError("Inconsistent opening or conditioning")
    if structure != Structure.DEFECTIVE_PAIR and not np.array_equal(
        error, (residual + 8 * n * _EPS * scale) / np.maximum(overlap, _EPS)
    ):
        raise ValueError("Invalid forward error")
    widths, visibility = _widths(poles, projected, scale, trace_width, structure)
    _check_trace(poles, widths, scale, trace_h, trace_width)
    roots, centers, g, gaps = _groups(poles, error, structure)
    if (
        not np.array_equal(widths, solution.widths)
        or not np.array_equal(visibility, evidence[:, 10])
        or not np.array_equal(roots, evidence[:, 12])
        or not np.array_equal(centers, evidence[:, 13])
        or np.any(evidence[:, 14] != g)
        or not np.array_equal(gaps, evidence[:, 15])
    ):
        raise ValueError("Inconsistent widths or grouping evidence")


def validate(row: Observation, plan):
    if (
        row.poles is None
        or row.poles.dtype != np.complex128
        or row.poles.shape != plan.pole_shape
        or row.evidence is None
        or row.evidence.dtype != np.float64
        or row.evidence.shape != plan.evidence_shape
        or not np.array_equal(row.energies, row.poles[0].real, equal_nan=True)
    ):
        raise ValueError("Missing or malformed resonance row")
    failure = None
    trace_h = None
    previous = {}
    for i, m in enumerate(plan.multipliers):
        solution = opening(row, i)
        status, reason = solution.evidence[0, :2]
        if (
            not -(2**31) <= status < 2**31
            or int(status) != status
            or reason not in range(len(_REASONS))
        ):
            raise ValueError("Invalid opening status")
        if solution.valid:
            with np.errstate(over="ignore"):
                expected = np.sum((m * plan.contacts.norms.astype(float)) ** 2)
            _validate_solution(solution, expected)
            if trace_h is not None and trace_h != solution.evidence[0, 2]:
                raise ValueError("Openings refer to different input traces")
            trace_h = solution.evidence[0, 2]
            if abs(m) in previous and not np.array_equal(
                previous[abs(m)], solution.poles
            ):
                raise ValueError("Inconsistent repeated opening")
            previous[abs(m)] = solution.poles
        else:
            failed = _failed(plan.dimension, solution.reason, solution.status)
            if (
                not np.isnan(solution.poles.real).all()
                or not np.isnan(solution.poles.imag).all()
                or not np.array_equal(solution.evidence, failed.evidence, equal_nan=True)
                or (solution.reason == "solver_status" and not status)
                or (solution.reason not in ("solver_status", "frame") and status)
            ):
                raise ValueError("Failed opening contributed invalid results")
            if failure is None:
                failure = solution
    if row.status != (failure.status if failure else 0) or row.reason != (
        "failed_opening" if failure else "ok"
    ):
        raise ValueError("Inconsistent row status")
