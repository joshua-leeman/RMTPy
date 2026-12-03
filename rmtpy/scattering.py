"""Connected chaotic-scattering correlations with numerical accuracy diagnostics.

C^{abcd}(eps) = <S_ab(E1) S_cd(E2)*>_conn, eps=(E2-E1)/d.
The Fourier factor is exp(-2*pi*i*eps*t); absorption is gamma=2*pi*Gamma/d.
GOE p=2*t and GUE p=t.  D carries the complex prefactor mean_s[a]*mean_s[c].conj().
See docs/scattering_accuracy.md for the measure, refinement and error semantics.
"""

import math
import operator
import sys
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from enum import IntEnum
from functools import cached_property, lru_cache
from typing import ClassVar, Literal, Protocol, Self, cast, override

import attrs
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad

from ._scattering_quadrature import goe_density, gue_density
from .universal import connected_bulk_sff

type RealSeries = np.ndarray[tuple[int], np.dtype[np.floating]]
type ComplexSeries = np.ndarray[tuple[int], np.dtype[np.complexfloating]]
type Kernel = Literal["B", "D", "Q", "E"]
type ChannelIndices = tuple[int, int, int, int]
type DensityRequest = tuple[Kernel, int, int]
type NodeArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type QuadratureOutput = (
    tuple[float, float, object]
    | tuple[float, float, object, str]
    | tuple[float, float, object, str, object]
)


def to_absorption(value: float | None) -> float:
    if isinstance(value, bool | np.bool_):
        raise TypeError("Absorption must be a real number, not a boolean.")
    result = 0.0 if value is None else float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Absorption must be finite and nonnegative.")
    return 0.0 if result == 0 else result


class DensityCache(Protocol):
    def __call__(self, p: float, kind: Kernel, i: int, j: int) -> float: ...
    def cache_clear(self) -> None: ...


def _convert_transmissions(values: Sequence[float] | RealSeries) -> RealSeries:
    transmissions = np.array(values, dtype=np.float64, copy=True)
    if transmissions.ndim != 1 or not transmissions.size:
        raise ValueError("`transmissions` must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(transmissions)) or np.any(
        (transmissions < 0) | (transmissions > 1)
    ):
        raise ValueError("`transmissions` must contain finite values in [0, 1].")

    transmissions.flags.writeable = False
    return transmissions


def _convert_mean_s(
    values: Sequence[complex] | ComplexSeries | None, model: attrs.AttrsInstance
) -> ComplexSeries:
    if not isinstance(model, _ScatteringCorrelation):
        raise TypeError("Expected a scattering-correlation evaluator.")

    mean_s = (
        np.sqrt(1 - model.transmissions).astype(np.complex128)
        if values is None
        else np.array(values, dtype=np.complex128, copy=True)
    )
    if mean_s.shape != model.transmissions.shape or not np.all(np.isfinite(mean_s)):
        raise ValueError("`mean_s` must be finite and match `transmissions`.")
    if not np.allclose(
        np.abs(mean_s) ** 2, 1 - model.transmissions, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("`mean_s` must satisfy abs(mean_s)**2 = 1 - transmissions.")

    mean_s[model.transmissions == 1] = 0
    mean_s.flags.writeable = False
    return mean_s


def _integer(value: int) -> int:
    if isinstance(value, bool | np.bool_):
        raise TypeError("Expected an integer, got a boolean.")

    return operator.index(value)


def to_channel_indices(values: Iterable[int], /) -> ChannelIndices:
    indices = tuple(_integer(value) for value in values)
    if len(indices) != 4 or any(index < 0 for index in indices):
        raise ValueError("Channel indices must contain four nonnegative integers.")

    return indices


class AccuracyStatus(IntEnum):
    """Numerical assessment, never a rigorous bound on the true error."""

    UNVERIFIED = 0
    CONVERGED = 1
    NOT_CONVERGED = 2
    UNDEFINED = 3


class ScatteringConvergenceError(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__("; ".join(result.messages))


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CorrelationResult:
    value: complex
    outer_error: float
    inner_order: int
    messages: tuple[str, ...] = ()
    inner_error_estimate: float = math.nan
    accuracy_status: AccuracyStatus = AccuracyStatus.UNVERIFIED
    inner_order_used: int = 0
    inner_evaluations: int = 0


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class DensityResult:
    value: float
    inner_error_estimate: float
    accuracy_status: AccuracyStatus
    inner_order_used: int
    inner_evaluations: int
    messages: tuple[str, ...] = ()


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CorrelationGridResult:
    value: np.ndarray
    outer_error: np.ndarray
    inner_order: int
    messages: tuple[tuple[tuple[str, ...], ...], ...]
    inner_error_estimate: np.ndarray = attrs.field(default=None)
    accuracy_status: np.ndarray = attrs.field(default=None)
    inner_order_used: np.ndarray = attrs.field(default=None)
    inner_evaluations: int = 0

    def __attrs_post_init__(self):
        shape = self.value.shape
        defaults = {
            "inner_error_estimate": np.full(shape, np.nan),
            "accuracy_status": np.full(shape, AccuracyStatus.UNVERIFIED, dtype=np.int8),
            "inner_order_used": np.zeros(shape, dtype=np.intp),
        }
        for name, default in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)
            elif getattr(self, name).shape != shape:
                raise ValueError(f"{name} must match the correlation shape.")


def _outer_status(values, errors, messages, atol, rtol):
    status = np.full(values.shape, AccuracyStatus.UNDEFINED, dtype=np.int8)
    for index in np.ndindex(values.shape):
        if np.isfinite(values[index]):
            status[index] = (
                AccuracyStatus.CONVERGED
                if not messages[index[0]][index[1]]
                and errors[index] <= max(atol, rtol * abs(values[index]))
                else AccuracyStatus.NOT_CONVERGED
            )
    return status


def _canonical_separations(grid: RealSeries) -> RealSeries:
    canonical = np.empty_like(grid)
    representative = 0.0
    for index in np.argsort(np.abs(grid)):
        magnitude = abs(float(grid[index]))
        if (
            magnitude == 0
            or representative == 0
            or magnitude - representative > 8 * math.ulp(representative)
        ):
            representative = magnitude
        canonical[index] = math.copysign(representative, float(grid[index]))
    return canonical


@lru_cache(maxsize=128)
def _request_arrays(requests: tuple[DensityRequest, ...]) -> tuple[np.ndarray, ...]:
    arrays = (
        np.array(
            [{"B": 0, "D": 1, "Q": 2, "E": 3}[kind] for kind, _, _ in requests],
            dtype=np.int8,
        ),
        np.array([i for _, i, _ in requests], dtype=np.intp),
        np.array([j for _, _, j in requests], dtype=np.intp),
    )
    for array in arrays:
        array.flags.writeable = False
    return arrays


class _BatchDensityCache:
    max_bytes = 8 * 1024 * 1024

    def __init__(
        self, model: _ScatteringCorrelation, requests: Iterable[DensityRequest]
    ) -> None:
        self.model = model
        self.requests = tuple(requests)
        self.indices = {key: i for i, key in enumerate(self.requests)}
        self.values: OrderedDict[float, NodeArray] = OrderedDict()
        self.nbytes = 0

    def __call__(self, p: float, kind: Kernel, i: int, j: int) -> float:
        if p in self.values:
            values = self.values[p]
            self.values.move_to_end(p)
        else:
            values = self.model._density_many(p, self.requests)
            size = self._entry_bytes(p, values)
            if size <= self.max_bytes:
                while self.values and self.nbytes + size > self.max_bytes:
                    key, evicted = self.values.popitem(last=False)
                    self.nbytes -= self._entry_bytes(key, evicted)
                self.values[p] = values
                self.nbytes += size
        return float(values[self.indices[kind, min(i, j), max(i, j)]])

    @staticmethod
    def _entry_bytes(p: float, values: NodeArray) -> int:
        return (
            sys.getsizeof(values)
            + (values.nbytes if values.base is not None else 0)
            + sys.getsizeof(p)
            + 256
        )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class _ScatteringCorrelation(ABC):
    dyson_index: ClassVar[int]
    _time_divisor: ClassVar[int]

    transmissions: RealSeries = attrs.field(converter=_convert_transmissions, repr=False)
    absorption: float = attrs.field(default=0.0, converter=to_absorption)
    mean_s: ComplexSeries = attrs.field(
        default=None,
        converter=attrs.Converter(_convert_mean_s, takes_self=True),
        repr=False,
    )
    inner_order: int = attrs.field(
        default=64, converter=_integer, validator=attrs.validators.ge(8)
    )

    inner_mode: Literal["auto", "fixed"] = attrs.field(
        default="auto", validator=attrs.validators.in_(("auto", "fixed"))
    )
    max_inner_order: int | None = attrs.field(
        default=None, converter=attrs.converters.optional(_integer)
    )
    on_nonconvergence: Literal["warn", "raise"] = attrs.field(
        default="warn", validator=attrs.validators.in_(("warn", "raise"))
    )
    _inner_evaluations: int = attrs.field(default=0, init=False, repr=False)
    _batch_requests: tuple[DensityRequest, ...] | None = attrs.field(
        default=None, init=False, repr=False
    )

    def __attrs_post_init__(self):
        if self.max_inner_order is not None and self.max_inner_order < self.inner_order:
            raise ValueError("max_inner_order must be at least inner_order.")

    @cached_property
    def _workers(self) -> dict[int, Self]:
        return {}

    def _worker(self, order: int) -> Self:
        if self.inner_mode == "fixed" and order == self.inner_order:
            return self
        if order not in self._workers:
            self._workers[order] = attrs.evolve(
                self, inner_order=order, inner_mode="fixed", max_inner_order=None
            )
        worker = self._workers[order]
        if self._batch_requests is not None and worker._batch_density is None:
            object.__setattr__(
                worker, "_batch_density", _BatchDensityCache(worker, self._batch_requests)
            )
            object.__setattr__(worker, "_transform_cache", {})
        return worker

    def _orders(self) -> tuple[int, ...]:
        if self.inner_mode == "fixed":
            return (self.inner_order,)
        cap = self.max_inner_order or max(512, 2 * self.inner_order)
        orders = sorted(
            {
                max(8, self.inner_order // 4),
                max(8, self.inner_order // 2),
                self.inner_order,
            }
        )
        while orders[-1] < cap:
            orders.append(min(2 * orders[-1], cap))
        return tuple(orders)

    def _report(self, result: CorrelationResult | DensityResult) -> None:
        if result.accuracy_status == AccuracyStatus.NOT_CONVERGED:
            if self.on_nonconvergence == "raise":
                raise ScatteringConvergenceError(result)
            for message in result.messages:
                warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _assess(self, evaluate, *, atol, rtol, analytic=False):
        """Refine the requested observable, including its phase and Fourier cancellation."""
        previous = []
        inner_error = math.nan
        work = 0
        status = AccuracyStatus.UNVERIFIED
        messages = ()
        for order in (self.inner_order,) if analytic else self._orders():
            worker = self._worker(order)
            before = worker._inner_evaluations
            value, outer_error, notes = evaluate(worker, atol / 16, rtol / 16)
            work += worker._inner_evaluations - before
            target = max(atol, rtol * abs(value))
            # Outer integration noise must not dominate the refinement comparison.
            if not notes and math.isfinite(outer_error) and outer_error > target / 4:
                before = worker._inner_evaluations
                value, outer_error, notes = evaluate(worker, target / 32, 0.0)
                work += worker._inner_evaluations - before
                target = max(atol, rtol * abs(value))
            previous.append(value)
            finite = np.isfinite(value) and math.isfinite(outer_error)
            if self.inner_mode == "fixed" or analytic:
                if analytic:
                    inner_error = 0.0
                    status = AccuracyStatus.CONVERGED
                if notes or not finite or outer_error > target / 4:
                    status = AccuracyStatus.NOT_CONVERGED
                    messages = tuple(notes) or (
                        "Outer integration did not meet its error budget.",
                    )
                break
            if len(previous) >= 3:
                inner_error = 4 * max(
                    abs(previous[-1] - previous[-2]), abs(previous[-2] - previous[-3])
                )
                if (
                    finite
                    and not notes
                    and order >= self.inner_order
                    and outer_error <= target / 4
                    and inner_error <= 3 * target / 4
                ):
                    status = AccuracyStatus.CONVERGED
                    break
            if notes or not finite:
                status = AccuracyStatus.NOT_CONVERGED
                messages = tuple(notes) or (
                    "Nonfinite scattering quadrature result; accuracy is unverified.",
                )
                break
        else:
            status = AccuracyStatus.NOT_CONVERGED
        if (
            self.inner_mode == "auto"
            and not analytic
            and status != AccuracyStatus.CONVERGED
        ):
            status = AccuracyStatus.NOT_CONVERGED
            messages += (
                f"Requested accuracy is unverified: refinement stopped at inner order {order} "
                f"(estimated inner error {inner_error:.3g}, outer error {outer_error:.3g}, "
                f"target {target:.3g}).",
            )
        return (
            value,
            outer_error,
            inner_error,
            status,
            0 if analytic else order,
            work,
            tuple(dict.fromkeys(messages)),
        )

    _batch_density: _BatchDensityCache | None = attrs.field(
        default=None, init=False, repr=False
    )
    _transform_cache: dict[tuple, tuple[complex, float, tuple[str, ...]]] | None = (
        attrs.field(default=None, init=False, repr=False)
    )

    @cached_property
    def _quadrature(self) -> tuple[RealSeries, RealSeries]:
        nodes, weights = leggauss(self.inner_order)
        return (nodes + 1) / 2, weights / 2

    @cached_property
    def _transmission_groups(
        self,
    ) -> tuple[RealSeries, np.ndarray[tuple[int], np.dtype[np.intp]]]:
        return np.unique(self.transmissions[self.transmissions > 0], return_counts=True)

    @cached_property
    def _channel_representatives(self) -> np.ndarray:
        _, first, inverse = np.unique(
            self.transmissions, return_index=True, return_inverse=True
        )
        representatives = first[inverse]
        representatives.flags.writeable = False
        return representatives

    def _canonical_request(self, kind: Kernel, i: int, j: int) -> DensityRequest:
        if kind == "Q":
            return kind, 0, 0
        a, b = (
            int(self._channel_representatives[i]),
            int(self._channel_representatives[j]),
        )
        return kind, min(a, b), max(a, b)

    @cached_property
    def _cached_density(self) -> DensityCache:
        return cast(DensityCache, cast(object, lru_cache(maxsize=8192)(self._density)))

    def spectral_density_result(
        self,
        p: float,
        kind: str,
        i: int,
        j: int,
        *,
        atol: float = 1e-10,
        rtol: float = 1e-8,
    ) -> DensityResult:
        if kind not in ("B", "D"):
            raise ValueError("`kind` must be 'B' or 'D'.")
        if not math.isfinite(p) or p < 0:
            raise ValueError("`p` must be finite and nonnegative.")
        if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) <= 0:
            raise ValueError("Density tolerances must be finite and positive.")
        i, j = self._index(i), self._index(j)
        closed = self.transmissions[i] == 0 or self.transmissions[j] == 0
        if (
            not closed
            and kind == "D"
            and (self.transmissions[i] == 1 or self.transmissions[j] == 1)
        ):
            raise ValueError("The D kernel is unused when either mean S is zero.")
        if p == 0 or closed:
            value = (
                self.transmissions[i] * self.transmissions[j] / self._time_divisor
                if kind == "B" and not closed
                else 0.0
            )
            return DensityResult(
                value=float(value),
                inner_error_estimate=0.0,
                accuracy_status=AccuracyStatus.CONVERGED,
                inner_order_used=0,
                inner_evaluations=0,
            )
        damping = math.exp(-self.absorption * p / self._time_divisor)

        def evaluate(worker, _atol, _rtol):
            return (
                worker._cached_density(float(p), *worker._canonical_request(kind, i, j))
                * damping,
                0.0,
                (),
            )

        value, _, error, status, order, work, messages = self._assess(
            evaluate, atol=atol, rtol=rtol
        )
        result = DensityResult(
            value=float(value),
            inner_error_estimate=error,
            accuracy_status=status,
            inner_order_used=order,
            inner_evaluations=work,
            messages=messages,
        )
        self._report(result)
        return result

    def spectral_density(
        self,
        p: float,
        kind: str,
        i: int,
        j: int,
        *,
        atol: float = 1e-10,
        rtol: float = 1e-8,
    ) -> float:
        return self.spectral_density_result(p, kind, i, j, atol=atol, rtol=rtol).value

    def time_density_result(
        self,
        t: float,
        kind: str,
        i: int,
        j: int,
        *,
        atol: float = 1e-10,
        rtol: float = 1e-8,
    ) -> DensityResult:
        result = self.spectral_density_result(
            self._time_divisor * t, kind, i, j, atol=atol / self._time_divisor, rtol=rtol
        )
        return attrs.evolve(
            result,
            value=self._time_divisor * result.value,
            inner_error_estimate=self._time_divisor * result.inner_error_estimate,
        )

    def time_density(
        self,
        t: float,
        kind: str,
        i: int,
        j: int,
        *,
        atol: float = 1e-10,
        rtol: float = 1e-8,
    ) -> float:
        return self.time_density_result(t, kind, i, j, atol=atol, rtol=rtol).value

    def clear_cache(self) -> None:
        self._cached_density.cache_clear()
        for worker in self._workers.values():
            worker.clear_cache()
        self._workers.clear()

    def wigner_delay_correlations(
        self, epsilon_over_d: Iterable[float], *, atol: float = 1e-7, rtol: float = 1e-6
    ) -> CorrelationGridResult:
        grid = np.asarray(tuple(epsilon_over_d), dtype=float)
        if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid)):
            raise ValueError("Delay separations must be a nonempty finite vector.")
        if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) <= 0:
            raise ValueError("Quadrature tolerances must be finite and positive.")
        if self.absorption:
            raise ValueError("The pole-sum Wigner delay requires lossless scattering.")
        active = int(np.count_nonzero(self.transmissions))
        results = []
        reused = {}
        object.__setattr__(self, "_batch_requests", (("Q", 0, 0),))
        try:
            for eps in _canonical_separations(grid):
                if not active or (eps == 0 and self.dyson_index * active <= 2):
                    note = (
                        "No transmitting channels; normalized delay theory is undefined."
                        if not active
                        else "The zero-separation Wigner delay variance diverges (beta*M <= 2)."
                    )
                    results.append(
                        CorrelationResult(
                            value=complex(math.nan),
                            outer_error=math.nan,
                            inner_order=self.inner_order,
                            accuracy_status=AccuracyStatus.UNDEFINED,
                            messages=(note,),
                        )
                    )
                    continue
                frequency = float(abs(2 * np.pi * eps / self._time_divisor))
                if frequency not in reused:

                    def evaluate(worker, aa, rr, frequency=frequency):
                        return worker._transform(
                            "Q", 0, 0, frequency, atol=aa, rtol=rr, limit=200, cycles=100
                        )

                    value, outer, inner, status, order, work, notes = self._assess(
                        evaluate, atol=atol, rtol=rtol
                    )
                    result = CorrelationResult(
                        value=complex(value.real),
                        outer_error=outer,
                        inner_order=self.inner_order,
                        inner_error_estimate=inner,
                        accuracy_status=status,
                        inner_order_used=order,
                        inner_evaluations=work,
                        messages=notes,
                    )
                    self._report(result)
                    reused[frequency] = result
                result = reused[frequency]
                results.append(result)
        finally:
            self._release_batch()
        return self._grid_result(
            [results], work=sum(r.inner_evaluations for r in reused.values())
        )

    def _release_batch(self) -> None:
        object.__setattr__(self, "_batch_requests", None)
        for worker in (self, *self._workers.values()):
            object.__setattr__(worker, "_batch_density", None)
            object.__setattr__(worker, "_transform_cache", None)

    def _grid_result(
        self, rows: Sequence[Sequence[CorrelationResult]], *, work: int
    ) -> CorrelationGridResult:
        return CorrelationGridResult(
            value=np.array([[r.value for r in row] for row in rows]),
            outer_error=np.array([[r.outer_error for r in row] for row in rows]),
            inner_order=self.inner_order,
            messages=tuple(tuple(r.messages for r in row) for row in rows),
            inner_error_estimate=np.array(
                [[r.inner_error_estimate for r in row] for row in rows]
            ),
            accuracy_status=np.array(
                [[r.accuracy_status for r in row] for row in rows], dtype=np.int8
            ),
            inner_order_used=np.array(
                [[r.inner_order_used for r in row] for row in rows], dtype=np.intp
            ),
            inner_evaluations=work,
        )

    def correlations(
        self,
        epsilon_over_d: Iterable[float],
        correlation_indices: Iterable[ChannelIndices],
        *,
        atol: float = 1e-7,
        rtol: float = 1e-6,
        limit: int = 200,
        cycles: int = 100,
    ) -> CorrelationGridResult:
        grid = np.asarray(tuple(epsilon_over_d), dtype=np.float64)
        if grid.ndim != 1 or not len(grid) or not np.all(np.isfinite(grid)):
            raise ValueError(
                "Separations must be a nonempty finite one-dimensional iterable."
            )
        components = tuple(to_channel_indices(row) for row in correlation_indices)
        if not components:
            raise ValueError("At least one correlation component is required.")
        for row in components:
            for index in row:
                self._index(index)
        requests = tuple(
            dict.fromkeys(
                self._canonical_request(kind, i, j)
                for row in components
                for kind, i, j, _ in self._kernels(row)
            )
        )
        rows: list[list[CorrelationResult]] = [[] for _ in components]
        object.__setattr__(self, "_batch_requests", requests)
        if self.inner_mode == "fixed":
            object.__setattr__(self, "_batch_density", _BatchDensityCache(self, requests))
            object.__setattr__(self, "_transform_cache", {})
        work = 0
        try:
            for epsilon in _canonical_separations(grid):
                for component, row in enumerate(components):
                    result = self.correlation(
                        float(epsilon),
                        *row,
                        atol=atol,
                        rtol=rtol,
                        limit=limit,
                        cycles=cycles,
                    )
                    rows[component].append(result)
                    work += result.inner_evaluations
        finally:
            self._release_batch()
        return self._grid_result(rows, work=work)

    def correlation(
        self,
        epsilon_over_d: float,
        a: int,
        b: int,
        c: int,
        d: int,
        *,
        atol: float = 1e-7,
        rtol: float = 1e-6,
        limit: int = 200,
        cycles: int = 100,
    ) -> CorrelationResult:
        return self._correlation_result(
            epsilon_over_d, a, b, c, d, atol=atol, rtol=rtol, limit=limit, cycles=cycles
        )

    def _correlation_result(
        self,
        epsilon_over_d: float,
        a: int,
        b: int,
        c: int,
        d: int,
        *,
        atol: float = 1e-7,
        rtol: float = 1e-6,
        limit: int = 200,
        cycles: int = 100,
        disconnected: complex = 0j,
    ) -> CorrelationResult:
        if not math.isfinite(epsilon_over_d):
            raise ValueError("`epsilon_over_d` must be finite.")
        if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) <= 0:
            raise ValueError("`atol` and `rtol` must be positive and finite.")
        limit, cycles = _integer(limit), _integer(cycles)
        if limit < 1 or cycles < 3:
            raise ValueError("Require `limit` >= 1 and `cycles` >= 3.")

        indices = self._index(a), self._index(b), self._index(c), self._index(d)
        if not self._kernels(indices):
            return CorrelationResult(
                value=disconnected,
                outer_error=0.0,
                inner_order=self.inner_order,
                inner_error_estimate=0.0,
                accuracy_status=AccuracyStatus.CONVERGED,
            )

        def evaluate(worker, aa, rr):
            value, error, notes = worker._evaluate(
                float(epsilon_over_d),
                indices,
                atol=aa,
                rtol=rr,
                limit=limit,
                cycles=cycles,
            )
            return value + disconnected, error, notes

        value, error, inner, status, order, work, messages = self._assess(
            evaluate,
            atol=atol,
            rtol=rtol,
            analytic=(
                self.dyson_index == 2
                and np.count_nonzero(self.transmissions) == 1
                and self._kernels(indices)[0][0] == "E"
            ),
        )
        result = CorrelationResult(
            value=value,
            outer_error=error,
            inner_order=self.inner_order,
            messages=messages,
            inner_error_estimate=inner,
            accuracy_status=status,
            inner_order_used=order,
            inner_evaluations=work,
        )
        self._report(result)
        return result

    def full_correlation(
        self,
        epsilon_over_d: float,
        a: int,
        b: int,
        c: int,
        d: int,
        *,
        atol: float = 1e-7,
        rtol: float = 1e-6,
        limit: int = 200,
        cycles: int = 100,
    ) -> CorrelationResult:
        a, b, c, d = (self._index(index) for index in (a, b, c, d))
        disconnected = (
            complex(self.mean_s[a]) * complex(self.mean_s[c]).conjugate()
            if a == b and c == d
            else 0j
        )
        return self._correlation_result(
            epsilon_over_d,
            a,
            b,
            c,
            d,
            atol=atol,
            rtol=rtol,
            limit=limit,
            cycles=cycles,
            disconnected=disconnected,
        )

    def _index(self, index: int) -> int:
        index = _integer(index)
        if not 0 <= index < len(self.transmissions):
            raise IndexError("Channel index is outside `transmissions`.")

        return index

    @abstractmethod
    def _density(self, p: float, kind: Kernel, i: int, j: int) -> float:
        raise NotImplementedError()

    @abstractmethod
    def _density_many(
        self, p: float, requests: tuple[tuple[Kernel, int, int], ...]
    ) -> np.ndarray:
        raise NotImplementedError()

    def _transform(
        self,
        kind: Kernel,
        i: int,
        j: int,
        r: float,
        *,
        atol: float,
        rtol: float,
        limit: int,
        cycles: int,
    ) -> tuple[complex, float, tuple[str, ...]]:
        i, j = min(i, j), max(i, j)

        def density(p: float) -> float:
            cache = (
                self._batch_density
                if self._batch_density is not None
                else self._cached_density
            )
            value = cache(float(p), kind, i, j)
            return (
                value * math.exp(-self.absorption * p / self._time_divisor)
                if self.absorption
                else value
            )

        messages: list[str] = []
        corner = float(self._time_divisor)
        head_scale = min(
            corner, corner / (float(np.sum(self.transmissions)) + self.absorption)
        )
        edges = [0.0, head_scale]
        while edges[-1] < corner:
            edges.append(min(2 * edges[-1], corner))

        frequency = abs(r)
        fourier_start = max(corner, 1 / frequency) if frequency else corner
        while edges[-1] < fourier_start:
            edges.append(min(2 * edges[-1], fourier_start))

        piece_atol = atol / (2 * len(edges))

        def integrate(
            function: Callable[[float], float],
            lower: float,
            upper: float,
            *,
            weight: str | None = None,
        ) -> tuple[float, float]:
            arguments: dict[str, object] = {}
            if weight is not None:
                arguments.update(weight=weight, wvar=frequency, limlst=cycles)
            result = cast(Callable[..., QuadratureOutput], quad)(
                function,
                lower,
                upper,
                full_output=1,
                epsabs=piece_atol,
                epsrel=rtol,
                limit=limit,
                **arguments,
            )
            if len(result) > 3:
                messages.append(str(result[3]))

            return float(result[0]), float(result[1])

        real, sine, error = 0.0, 0.0, 0.0
        for lower, upper in zip(edges[:-1], edges[1:], strict=True):
            value, change = integrate(
                density, lower, upper, weight="cos" if frequency else None
            )
            real += value
            error += change
            if frequency and kind != "Q":
                value, change = integrate(density, lower, upper, weight="sin")
                sine += value
                error += change

        if not frequency:
            scale = max(1.0, 1 / max(float(np.max(self.transmissions)), self.absorption))
            tail, change = integrate(
                lambda x: scale * density(corner + scale * x), 0, np.inf
            )
            return complex(real + tail), error + change, tuple(messages)

        tail, change = integrate(density, fourier_start, np.inf, weight="cos")
        real += tail
        error += change
        if kind == "Q":
            return complex(real), error, tuple(messages)
        tail, change = integrate(density, fourier_start, np.inf, weight="sin")

        return (
            complex(real, -math.copysign(1.0, r) * (sine + tail)),
            error + change,
            tuple(messages),
        )

    def _kernels(self, indices: ChannelIndices) -> list[tuple[Kernel, int, int, complex]]:
        a, b, c, d = indices
        kernels: list[tuple[Kernel, int, int, complex]] = []
        if a == b == c == d:
            return [("E", a, a, 1 + 0j)] if self.transmissions[a] else []
        if a == b and c == d:
            prefactor = (
                complex(cast(np.complexfloating, self.mean_s[a]))
                * complex(cast(np.complexfloating, self.mean_s[c])).conjugate()
            )
            if prefactor != 0 and self.transmissions[a] * self.transmissions[c] > 0:
                kernels.append(("D", a, c, complex(prefactor)))

        multiplicity = int(a == c and b == d) + int(
            self.dyson_index == 1 and a == d and b == c
        )
        if multiplicity and self.transmissions[a] * self.transmissions[b] > 0:
            kernels.append(("B", a, b, complex(multiplicity)))

        return kernels

    def _evaluate(
        self,
        epsilon_over_d: float,
        indices: ChannelIndices,
        *,
        atol: float,
        rtol: float,
        limit: int,
        cycles: int,
    ) -> tuple[complex, float, tuple[str, ...]]:
        value, error = 0j, 0.0
        messages: tuple[str, ...] = ()
        frequency = 2 * np.pi * epsilon_over_d / self._time_divisor
        for kind, i, j, prefactor in self._kernels(indices):
            kind, i, j = self._canonical_request(kind, i, j)
            kernel_atol = atol / abs(prefactor)
            key = (kind, i, j, abs(frequency), kernel_atol, rtol, limit, cycles)
            cache = self._transform_cache
            if cache is not None and key in cache:
                kernel, change, notes = cache[key]
            else:
                kernel, change, notes = self._transform(
                    kind,
                    i,
                    j,
                    abs(frequency),
                    atol=kernel_atol,
                    rtol=rtol,
                    limit=limit,
                    cycles=cycles,
                )
                if cache is not None:
                    cache[key] = (kernel, change, notes)
            if frequency < 0:
                kernel = kernel.conjugate()
            value += prefactor * kernel
            error += abs(prefactor) * change
            messages += notes
        return value, error, messages


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class VWZ(_ScatteringCorrelation):
    dyson_index: ClassVar[int] = 1
    _time_divisor: ClassVar[int] = 2

    @override
    def _density(self, p: float, kind: Kernel, i: int, j: int) -> float:
        return float(self._density_many(p, ((kind, i, j),))[0])

    @override
    def _density_many(self, p: float, requests: tuple[DensityRequest, ...]) -> np.ndarray:
        x, w = self._quadrature
        groups, counts = self._transmission_groups
        kinds, first, second = _request_arrays(requests)
        values, work = goe_density(
            p, x, w, self.transmissions, groups, counts, kinds, first, second
        )
        object.__setattr__(self, "_inner_evaluations", self._inner_evaluations + work)
        return values


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class GUECorrelation(_ScatteringCorrelation):
    dyson_index: ClassVar[int] = 2
    _time_divisor: ClassVar[int] = 1

    @override
    def _density(self, p: float, kind: Kernel, i: int, j: int) -> float:
        return float(self._density_many(p, ((kind, i, j),))[0])

    @override
    def _density_many(
        self, p: float, requests: tuple[tuple[Kernel, int, int], ...]
    ) -> np.ndarray:
        x, weights = self._quadrature
        groups, counts = self._transmission_groups
        values, work = gue_density(
            p, x, weights, self.transmissions, groups, counts, requests
        )
        object.__setattr__(self, "_inner_evaluations", self._inner_evaluations + work)
        return values


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class EricsonCorrelation:
    transmissions: RealSeries = attrs.field(converter=_convert_transmissions, repr=False)
    dyson_index: int = attrs.field(
        converter=_integer, validator=attrs.validators.in_((1, 2))
    )
    absorption: float = attrs.field(default=0.0, converter=to_absorption)

    def wigner_delay_correlations(
        self, epsilon_over_d: Iterable[float], *, atol: float = 1e-7, rtol: float = 1e-6
    ) -> CorrelationGridResult:
        grid = np.asarray(tuple(epsilon_over_d), dtype=float)
        if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid)):
            raise ValueError("Delay separations must be a nonempty finite vector.")
        if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) <= 0:
            raise ValueError("Quadrature tolerances must be finite and positive.")
        if self.absorption:
            raise ValueError("The Wigner delay reference requires lossless scattering.")
        rate = float(np.sum(self.transmissions))
        values = np.full((1, len(grid)), np.nan, dtype=complex)
        errors = np.full(values.shape, np.nan)
        notes: list[tuple[str, ...]] = []
        transforms: dict[float, tuple[complex, float, tuple[str, ...]]] = {}
        for index, epsilon in enumerate(_canonical_separations(grid)):
            if not rate:
                notes.append(
                    ("No transmitting channels; normalized delay theory is undefined.",)
                )
                continue
            key = abs(float(epsilon))
            if key not in transforms:
                transforms[key] = self._spectral_transform(rate, key, atol, rtol)
            value, error, messages = transforms[key]
            values[0, index] = 2 * value.real
            errors[0, index] = 2 * error
            notes.append(messages)
        return CorrelationGridResult(
            value=values,
            outer_error=errors,
            inner_order=0,
            messages=(tuple(notes),),
            inner_error_estimate=np.zeros(values.shape),
            accuracy_status=_outer_status(values, errors, (tuple(notes),), atol, rtol),
        )

    def correlations(
        self,
        epsilon_over_d: Iterable[float],
        correlation_indices: Iterable[ChannelIndices],
        *,
        atol: float = 1e-7,
        rtol: float = 1e-6,
    ) -> CorrelationGridResult:
        grid = np.asarray(tuple(epsilon_over_d), dtype=np.float64)
        components = tuple(to_channel_indices(row) for row in correlation_indices)
        if (
            grid.ndim != 1
            or not grid.size
            or not np.all(np.isfinite(grid))
            or not components
        ):
            raise ValueError(
                "A finite separation grid and correlation components are required."
            )
        if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) <= 0:
            raise ValueError("Quadrature tolerances must be finite and positive.")
        if any(index >= len(self.transmissions) for row in components for index in row):
            raise IndexError("Channel index is outside `transmissions`.")
        rate = float(np.sum(self.transmissions)) + self.absorption
        values = np.zeros((len(components), len(grid)), dtype=np.complex128)
        errors = np.zeros(values.shape)
        messages: list[tuple[tuple[str, ...], ...]] = []
        transforms: dict[float, tuple[complex, float, tuple[str, ...]]] = {}
        canonical = _canonical_separations(grid)
        for component, (a, b, c, d) in enumerate(components):
            direct = (
                (
                    int(a == c and b == d)
                    + int(self.dyson_index == 1 and a == d and b == c)
                )
                * self.transmissions[a]
                * self.transmissions[b]
            )
            spectral = (
                int(a == b and c == d) * self.transmissions[a] * self.transmissions[c]
            )
            notes = []
            for index, epsilon in enumerate(canonical):
                row_notes: tuple[str, ...] = ()
                if rate and (direct or spectral):
                    z = rate + 2j * np.pi * epsilon
                    values[component, index] = direct / z
                    if spectral:
                        key = abs(float(epsilon))
                        if key not in transforms:
                            transforms[key] = self._spectral_transform(
                                rate, key, atol, rtol
                            )
                        transform, error, row_notes = transforms[key]
                        values[component, index] += spectral * (
                            transform.conjugate() if epsilon < 0 else transform
                        )
                        errors[component, index] = spectral * error
                notes.append(row_notes)
            messages.append(tuple(notes))
        return CorrelationGridResult(
            value=values,
            outer_error=errors,
            inner_order=0,
            messages=tuple(messages),
            inner_error_estimate=np.zeros(values.shape),
            accuracy_status=_outer_status(values, errors, tuple(messages), atol, rtol),
        )

    def correlation(
        self,
        epsilon_over_d: float,
        a: int,
        b: int,
        c: int,
        d: int,
        *,
        atol: float = 1e-7,
        rtol: float = 1e-6,
    ) -> CorrelationResult:
        result = self.correlations([epsilon_over_d], [(a, b, c, d)], atol=atol, rtol=rtol)
        return CorrelationResult(
            value=complex(result.value[0, 0]),
            outer_error=float(result.outer_error[0, 0]),
            inner_order=0,
            messages=result.messages[0][0],
            inner_error_estimate=float(result.inner_error_estimate[0, 0]),
            accuracy_status=AccuracyStatus(result.accuracy_status[0, 0]),
        )

    def _spectral_transform(
        self, rate: float, epsilon: float, atol: float, rtol: float
    ) -> tuple[complex, float, tuple[str, ...]]:
        z = rate + 2j * np.pi * epsilon
        if self.dyson_index == 2:
            return complex(-np.expm1(-z) / z**2), 0.0, ()
        frequency = 2 * np.pi * epsilon
        notes = []

        def density(t: float) -> float:
            if rate < 1 and t > 1:
                x = 0.5 / t
                if x < 0.1:
                    form_factor = sum(
                        x ** (2 * power) / (2 * power + 1) for power in range(1, 9)
                    )
                else:
                    form_factor = math.atanh(x) / x - 1
            else:
                form_factor = float(
                    connected_bulk_sff(
                        np.array([2 * np.pi * t]), dyson_index=1, dimension=1
                    )[0]
                )
                if rate < 1:
                    form_factor = 1 - form_factor
            return form_factor * math.exp(-rate * t)

        edges = [0.0, min(1.0, 1 / rate)]
        while edges[-1] < 1:
            edges.append(min(2 * edges[-1], 1.0))
        value, error = 0j, 0.0
        for part in ("cos", "sin") if frequency else ("cos",):
            total = 0.0
            for lower, upper in zip(edges[:-1], edges[1:], strict=True):
                result = quad(
                    lambda t, part=part: (
                        density(t)
                        * (
                            math.cos(frequency * t)
                            if part == "cos"
                            else math.sin(frequency * t)
                        )
                    ),
                    lower,
                    upper,
                    epsabs=atol / (2 * len(edges)),
                    epsrel=rtol,
                    full_output=1,
                    limit=200,
                )
                total += result[0]
                error += result[1]
                if len(result) > 3:
                    notes.append(str(result[3]))
            kwargs = dict(weight=part, wvar=frequency, limlst=100) if frequency else {}
            result = cast(Callable[..., QuadratureOutput], quad)(
                density,
                1,
                np.inf,
                epsabs=atol / 4,
                epsrel=rtol,
                full_output=1,
                limit=200,
                **kwargs,
            )
            total += result[0]
            error += result[1]
            if len(result) > 3:
                notes.append(str(result[3]))
            value += total if part == "cos" else -1j * total
        for note in dict.fromkeys(notes):
            warnings.warn(note, RuntimeWarning, stacklevel=2)
        return (
            complex(1 / z - value if rate < 1 else value),
            float(error),
            tuple(dict.fromkeys(notes)),
        )
