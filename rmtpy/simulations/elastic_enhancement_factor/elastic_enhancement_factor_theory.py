import math
import operator
import warnings
from collections.abc import Iterable
from typing import cast

import attrs
import numpy as np
from scipy.integrate import quad

from ...compounds import CompoundEnsemble
from ...grids import to_increasing_energy_grid
from ...universal import connected_bulk_sff
from ..coupling_sweep import normalize_coupling_multipliers
from ..scattering_theory import (
    ScatteringTheoryInputs,
    evaluate_scattering_correlations,
    predict_scattering_inputs,
)
from .couplings import to_channel_pairs

type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type RealSeries = np.ndarray[tuple[int], np.dtype[np.floating]]


def positive_tolerance(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Quadrature tolerances must be real numbers.")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Quadrature tolerances must be positive and finite.")
    return value


def to_ericson_t(value: object) -> RealSeries:
    grid = to_increasing_energy_grid(cast(RealSeries, value))
    if np.any(grid < 0):
        raise ValueError("Total transmissions must be nonnegative.")
    return grid


@attrs.frozen(kw_only=True, eq=False)
class EnhancementReference:
    value: RealArray
    absolute_error: RealArray
    messages: tuple[str, ...]


@attrs.frozen(kw_only=True, eq=False)
class CorrelationEnhancementReference:
    inputs: tuple[ScatteringTheoryInputs, ...]
    elastic_variance: RealArray
    inelastic_variance: RealArray
    enhancement: RealArray
    elastic_outer_error: RealArray
    inelastic_outer_error: RealArray
    elastic_inner_error_estimate: np.ndarray
    elastic_accuracy_status: np.ndarray
    elastic_inner_order_used: np.ndarray
    inelastic_inner_error_estimate: np.ndarray
    inelastic_accuracy_status: np.ndarray
    inelastic_inner_order_used: np.ndarray
    inner_evaluations: np.ndarray
    elastic_messages: tuple[tuple[tuple[tuple[str, ...], ...], ...], ...]
    inelastic_messages: tuple[tuple[tuple[str, ...], ...], ...]


def _enhancement_ratio(elastic: RealArray, inelastic: RealArray) -> RealArray:
    ratio = np.full(inelastic.shape, np.nan)
    valid = (
        np.all(np.isfinite(elastic) & (elastic >= 0), axis=-1)
        & np.isfinite(inelastic)
        & (inelastic > 0)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        numerator = np.sqrt(elastic[..., 0]) * np.sqrt(elastic[..., 1])
        np.divide(numerator, inelastic, out=ratio, where=valid)
    ratio[~np.isfinite(ratio)] = np.nan
    return ratio


def correlation_enhancement_reference(
    *,
    compound: CompoundEnsemble,
    coupling_multipliers: Iterable[float],
    channel_pairs: Iterable[tuple[int, int]],
    inner_order: int = 64,
    inner_mode: str = "auto",
    max_inner_order: int | None = None,
    on_nonconvergence: str = "warn",
    atol: float = 1e-9,
    rtol: float = 1e-8,
    prepared_inputs: tuple[ScatteringTheoryInputs, ...] | None = None,
) -> CorrelationEnhancementReference:
    pairs = to_channel_pairs(channel_pairs)
    strengths = normalize_coupling_multipliers(coupling_multipliers)
    if prepared_inputs is not None and len(prepared_inputs) != len(strengths):
        raise ValueError("Prepared transmission inputs must match the coupling grid.")
    components = tuple(
        dict.fromkeys(
            row for a, b in pairs for row in ((a, a, a, a), (b, b, b, b), (a, b, a, b))
        )
    )
    elastic_rows = np.array(
        [
            (components.index((a, a, a, a)), components.index((b, b, b, b)))
            for a, b in pairs
        ]
    )
    inelastic_rows = [components.index((a, b, a, b)) for a, b in pairs]
    shape = (2, len(strengths), len(pairs))
    elastic, inelastic = np.empty((*shape, 2)), np.empty(shape)
    elastic_error, inelastic_error = np.empty((*shape, 2)), np.empty(shape)
    elastic_messages: list[list[tuple[tuple[str, ...], ...]]] = [[], []]
    inelastic_messages: list[list[tuple[str, ...]]] = [[], []]
    diagnostics = {}
    for prefix in ("elastic", "inelastic"):
        layout = (*shape, 2) if prefix == "elastic" else shape
        for suffix in ("inner_error_estimate", "accuracy_status", "inner_order_used"):
            diagnostics[f"{prefix}_{suffix}"] = np.zeros(
                layout, dtype=float if suffix == "inner_error_estimate" else np.int64
            )
    diagnostics["inner_evaluations"] = np.zeros(shape[:2], dtype=np.int64)
    inputs = []
    for strength_index, multiplier in enumerate(strengths):
        predicted = (
            prepared_inputs[strength_index]
            if prepared_inputs is not None
            else predict_scattering_inputs(
                compound=compound, coupling_multiplier=multiplier
            )
        )
        inputs.append(predicted)
        references = evaluate_scattering_correlations(
            inputs=predicted,
            epsilon_over_d=(0.0,),
            correlation_indices=components,
            inner_order=inner_order,
            inner_mode=inner_mode,
            max_inner_order=max_inner_order,
            on_nonconvergence=on_nonconvergence,
            atol=atol,
            rtol=rtol,
        )
        for beta, reference in enumerate(references):
            for prefix, rows in (
                ("elastic", elastic_rows),
                ("inelastic", inelastic_rows),
            ):
                for suffix in (
                    "inner_error_estimate",
                    "accuracy_status",
                    "inner_order_used",
                ):
                    diagnostics[f"{prefix}_{suffix}"][beta, strength_index] = getattr(
                        reference, suffix
                    )[rows, 0]
            diagnostics["inner_evaluations"][beta, strength_index] = (
                reference.inner_evaluations
            )
            elastic[beta, strength_index] = np.real(reference.value[elastic_rows, 0])
            elastic_error[beta, strength_index] = reference.outer_error[elastic_rows, 0]
            elastic_messages[beta].append(
                tuple(
                    tuple("\n".join(reference.messages[row][0]) for row in rows)
                    for rows in elastic_rows
                )
            )
            inelastic[beta, strength_index] = np.real(reference.value[inelastic_rows, 0])
            inelastic_error[beta, strength_index] = reference.outer_error[
                inelastic_rows, 0
            ]
            inelastic_messages[beta].append(
                tuple("\n".join(reference.messages[row][0]) for row in inelastic_rows)
            )
    return CorrelationEnhancementReference(
        **diagnostics,
        inputs=tuple(inputs),
        elastic_variance=elastic,
        inelastic_variance=inelastic,
        enhancement=_enhancement_ratio(elastic, inelastic),
        elastic_outer_error=elastic_error,
        inelastic_outer_error=inelastic_error,
        elastic_messages=tuple(tuple(rows) for rows in elastic_messages),
        inelastic_messages=tuple(tuple(rows) for rows in inelastic_messages),
    )


def _bulk_form_factor(tau: float, beta: int) -> float:
    return float(
        connected_bulk_sff(np.array([2 * np.pi * tau]), dyson_index=beta, dimension=1)[0]
    )


def _cluster_form_factor(tau: float, beta: int) -> float:
    if beta == 1 and tau > 5:
        x = 0.5 / tau
        return sum(x ** (2 * p) / (2 * p + 1) for p in range(1, 12))
    return 1 - _bulk_form_factor(tau, beta)


def _transform(t: float, beta: int, atol: float, rtol: float) -> tuple[float, float, str]:
    if t < 1:
        edges = [0.0, 1.0, math.inf if beta == 1 else 2.0]

        def integrand(tau: float) -> float:
            return math.exp(-t * tau) * _cluster_form_factor(tau, beta)

        factor = -t
        offset = 1 + 2 / beta
    else:
        edges = [0.0, 1.0]
        while edges[-1] < t:
            edges.append(min(2 * edges[-1], t))
        if beta == 4:
            edges.append(2 * t if t <= np.finfo(float).max / 2 else math.inf)
        if math.isfinite(edges[-1]):
            edges.append(math.inf)

        def integrand(u: float) -> float:
            damping = math.exp(-u)
            if damping == 0:
                return 0.0
            return damping * _bulk_form_factor(u / t, beta)

        factor = 1.0
        offset = 2 / beta

    total, error = 0.0, 0.0
    messages = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        result = quad(
            integrand,
            lower,
            upper,
            epsabs=atol / (len(edges) - 1),
            epsrel=rtol,
            full_output=1,
            limit=200,
        )
        total += result[0]
        error += result[1]
        if len(result) > 3:
            messages.append(str(result[3]))
    message = "\n".join(dict.fromkeys(messages))
    if message:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return offset + factor * total, abs(factor) * error, message


def elastic_enhancement_reference(
    total_transmission: Iterable[float] | RealArray,
    *,
    dyson_index: int,
    atol: float = 1e-9,
    rtol: float = 1e-8,
) -> EnhancementReference:
    if isinstance(dyson_index, (bool, np.bool_)):
        raise TypeError("The Dyson index must be an integer.")
    beta = operator.index(dyson_index)
    if beta not in (1, 2, 4):
        raise ValueError("Enhancement references support Dyson indices 1, 2, and 4.")
    atol, rtol = positive_tolerance(atol), positive_tolerance(rtol)
    grid = np.asarray(tuple(total_transmission), dtype=np.float64)
    if (
        grid.ndim != 1
        or not grid.size
        or not np.all(np.isfinite(grid))
        or np.any(grid < 0)
    ):
        raise ValueError("Reference transmissions must be a finite nonnegative series.")
    values, errors = np.empty_like(grid), np.zeros_like(grid)
    messages = []
    for i, t in enumerate(grid):
        message = ""
        if t == 0:
            values[i] = 1 + 2 / beta
        elif beta == 2:
            values[i] = 1 - np.expm1(-t) / t
        else:
            values[i], errors[i], message = _transform(float(t), beta, atol, rtol)
        messages.append(message)
    return EnhancementReference(
        value=values, absolute_error=errors, messages=tuple(messages)
    )
