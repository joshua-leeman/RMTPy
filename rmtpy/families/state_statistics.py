from decimal import Decimal, localcontext
from fractions import Fraction
from math import fsum, log, log1p
from sys import float_info

import numpy as np
from scipy.special import kl_div, xlogy

from ..survival_moments import SurvivalMoments, _root


def _complement(p, index):
    return p[:index].sum(axis=0) + p[index + 1 :].sum(axis=0)


_BINARY_SCALE = 1 << (float_info.mant_dig - float_info.min_exp)


def _units(value):
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << (_BINARY_SCALE.bit_length() - denominator.bit_length())


def _resolve_redistribution(rows, values, initial, partner, strata):
    name = "redistribution" if partner is None else "allowed_redistribution"
    if name not in values:
        return
    point, error = values[name], values[name + "_se"]
    n, dimension, _ = rows.shape
    # Partner leakage counts as escaped mass even with a zero residual.
    divisor = dimension - 1 - int(partner is not None)
    if dimension == 2:
        return
    p = values["populations"]
    average = _complement(p, initial) / divisor
    threshold = float_info.epsilon**0.25 * np.maximum(p, average)
    small = (abs(point) <= threshold) | (np.sqrt(n) * error <= threshold)
    small &= (average > 0) & np.isfinite(point)
    small[initial] = False
    if partner is not None:
        small[partner] = False
    scale = n * divisor * _BINARY_SCALE
    for time in np.flatnonzero(small.any(axis=0)):
        components = np.flatnonzero(small[:, time])
        totals = [0] * len(components)
        variances = [Fraction()] * len(components)
        for indices, _ in strata:
            count = len(indices)
            sums = [0] * len(components)
            squares = [0] * len(components)
            for i in indices:
                row = list(map(_units, rows[i, :, time]))
                escaped = sum(row) - row[initial]
                for k, j in enumerate(components):
                    residual = divisor * row[j] - escaped
                    sums[k] += residual
                    squares[k] += residual**2
            for k, total in enumerate(sums):
                totals[k] += total
                if count > 1:
                    variances[k] += Fraction(count * squares[k] - total**2, count - 1)
        for k, j in enumerate(components):
            point[j, time] = totals[k] / scale
            if np.isfinite(error[j, time]):
                error[j, time] = _root(variances[k] / scale**2) or 0.0


def _sensitive_comparisons(p, q):
    distance = np.max(abs(p - q), axis=0)
    tail = np.partition(q, -2, axis=0)[-2]
    threshold = float_info.epsilon**0.25 * tail
    uniform = np.ptp(q, axis=0) <= threshold
    return np.flatnonzero(
        (tail > 0) & np.isfinite(distance) & (uniform | (distance <= threshold))
    )


def _totals(rows, times):
    return {j: [sum(map(_units, col)) for col in rows[:, :, j].T] for j in times}


def _deleted_totals(rows, totals, indices):
    if not indices or not totals:
        return
    count = len(indices)
    weighted = {}
    for j, total in totals.items():
        group = [sum(map(_units, col)) for col in rows[indices, :, j].T]
        weighted[j] = [(count - 1) * a + b for a, b in zip(total, group, strict=True)]
    for i in indices:
        yield {
            j: [a - count * _units(x) for a, x in zip(column, rows[i, :, j], strict=True)]
            for j, column in weighted.items()
        }


def _fixed_loss_changes(deleted, rows, first, omitted, factor, times):
    for j in times:
        q = deleted["prediction"][:, j]
        if not np.isfinite(q).all():
            continue
        changes = {}
        for a, b, probability in zip(
            rows[first, :, j], rows[omitted, :, j], q, strict=True
        ):
            changes[probability] = changes.get(probability, 0) + _units(a) - _units(b)
        mass = sum(changes.values()) / _BINARY_SCALE
        total = deleted["populations"][:, j].sum()
        projection = sum(x * _units(y) for y, x in changes.items()) / _BINARY_SCALE**2
        deleted["hs"][j] = factor * (mass * (2 * total - factor * mass) - 2 * projection)
        if np.isfinite(deleted["kl"][j]):
            tail = fsum(y for y in q if y <= 0.5)
            deleted["kl"][j] = -factor * fsum(
                (x / _BINARY_SCALE) * (log1p(-tail) if y > 0.5 else log(y))
                for y, x in changes.items()
                if y and x
            )
            if "raw_kl" in deleted:
                deleted["raw_kl"][j] = deleted["kl"][j]


def _difference(p, q, totals=None, weight=1):
    delta = p - q
    if totals:
        for j, total in totals.items():
            if np.isfinite(q[:, j]).all():
                delta[:, j] = [
                    (x - weight * _units(y)) / (weight * _BINARY_SCALE)
                    for x, y in zip(total, q[:, j], strict=True)
                ]
    dominant = (p > 0.5) & (q > 0.5)
    other = np.where(dominant, 0, delta).sum(axis=0)
    return np.where(dominant, -other, delta)


def _cross_entropy(p, q):
    terms = -xlogy(p, q)
    dominant = q > 0.5
    tail = np.where(dominant, 0, q).sum(axis=0)
    log_dominant = np.log1p(-tail, where=dominant.any(axis=0), out=np.zeros_like(tail))
    np.multiply(-p, log_dominant, where=dominant, out=terms)
    return terms.sum(axis=0)


def _relative_entropy(p, q, delta):
    terms = kl_div(p, q)
    close = (q > 0) & (abs(delta) < 1e-3 * q)
    z = delta[close] / q[close]
    terms[close] = q[close] * z**2 * (1 / 2 + z * (-1 / 6 + z * (1 / 12 - z / 20)))
    return terms.sum(axis=0)


def _ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0
    )


def _baselines(p):
    return {
        "hs_baseline": 2 * np.sum(p[1:] * np.cumsum(p[:-1], axis=0), axis=0),
        "kl_baseline": _cross_entropy(p, p),
    }


def _losses(p, q, baseline, *, partner=None, delta=None):
    if delta is None:
        delta = _difference(p, q)
    squared = np.sum(delta**2, axis=0)
    hs = baseline["hs_baseline"] + squared
    kl = _cross_entropy(p, q)
    excess = _relative_entropy(p, q, delta)
    if partner is not None:
        leakage = (p[partner] > 0) & (q[partner] == 0)
        kl[leakage] = np.nan
        excess[leakage] = np.nan
    return {
        "distance": np.sum(abs(delta), axis=0) / 2,
        "hs": hs,
        "hs_excess": squared,
        "hs_ratio": _ratio(hs, baseline["hs_baseline"]),
        "kl": kl,
        "kl_excess": excess,
        "kl_ratio": _ratio(kl, baseline["kl_baseline"]),
    }


def score(populations, *, prediction):
    rows = np.asarray(populations)
    q = np.asarray(prediction)
    if rows.ndim != 3 or not rows.size or rows.shape[1:] != q.shape:
        raise ValueError(
            "Expected population rows by draw, basis and time and one matching prediction"
        )
    for data in (rows, q):
        if (
            data.dtype.kind not in "iuf"
            or not np.isfinite(data).all()
            or (data < 0).any()
            or (data > 1).any()
        ):
            raise ValueError("Invalid probabilities")
        if not np.allclose(
            data.sum(axis=-2), 1, rtol=0, atol=32 * len(q) * np.finfo(float).eps
        ):
            raise ValueError("Expected unit trace")
    p = rows.mean(axis=0, dtype=np.float64)
    baseline = _baselines(p)
    q = q.astype(float)
    times = [
        j
        for j in _sensitive_comparisons(p, q)
        if all(sum(map(_units, row)) == _BINARY_SCALE for row in rows[:, :, j])
    ]
    delta = _difference(p, q, _totals(rows, times), len(rows))
    return baseline | _losses(p, q, baseline, delta=delta)


def _observables(p, initial, partner):
    baseline = _baselines(p)
    escaped = _complement(p, initial)
    redistribution = p - escaped / (len(p) - 1)
    redistribution[initial] = 0
    values = baseline | {
        "populations": p,
        "survival": p[initial],
        "redistribution": redistribution,
        "purity": np.where(
            baseline["hs_baseline"] < 0.5,
            1 - baseline["hs_baseline"],
            np.sum(p**2, axis=0),
        ),
        "entropy": baseline["kl_baseline"],
    }
    if partner is not None:
        values["leakage"] = p[partner]
        if len(p) > 2:
            allowed = p - escaped / (len(p) - 2)
            allowed[[initial, partner]] = 0
            values["allowed_redistribution"] = allowed
    return values


def _close_components(group):
    return np.ptp(group, axis=0) <= np.finfo(float).eps ** 0.25 * group.max(axis=0)


def _centered_metrics(rows, indices, *, individual=False):
    n, count = len(rows), len(indices)
    with localcontext() as ctx:
        nonzero = rows[rows > 0]
        ctx.prec = 80 + int(-np.log10(nonzero.min()))
        total = [sum(map(Decimal, column)) for column in rows.T]
        group = [sum(map(Decimal, column[indices])) for column in rows.T]
        reference = None
        differences = []
        for i in indices:
            row = list(map(Decimal, rows[i]))
            if individual:
                p = row
            else:
                p = [
                    (a + (b - count * x) / (count - 1)) / n
                    for a, b, x in zip(total, group, row, strict=True)
                ]
            mass = sum(p)
            purity = sum(x * x for x in p)
            hs = mass * mass - purity
            entropy = -sum(
                x * (x if x <= Decimal("0.5") else 1 - (mass - x)).ln() for x in p if x
            )
            if individual:
                mixed = sum(x * (a - x) for x, a in zip(p, total, strict=True))
                different = mass * (sum(total) - mass) - mixed
                metrics = purity, hs, entropy, mixed, different
            else:
                metrics = purity, hs, entropy
            if reference is None:
                reference = metrics
            differences.append(
                tuple(float(x - y) for x, y in zip(metrics, reference, strict=True))
            )
    return differences


def _state_offsets(rows, indices, trace):
    if not indices:
        return None, {}
    group = rows[indices]
    close = _close_components(group)
    active = close.all(axis=0) & np.any(group != group[:1], axis=(0, 1)) & ~trace
    metrics = {
        j: _centered_metrics(rows[:, :, j], indices) for j in np.flatnonzero(active)
    }
    return close, metrics


def _deleted_means(rows, indices, count):
    if not indices:
        yield from (None for _ in range(count))
        return
    other = np.ones(len(rows), dtype=bool)
    other[indices] = False
    fixed = rows[other].sum(axis=0)
    group = rows[indices]
    constant = np.all(group == group[:1], axis=0)
    suffix = np.cumsum(group[::-1], axis=0)[::-1]
    prefix = np.zeros_like(fixed)
    for i, row in enumerate(group):
        rest = prefix + suffix[i + 1] if i + 1 < count else prefix
        mean = np.where(constant, group[0], rest / (count - 1))
        yield (fixed + count * mean) / len(rows)
        prefix += row


def _strata(state_ids, reference_ids):
    state = {key: i for i, key in enumerate(state_ids)}
    reference = {key: i for i, key in enumerate(reference_ids)}
    if len(state) != len(state_ids) or len(reference) != len(reference_ids):
        raise ValueError("Repeated draw within a cohort")
    for keys in (
        state.keys() & reference.keys(),
        state.keys() - reference.keys(),
        reference.keys() - state.keys(),
    ):
        if keys:
            yield (
                [state[k] for k in sorted(keys) if k in state],
                [reference[k] for k in sorted(keys) if k in reference],
            )


def _frame_slope(point, initial):
    deficit = point["deficit"]
    nonseed = point["prediction"].copy()
    nonseed[initial] = 0
    slope = np.divide(-nonseed, deficit, out=np.zeros_like(nonseed), where=deficit > 0)
    slope[initial] = -slope.sum(axis=0)
    return slope


def _deletion_changes(deleted, point, initial, slope, fixed_times):
    small_ratio = None
    if "power" in deleted:
        baseline = deleted["hs_baseline"]
        small = (deleted["hs_excess"] < np.finfo(float).tiny) & (baseline > 0)
        if np.any(small):
            delta = _difference(
                deleted["populations"][:, small], deleted["prediction"][:, small]
            )
            small_ratio = np.sum((delta / np.sqrt(baseline[small])) ** 2, axis=0)
    p = deleted["populations"].copy()
    p[initial] = np.where(
        point["survival"] > 0.5,
        _complement(point["populations"], initial) - _complement(p, initial),
        p[initial] - point["survival"],
    )
    deleted["populations"] = p
    deleted["survival"] = p[initial]
    deleted["purity"] = np.where(
        point["purity"] > 0.5, -deleted["hs_baseline"], deleted["purity"]
    )
    if "power" in deleted:
        change = np.where(
            point["power"] > 0.5,
            point["deficit"] - deleted["deficit"],
            deleted["power"] - point["power"],
        )
        deleted["power"] = change
        deleted["deficit"] = -change
        seed_difference = deleted["contrast"]
        if slope is not None:
            valid = np.isfinite(deleted["prediction"])
            deleted["prediction"] = np.where(valid, slope * change, np.nan)
            deleted["predicted_survival"] = deleted["prediction"][initial]
            deleted["contrast"] = p[initial].copy() - deleted["predicted_survival"]
        else:
            deleted["contrast"] = p[initial].copy()
        if fixed_times:
            deleted["contrast"][fixed_times] = seed_difference[fixed_times]
        for metric in ("hs", "kl"):
            deleted[metric + "_ratio"] = _ratio(
                deleted[metric + "_excess"], deleted[metric + "_baseline"]
            )
        if small_ratio is not None:
            deleted["hs_ratio"][small] = small_ratio


def _trace_unresolved(rows, epsilon):
    total = rows.sum(axis=1)
    peak = rows.max(axis=1)
    rounding = 8 * rows.shape[1] * np.finfo(float).eps
    budget = rounding + np.sqrt(epsilon) * (total - peak)
    return ((peak > 1) | (abs(total - 1) > budget)).any(axis=0)


def _standalone_survival(values, rows, initial, trace):
    for time in np.flatnonzero(~trace):
        moments = SurvivalMoments()
        for populations in rows[:, :, time]:
            moments = moments.merge(SurvivalMoments.observation(populations, initial))
        result, _ = moments.estimates()
        values["populations"][initial, time] = result["estimate"]
        values["populations_se"][initial, time] = result["se"]
        values["populations_spread"][initial, time] = moments.spread()
    values["survival_se"] = values["populations_se"][initial]


def resolved_power(average):
    power, deficit = average
    coherent = deficit < 0.5
    return np.where(coherent, 1 - deficit, power), np.where(coherent, deficit, 1 - power)


def _spread(rows):
    offsets = rows - rows[:1]
    close = np.max(abs(offsets), axis=0) <= np.sqrt(np.finfo(float).eps) * abs(rows[0])
    rows = np.where(close, offsets, rows)
    scale = np.max(abs(rows), axis=0)
    shift = np.where(
        (scale > 0) & (scale < np.sqrt(np.finfo(float).tiny) * len(rows)),
        -np.frexp(scale)[1],
        0,
    )
    return np.ldexp(np.ldexp(rows, shift).std(axis=0, ddof=1), -shift)


def joint_statistics(
    rows,
    *,
    initial,
    partner,
    state_ids,
    powers=None,
    reference_ids=(),
    fixed=None,
    predict=None,
    compare=None,
    survival_slope=None,
    epsilon=float_info.epsilon,
):
    """Estimate populations, state contrasts and supported whole-draw errors.

    rows has axes Hamiltonian, basis, physical time. initial and partner label
    basis slots. state_ids and reference_ids determine shared and disjoint
    cohorts. Refit measured calibration in each applicable deletion and hold fixed
    calibration constant.

    For nonseed i subtract all escaped mass divided by D−1 from p_i. With a
    partner and D > 2 the allowed variant uses D−2, zeros the seed and partner
    slots and retains partner leakage in the escaped mass. The allowed residuals
    sum to minus that leakage.

    Return a mapping of values and diagnostics. Preserve small displacements
    before rounding the displayed means. A trace veto, unresolved KL mass at a
    predicted zero or a vanishing baseline can invalidate different outputs. A
    singleton stratum can prevent a deletion error.
    """
    trace = _trace_unresolved(rows, epsilon)
    p = rows.mean(axis=0)
    calibration = powers.mean(axis=0) if powers is not None else fixed

    totals = {}

    def calculate(raw, spectral, *, weight, deleting=False, numerators=None):
        sample = np.where(trace, np.nan, raw)
        result = _observables(sample, initial, partner)
        if partner is not None:
            result["leakage"] = raw[partner]
        if predict is not None:
            power, deficit = resolved_power(spectral) if powers is not None else spectral
            q = predict(power, deficit)
            if not deleting:
                times = _sensitive_comparisons(sample, q)
                if compare is not None:
                    times = np.union1d(times, _sensitive_comparisons(sample, compare))
                totals.update(_totals(rows, times))
            delta = _difference(
                sample, q, totals if numerators is None else numerators, weight
            )
            if partner is not None:
                result["raw_kl"] = _cross_entropy(raw, q)
            result.update(
                power=power,
                deficit=deficit,
                prediction=q,
                predicted_survival=q[initial],
                contrast=delta[initial],
            )
            result.update(_losses(sample, q, result, partner=partner, delta=delta))
            if compare is not None:
                other_delta = _difference(
                    sample, compare, totals if numerators is None else numerators, weight
                )
                other = _losses(
                    sample, compare, result, partner=partner, delta=other_delta
                )
                for quantity in ("hs", "kl"):
                    a, b = result[quantity], other[quantity]
                    with np.errstate(invalid="ignore"):
                        difference = (
                            result[quantity + "_excess"] - other[quantity + "_excess"]
                        )
                        result[quantity + "_difference"] = difference
                        result[quantity + "_comparison_ratio"] = _ratio(
                            difference if deleting else a, b
                        )
        return result

    values = calculate(p, calibration, weight=len(rows))
    slope = _frame_slope(values, initial) if powers is not None else None
    if slope is not None and survival_slope is not None:
        slope[initial] = survival_slope
    state_only = set(_observables(np.where(trace, np.nan, p), initial, partner))
    reference_only = {"power", "deficit", "prediction", "predicted_survival"}
    variance = {key: np.zeros_like(value) for key, value in values.items()}
    residuals = {}
    strata = list(_strata(state_ids, reference_ids))
    for states, refs in strata:
        count = max(len(states), len(refs))
        affected = set(values)
        if not states:
            affected -= state_only
        if not refs:
            affected -= reference_only
        if count < 2:
            for key in affected:
                variance[key].fill(np.nan)
            continue
        means = {}
        deviations = {}
        close, metrics = _state_offsets(rows, states, trace)
        fixed_times = [
            j
            for j in totals
            if not refs or np.all(powers[refs, :, j] == powers[refs[0], :, j])
        ]
        deleted_totals = _deleted_totals(rows, totals, states)
        weight = len(rows) * (count - 1 if states else 1)
        omissions = zip(
            _deleted_means(rows, states, count),
            _deleted_means(powers, refs, count),
            strict=True,
        )
        with np.errstate(invalid="ignore"):
            for i, (ps, Fs) in enumerate(omissions, 1):
                sample = p if ps is None else ps
                deleted = calculate(
                    sample,
                    calibration if Fs is None else Fs,
                    deleting=True,
                    numerators=next(deleted_totals, None),
                    weight=weight,
                )
                if states and fixed_times:
                    _fixed_loss_changes(
                        deleted,
                        rows,
                        states[0],
                        states[i - 1],
                        count / weight,
                        fixed_times,
                    )
                _deletion_changes(deleted, values, initial, slope, fixed_times)
                if states:
                    offset = (rows[states[0]] - rows[states[i - 1]]) * (
                        count / (count - 1) / len(rows)
                    )
                    mask = close.copy()
                    mask[initial] = False
                    np.copyto(deleted["populations"], offset, where=mask)
                    if partner is not None:
                        np.copyto(
                            deleted["leakage"], offset[partner], where=close[partner]
                        )
                    for time, sequence in metrics.items():
                        purity, hs, entropy = sequence[i - 1]
                        deleted["purity"][time] = (
                            -hs if values["purity"][time] >= 0.5 else purity
                        )
                        deleted["hs_baseline"][time] = hs
                        deleted["entropy"][time] = deleted["kl_baseline"][time] = entropy
                for key in affected:
                    value = deleted[key]
                    if i == 1:
                        means[key] = value.copy()
                        deviations[key] = np.zeros_like(value)
                    else:
                        change = value - means[key]
                        means[key] += change / i
                        step = (i - 1) / i
                        tiny = (change != 0) & (
                            abs(change) < np.sqrt(np.finfo(float).tiny)
                        )
                        deviations[key] += np.where(tiny, 0, change) ** 2 * step
                        if tiny.any():
                            increment = np.where(tiny, change, 0) * np.sqrt(
                                step * (count - 1) / count
                            )
                            residuals[key] = np.hypot(residuals.get(key, 0), increment)
            for key in affected:
                variance[key] += deviations[key] * ((count - 1) / count)
    for key, var in variance.items():
        error = np.sqrt(var)
        if key in residuals:
            error = np.hypot(error, residuals[key])
        values[key + "_se"] = np.where(np.isfinite(values[key]), error, np.nan)
    _resolve_redistribution(rows, values, initial, None, strata)
    if partner is not None:
        _resolve_redistribution(rows, values, initial, partner, strata)
    if predict is not None:
        for suffix in ("", "_se"):
            for name, normalizer, factor in (
                ("hs", 1 - 1 / len(p), len(p) ** 2),
                ("kl", np.log(len(p)), len(p)),
            ):
                values[name + "_normalized" + suffix] = values[name + suffix] / normalizer
                values[name + "_scaled_excess" + suffix] = (
                    values[name + "_excess" + suffix] * factor
                )
    if predict is not None:
        for name in ("hs", "hs_excess", "hs_normalized", "hs_scaled_excess"):
            lost = (values[name] == 0) & (values["distance"] > 0)
            values[name][lost] = np.nan
            values[name + "_se"][lost] = np.nan
    population_variates = np.where(trace, np.nan, rows)
    population_variates[:, initial] = np.where(
        p[initial] > 0.5,
        -_complement(population_variates.swapaxes(0, 1), initial),
        population_variates[:, initial],
    )
    values["populations_spread"] = (
        _spread(population_variates) if len(rows) > 1 else np.full_like(p, np.nan)
    )
    if predict is None and powers is None:
        _standalone_survival(values, rows, initial, trace)
    values["survival_spread"] = values["populations_spread"][initial]
    if powers is not None:
        values["power_spread"] = (
            _spread(np.where(values["power"] > 0.5, -powers[:, 1], powers[:, 0]))
            if len(powers) > 1
            else np.full_like(values["power"], np.nan)
        )
    values["trace_unresolved"] = trace.astype(float)
    return values
