from sys import float_info

import numpy as np
from scipy.special import kl_div, xlogy

from ..survival_moments import SurvivalMoments


def _complement(p, index):
    return p[:index].sum(axis=0) + p[index + 1 :].sum(axis=0)


def _difference(p, q):
    delta = p - q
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


def _losses(p, q, baseline, *, partner=None):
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
    return baseline | _losses(p, q.astype(float), baseline)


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


def _deleted_means(rows, indices, count):
    if not indices:
        yield from (None for _ in range(count))
        return
    other = np.ones(len(rows), dtype=bool)
    other[indices] = False
    fixed = rows[other].sum(axis=0)
    group = rows[indices]
    suffix = np.cumsum(group[::-1], axis=0)[::-1]
    prefix = np.zeros_like(fixed)
    for i, row in enumerate(group):
        rest = prefix + suffix[i + 1] if i + 1 < count else prefix
        yield (fixed + count * (rest / (count - 1))) / len(rows)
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


def _deletion_changes(deleted, point, initial, slope):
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
        if slope is not None:
            valid = np.isfinite(deleted["prediction"])
            deleted["prediction"] = np.where(valid, slope * change, np.nan)
            deleted["predicted_survival"] = deleted["prediction"][initial]
            deleted["contrast"] = p[initial] - deleted["predicted_survival"]
        else:
            deleted["contrast"] = p[initial]
        for metric in ("hs", "kl"):
            deleted[metric + "_ratio"] = _ratio(
                deleted[metric + "_excess"], deleted[metric + "_baseline"]
            )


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
    epsilon=float_info.epsilon,
):
    trace = _trace_unresolved(rows, epsilon)
    p = rows.mean(axis=0)
    calibration = powers.mean(axis=0) if powers is not None else fixed

    def calculate(raw, spectral, *, deleting=False):
        sample = np.where(trace, np.nan, raw)
        result = _observables(sample, initial, partner)
        if partner is not None:
            result["leakage"] = raw[partner]
        if predict is not None:
            power, deficit = resolved_power(spectral) if powers is not None else spectral
            q = predict(power, deficit)
            if partner is not None:
                result["raw_kl"] = _cross_entropy(raw, q)
            result.update(
                power=power,
                deficit=deficit,
                prediction=q,
                predicted_survival=q[initial],
                contrast=_difference(sample, q)[initial],
            )
            result.update(_losses(sample, q, result, partner=partner))
            if compare is not None:
                other = _losses(sample, compare, result, partner=partner)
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

    values = calculate(p, calibration)
    slope = _frame_slope(values, initial) if powers is not None else None
    state_only = set(_observables(np.where(trace, np.nan, p), initial, partner))
    reference_only = {"power", "deficit", "prediction", "predicted_survival"}
    variance = {key: np.zeros_like(value) for key, value in values.items()}
    for states, refs in _strata(state_ids, reference_ids):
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
        omissions = zip(
            _deleted_means(rows, states, count),
            _deleted_means(powers, refs, count),
            strict=True,
        )
        with np.errstate(invalid="ignore"):
            for i, (ps, Fs) in enumerate(omissions, 1):
                sample = p if ps is None else ps
                deleted = calculate(
                    sample, calibration if Fs is None else Fs, deleting=True
                )
                _deletion_changes(deleted, values, initial, slope)
                for key in affected:
                    value = deleted[key]
                    if i == 1:
                        means[key] = value.copy()
                        deviations[key] = np.zeros_like(value)
                    else:
                        change = value - means[key]
                        means[key] += change / i
                        deviations[key] += change**2 * ((i - 1) / i)
            for key in affected:
                variance[key] += deviations[key] * ((count - 1) / count)
    for key, var in variance.items():
        values[key + "_se"] = np.where(np.isfinite(values[key]), np.sqrt(var), np.nan)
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
    population_variates = np.where(trace, np.nan, rows)
    population_variates[:, initial] = np.where(
        p[initial] > 0.5,
        -_complement(population_variates.swapaxes(0, 1), initial),
        population_variates[:, initial],
    )
    values["populations_spread"] = (
        population_variates.std(axis=0, ddof=1)
        if len(rows) > 1
        else np.full_like(p, np.nan)
    )
    if predict is None and powers is None:
        _standalone_survival(values, rows, initial, trace)
    values["survival_spread"] = values["populations_spread"][initial]
    if powers is not None:
        values["power_spread"] = (
            np.where(values["power"] > 0.5, -powers[:, 1], powers[:, 0]).std(
                axis=0, ddof=1
            )
            if len(powers) > 1
            else np.full_like(values["power"], np.nan)
        )
    values["trace_unresolved"] = trace.astype(float)
    return values
