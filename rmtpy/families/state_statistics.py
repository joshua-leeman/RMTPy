import numpy as np
from scipy.special import kl_div, xlogy


def _relative_entropy(p, q):
    terms = kl_div(p, q)
    close = (q > 0) & (abs(p - q) < 1e-3 * q)
    z = (p[close] - q[close]) / q[close]
    terms[close] = q[close] * z**2 * (1 / 2 + z * (-1 / 6 + z * (1 / 12 - z / 20)))
    return terms.sum(axis=0) + (p.sum(axis=0) - q.sum(axis=0))


def _ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0
    )


def _baselines(p):
    return {
        "hs_baseline": 1 - np.sum(p**2, axis=0),
        "kl_baseline": -xlogy(p, p).sum(axis=0),
    }


def _losses(p, q, baseline, *, partner=None):
    hs = 1 + np.sum(q**2, axis=0) - 2 * np.sum(p * q, axis=0)
    kl = -xlogy(p, q).sum(axis=0)
    excess = _relative_entropy(p, q)
    scores = {}
    if partner is not None:
        scores["raw_kl"] = kl.copy()
        leakage = (p[partner] > 0) & (q[partner] == 0)
        kl[leakage] = np.nan
        excess[leakage] = np.nan
    return scores | {
        "distance": np.sum(abs(p - q), axis=0) / 2,
        "hs": hs,
        "hs_excess": np.sum((p - q) ** 2, axis=0),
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
    redistribution = p - (1 - p[initial]) / (len(p) - 1)
    redistribution[initial] = 0
    values = baseline | {
        "populations": p,
        "survival": p[initial],
        "redistribution": redistribution,
        "purity": np.sum(p**2, axis=0),
        "entropy": baseline["kl_baseline"],
    }
    if partner is not None:
        values["leakage"] = p[partner]
        if len(p) > 2:
            allowed = p - (1 - p[initial]) / (len(p) - 2)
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
):
    p = rows.mean(axis=0)
    power = powers.mean(axis=0) if powers is not None else fixed

    def calculate(sample, calibration):
        result = _observables(sample, initial, partner)
        if predict is not None:
            q = predict(calibration)
            result.update(
                power=calibration,
                prediction=q,
                predicted_survival=q[initial],
                contrast=sample[initial] - q[initial],
            )
            result.update(_losses(sample, q, result, partner=partner))
            if compare is not None:
                other = _losses(sample, compare, result, partner=partner)
                for quantity in ("hs", "kl"):
                    a, b = result[quantity], other[quantity]
                    with np.errstate(invalid="ignore"):
                        result[quantity + "_difference"] = a - b
                        result[quantity + "_comparison_ratio"] = _ratio(a, b)
        return result

    values = calculate(p, power)
    state_only = set(_observables(p, initial, partner))
    reference_only = {"power", "prediction", "predicted_survival"}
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
                calibration = power if Fs is None else Fs
                deleted = calculate(sample, calibration)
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
    values["populations_spread"] = (
        rows.std(axis=0, ddof=1) if len(rows) > 1 else np.full_like(p, np.nan)
    )
    values["survival_spread"] = values["populations_spread"][initial]
    if powers is not None:
        values["power_spread"] = (
            powers.std(axis=0, ddof=1) if len(powers) > 1 else np.full_like(power, np.nan)
        )
    return values
