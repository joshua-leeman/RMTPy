from collections import Counter
from fractions import Fraction
from math import isfinite
from sys import float_info

from scipy.special import betainccinv, betaincinv

from .ensemble_store import identity


def number(x):
    if (
        type(x) not in (int, float)
        or not -float_info.max <= x <= float_info.max
        or float(x) != x
    ):
        raise ValueError("Expected a finite value representable in binary64")
    return float(x)


def positive(x):
    value = number(x)
    if value <= 0:
        raise ValueError("Expected a positive number")
    return value


def probability(x):
    value = positive(x)
    if value >= 1:
        raise ValueError("Expected a probability strictly between zero and one")
    return value


def label(x):
    if type(x) is not str or not x.strip() or len(x) > 512 or not x.isprintable():
        raise ValueError("Specify a concise description")
    return x


def size(n):
    if type(n) is not int or not 1 <= n < 2**64:
        raise ValueError("Specify the positive number of independent attempts")
    return n


def vector(x, n):
    data = list(x) if type(x) in (list, tuple) else [x] * n
    if len(data) != n:
        raise ValueError("Align the specified values with the intended coordinates")
    return data


def reference(data, units, n):
    if (
        type(data) is not dict
        or set(data) - {"units", "source", "value", "radius", "risk"}
        or data.get("units") != label(units)
    ):
        raise ValueError("Specify a reference in the requested units")
    source = label(data.get("source"))
    values = list(map(number, vector(data.get("value"), n)))
    radii = list(map(number, vector(data.get("radius"), n)))
    risk = number(data.get("risk", 0))
    if not 0 <= risk < 1 or any(
        r < 0 or not isfinite(abs(v) + r) for v, r in zip(values, radii, strict=True)
    ):
        raise ValueError("Expected a finite reference band and its failure probability")
    return dict(source=source, units=units, value=values, radius=radii, risk=risk)


def policy(level, shortfall, confidence, scope, conditional):
    level = probability(level)
    shortfall = number(shortfall)
    confidence = probability(confidence)
    if not 0 <= shortfall < level or scope not in ("pointwise", "simultaneous"):
        raise ValueError("Specify a valid scope and coverage shortfall")
    if conditional is not None:
        if type(conditional) is not dict or set(conditional) != {
            "population",
            "minimum_availability",
        }:
            raise ValueError(
                "Declare the conditional population and minimum availability"
            )
        minimum = positive(conditional["minimum_availability"])
        if minimum > 1:
            raise ValueError("Minimum availability cannot exceed one")
        conditional = dict(
            population=label(conditional["population"]), minimum_availability=minimum
        )
    return dict(
        level=level,
        shortfall=shortfall,
        confidence=confidence,
        scope=scope,
        conditional=conditional,
    )


def _limits(lo, hi, reason):
    if lo is None and hi is None:
        return None, None, label(reason)
    lo, hi = number(lo), number(hi)
    if lo > hi or reason is not None:
        raise ValueError(
            "An available interval requires ordered limits without a failure reason"
        )
    return lo, hi, None


def attempts(records, count, n):
    size(count)
    units = {}
    for record in records:
        if type(record) is not dict or set(record) - {
            "attempt",
            "retry",
            "lower",
            "upper",
            "reason",
        }:
            raise ValueError("Supply an interval or reason per independent attempt")
        i = record.get("attempt")
        retry = record.get("retry", 0)
        if (
            type(i) is not int
            or not 1 <= i <= count
            or type(retry) is not int
            or retry < 0
        ):
            raise ValueError("Invalid independent attempt or retry number")
        fields = [vector(record.get(k), n) for k in ("lower", "upper", "reason")]
        outcome = tuple(_limits(*args) for args in zip(*fields, strict=True))
        prior = units.setdefault(i, {})
        if prior.setdefault(retry, outcome) != outcome:
            raise ValueError("Conflicting interval for an existing trial")
    if len(units) != count:
        raise ValueError(
            "Account for every independent attempt including missing intervals"
        )
    final = []
    reasons = Counter()
    for i in range(1, count + 1):
        events = units[i]
        if max(events) != len(events) - 1:
            raise ValueError("Missing retry history")
        for retry in range(len(events) - 1):
            row = events[retry]
            if any(why is None for _, _, why in row) or len(set(row)) != 1:
                raise ValueError("Only an unfinished trial may be retried")
            reasons[row[0][2]] += 1
        final.append(events[len(events) - 1])
    return final, dict(reasons)


def _lower(k, n, alpha, complement=None):
    if not n or alpha <= 0:
        return None
    if k == 0:
        return 0.0
    if complement is not None and alpha > 0.5:
        value = float(betainccinv(k, n - k + 1, complement))
    else:
        value = float(betaincinv(k, n - k + 1, alpha))
    return value if isfinite(value) else None


def _upper(k, n, alpha, complement=None):
    if not n or alpha <= 0:
        return None
    if k == n:
        return 1.0
    if complement is not None and alpha > 0.5:
        value = float(betaincinv(k + 1, n - k, complement))
    else:
        value = float(betainccinv(k + 1, n - k, alpha))
    return value if isfinite(value) else None


def classify(bounds, target, positions):
    whole = True
    disjoint = False
    for i in positions:
        lo, hi, reason = bounds[i]
        if reason is not None:
            return "unavailable", reason
        v, r = Fraction(target["value"][i]), Fraction(target["radius"][i])
        whole &= lo <= v - r and v + r <= hi
        disjoint |= hi < v - r or lo > v + r
    if whole:
        return "hit", None
    return ("miss" if disjoint else "inconclusive"), None


def coverage(data, count, criteria, risk):
    size(count)
    if type(data) is not dict or set(data) != {
        "hit",
        "miss",
        "inconclusive",
        "unavailable",
    }:
        raise ValueError("Invalid coverage categories")
    reasons = data["unavailable"]
    if type(reasons) is not dict or any(
        not label(k) or type(n) is not int or n <= 0 for k, n in reasons.items()
    ):
        raise ValueError("Invalid unavailable trial counts")
    available = count - sum(reasons.values())
    counts = [data[k] for k in ("hit", "miss", "inconclusive")]
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts) != available:
        raise ValueError("Unbalanced coverage record")
    cond = criteria["conditional"]
    denominator = available if cond else count
    charged = criteria["confidence"] + risk
    alpha = max(0.0, 1 - charged) / (2 if cond else 1)
    bound = _lower(counts[0], denominator, alpha, charged)
    floor = criteria["level"] - criteria["shortfall"]
    availability = _lower(available, count, alpha, charged)
    status = "supported"
    if not alpha:
        status = "reference_risk"
    elif cond and (availability is None or availability < cond["minimum_availability"]):
        status = "insufficient_availability"
    elif bound is None or bound < floor:
        status = "coverage_shortfall"
    return dict(
        counts=data,
        attempted=count,
        available=available,
        availability=available / count,
        availability_lower=availability,
        denominator=denominator,
        observed=counts[0] / denominator if denominator else None,
        lower=bound,
        floor=floor,
        tail_probability=alpha,
        status=status,
    )


def score(rows, target, criteria):
    n = len(target["value"])
    groups = (
        [range(n)] if criteria["scope"] == "simultaneous" else [[i] for i in range(n)]
    )
    results = []
    for positions in groups:
        data = dict(hit=0, miss=0, inconclusive=0, unavailable=Counter())
        for row in rows:
            outcome, reason = classify(row, target, positions)
            if reason is None:
                data[outcome] += 1
            else:
                data["unavailable"][reason] += 1
        data["unavailable"] = dict(data["unavailable"])
        results.append(coverage(data, len(rows), criteria, target["risk"]))
    return results


def validate_intervals(
    trials,
    *,
    count,
    target,
    units,
    level=0.95,
    shortfall=0.01,
    confidence=0.95,
    scope="pointwise",
    conditional=None,
):
    """Compare prespecified independent trial intervals with a target in matching units.

    count is the planned number of trials. Separate the nominal interval level from
    confidence in the coverage bound. Pointwise scoring counts unavailable
    intervals against coverage by default. Return criteria, results, retry
    accounting and a trial digest. Inconsistent attempts or target dimensions are
    invalid.
    """
    criteria = policy(level, shortfall, confidence, scope, conditional)
    values = target.get("value") if type(target) is dict else None
    n = size(len(values)) if type(values) in (tuple, list) else 1
    target = reference(target, units, n)
    rows, retries = attempts(trials, count, n)
    return dict(
        criteria=criteria,
        target=target,
        results=score(rows, target, criteria),
        retries=retries,
        trial_digest=identity(rows),
        assumption="Prespecified independent identical trials and simultaneous target band",
    )


def _decisions(records, count, null):
    rows, retries = attempts(records, count, 1)
    totals = dict(above=0, below=0, inconclusive=0, unavailable=Counter())
    for ((lo, hi, why),) in rows:
        if why is not None:
            totals["unavailable"][why] += 1
        else:
            totals[
                "above" if lo > null else "below" if hi < null else "inconclusive"
            ] += 1
    totals["unavailable"] = dict(totals["unavailable"])
    return dict(
        attempted=count, counts=totals, retries=retries, trial_digest=identity(rows)
    )


def test_performance(
    null_trials,
    effect_trials,
    *,
    null_count,
    effect_count,
    units,
    null,
    effect,
    false_positive=0.05,
    power=0.90,
    wrong_sign=0.01,
    confidence=0.95,
):
    """Score an interval rule under a null and a signed displacement.

    Provide independent trial records and planned counts for each population. An
    interval must strictly exclude the null to decide a direction. Return counts
    and separate bounds for false positives, correct direction at the effect and
    confidently wrong direction. Inconclusive and unavailable attempts remain in
    the denominator. Reject zero or unresolved effects.
    """
    null = number(null)
    effect = number(effect)
    units = label(units)
    confidence = probability(confidence)
    if not effect or not isfinite(null + effect) or null + effect == null:
        raise ValueError("Specify a resolved signed effect relative to the null")
    control = _decisions(null_trials, null_count, null)
    alternative = _decisions(effect_trials, effect_count, null)

    def rate(k, n, target, maximum):
        target = number(target)
        if not 0 <= target <= 1:
            raise ValueError("Require a target probability")
        bound = (_upper if maximum else _lower)(k, n, 1 - confidence, confidence)
        return dict(
            events=k,
            attempted=n,
            observed=k / n,
            target=target,
            side="upper" if maximum else "lower",
            bound=bound,
            meets_bound=bound is not None
            and (bound <= target if maximum else bound >= target),
        )

    a, b = control["counts"], alternative["counts"]
    direction, wrong = ("above", "below") if effect > 0 else ("below", "above")
    return dict(
        rule="Interval strictly excludes the null. Direction must match for power.",
        assumption="Independent trials within each prespecified population. Separate one-sided bounds.",
        units=units,
        null=null,
        effect=effect,
        confidence=confidence,
        control=control,
        alternative=alternative,
        false_positive=rate(a["above"] + a["below"], null_count, false_positive, True),
        power=rate(b[direction], effect_count, power, False),
        wrong_sign=rate(b[wrong], effect_count, wrong_sign, True),
    )
