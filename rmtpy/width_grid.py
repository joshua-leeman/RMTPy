from fractions import Fraction
from math import isfinite

import numpy as np

from .ensemble_grid import finite, numbers, series
from .families import width_statistics as stats
from .reduction import Moment
from .spectral_power import REASONS
from .survival_moments import _number, _root
from .theory import widths


def _selection(plan, data):
    if type(data) is not dict or not {"state", "channel"} <= data.keys() <= {
        "state",
        "channel",
        "strength",
    }:
        raise ValueError("Specify a physical channel and one or more state labels")
    labels = data["state"]
    if type(labels) not in (tuple, list):
        labels = [labels]
    channel = data["channel"]
    strength = data.get("strength", 0)
    if (
        not labels
        or any(type(s) is not int for s in labels)
        or len(set(labels)) != len(labels)
        or type(strength) is not int
        or (channel != "total" and type(channel) is not int)
    ):
        raise ValueError("Specify distinct physical states and a valid selection")
    for state in labels:
        stats._selection(plan, state=state, channel=channel, strength=strength)
    return dict(state=list(labels), channel=channel, strength=strength)


def request(plan, count, statistic):
    d = statistic.copy()
    kind = d.pop("kind", None)
    edges = stats._edges(numbers(d.pop("edges", None))).tolist()
    scale = d.pop("scale", "mean")
    if scale not in ("raw", "mean"):
        if type(scale) not in (int, float) or not 0 < scale < np.inf:
            raise ValueError("Choose raw, mean or a fixed positive width scale")
        scale = float(scale)
    other = d.pop("contrast", None)
    law = d.pop("theory", None)
    if kind != "widths" or law not in (None, "finite_frame", "porter_thomas"):
        raise ValueError("Specify widths and a supported width benchmark")
    primary = _selection(plan, d)
    if other is not None:
        other = _selection(plan, other)
        if len(other["state"]) != len(primary["state"]):
            raise ValueError("Pair equal numbers of state labels")
    return dict(
        kind=kind, edges=edges, scale=scale, contrast=other, theory=law, **primary
    )


def capacity(plan, count, stat):
    b = len(stat["edges"])
    width = len(stat["state"])
    return 1024 * (count * (b + width) + 32 * b), 16384 * (b + 4) + 256 * count


def checkpoint_bytes(plan, count, stat):
    if stat["scale"] == "mean":
        return count * (256 + 64 * len(stat["state"]))
    return 16384 + 512 * len(stat["edges"])


def check_failures(count, failures):
    previous = 0
    for i, reasons in failures:
        if (
            type(i) is not int
            or not previous < i <= count
            or len(reasons) != 1
            or reasons[0] not in (*REASONS, "projection")
        ):
            raise ValueError("Invalid excluded width draw")
        previous = i


def _parameters(plan, stat, law):
    return widths.parameters(
        plan, channel=stat["channel"], strength=stat["strength"], law=law
    )


def _project(plan, row, selection):
    indices = [plan.states.index(i) for i in selection["state"]]
    values = row.intensity[selection["strength"], indices]
    c = selection["channel"]
    return values.sum(axis=-1) if c == "total" else values[:, plan.channels.index(c)]


def _se(moment):
    n = moment.count
    return _root(moment.centered / (n * (n - 1))) if n > 1 else None


def _histogram(batch, boundaries):
    """Count widths on supplied boundaries in the current physical scale.

    Return counts in left-closed, right-open bins and counts of zeros, underflow
    and overflow. The final right edge belongs to overflow. Zero is a separate
    diagnostic and may also lie in a bin.
    """
    cumulative = np.searchsorted(np.sort(batch), boundaries, side="left")
    return np.diff(cumulative), [
        int((batch == 0).sum()),
        int(cumulative[0]),
        len(batch) - int(cumulative[-1]),
    ]


def _refit(samples, edges):
    n, k = samples.shape
    if k == 1:
        details, values, scales, deleted = stats._distribution(
            samples[:, 0], edges, "mean"
        )
        return details, values["counts"], scales, deleted
    # Pool levels for the scale and omit whole Hamiltonians for the error.
    pooled = samples.ravel()
    divisor = stats._average(pooled, len(pooled)) if n else None
    reason = (
        "no_valid_draws"
        if not n
        else "unrepresentable_mean"
        if not isfinite(divisor)
        else "zero_mean"
        if not divisor
        else "ok"
    )
    counts = np.zeros(len(edges) - 1, dtype=int)
    below = above = 0
    scales = deleted = None
    error = reason
    if reason == "ok":
        counts, (_, below, above) = _histogram(
            pooled, stats._boundaries(edges, np.asarray(divisor))
        )
        error = "insufficient_draws" if n == 1 else "ok"
        if n > 1:
            scales = stats._deleted_means(samples)
            if not np.all(np.isfinite(scales) & (scales > 0)):
                error = (
                    "zero_deleted_mean"
                    if np.count_nonzero(samples.any(axis=1)) == 1
                    else "unrepresentable_deleted_mean"
                )
                scales = None
            else:
                limits = stats._boundaries(edges, scales)
                left = np.searchsorted(np.sort(pooled), limits, side="left")
                for col in samples.T:
                    left -= col[:, None] < limits
                deleted = np.diff(left)
    mass = int(counts.sum())
    return (
        dict(
            divisor=finite(divisor),
            zeros=int((samples == 0).sum()),
            below=below,
            above=above,
            binned=mass,
            visible_mass=mass / (n * k) if reason == "ok" else None,
            reason=reason,
            error_reason=error,
        ),
        counts,
        scales,
        deleted,
    )


class WidthSummary:
    def __init__(self, plan, stat):
        self.plan = plan
        self.stat = stat
        self.selections = [stat] + ([stat["contrast"]] if stat["contrast"] else [])
        self.k = len(stat["state"])
        self.edges = np.array(stat["edges"])
        self.means = [Moment() for _ in self.selections]
        self.fitted = stat["scale"] == "mean"
        self.samples = []
        self.tails = [[0, 0, 0] for _ in self.selections]
        self.bins = [[Moment()] * (len(self.edges) - 1) for _ in self.selections]

    def accept(self, row):
        if not row.valid:
            return
        projected = [_project(self.plan, row, sel) for sel in self.selections]
        values = [sum(map(Fraction, v)) / self.k for v in projected]
        for i, value in enumerate(values):
            self.means[i] = self.means[i].merge(
                Moment.single(values[0] - value if i else value)
            )
        if self.fitted:
            self.samples.append([v.tolist() for v in projected])
            return
        scale = 1.0 if self.stat["scale"] == "raw" else self.stat["scale"]
        boundaries = stats._boundaries(self.edges, np.asarray(scale))
        first = None
        for i, v in enumerate(projected):
            counts, tail = _histogram(v, boundaries)
            self.tails[i] = [x + y for x, y in zip(self.tails[i], tail, strict=True)]
            if first is None:
                first = counts
            else:
                counts = first - counts
            self.bins[i] = [
                m.merge(Moment.single(int(x)))
                for m, x in zip(self.bins[i], counts, strict=True)
            ]

    @property
    def second_pass(self):
        return self.fitted

    def projection(self, row):
        return self.samples[-1] if row.valid else row.reason

    def projections(self, count, failures):
        excluded = {i: reason for i, (reason,) in failures}
        it = iter(self.samples)
        for i in range(1, count + 1):
            yield excluded[i] if i in excluded else next(it)

    def snapshot(self):
        if self.fitted:
            return dict(samples=self.samples)
        return dict(
            means=[m.record() for m in self.means],
            tails=self.tails,
            bins=[[m.record() for m in row] for row in self.bins],
        )

    def restore(self, data, count, failures):
        n = count - len(failures)
        if self.fitted:
            self.samples = data["samples"]
            if len(self.samples) != n:
                raise ValueError("Incomplete temporary width projection")
            for row in self.samples:
                if len(row) != len(self.selections) or any(
                    len(v) != self.k
                    or any(type(x) is not float or x < 0 or not isfinite(x) for x in v)
                    for v in row
                ):
                    raise ValueError("Invalid temporary width")
                values = [sum(map(Fraction, v)) / self.k for v in row]
                for i, value in enumerate(values):
                    self.means[i] = self.means[i].merge(
                        Moment.single(values[0] - value if i else value)
                    )
        else:
            self.means = list(map(Moment.restore, data["means"]))
            self.tails = data["tails"]
            self.bins = [list(map(Moment.restore, row)) for row in data["bins"]]
            if any(
                len(g) != len(self.selections)
                for g in (self.means, self.bins, self.tails)
            ) or any(len(row) != len(self.edges) - 1 for row in self.bins):
                raise ValueError("Invalid width projection shape")
            for i, row in enumerate(self.bins):
                if any(m.count != n or m.imag for m in [self.means[i], *row]) or any(
                    abs(m.real) > self.k or (m.real * n).denominator != 1 for m in row
                ):
                    raise ValueError("Invalid width support")
                if len(self.tails[i]) != 3 or any(
                    type(t) is not int or not 0 <= t <= self.k * n for t in self.tails[i]
                ):
                    raise ValueError("Invalid width tails")
        if self.snapshot() != data:
            raise ValueError("Inconsistent width checkpoint")

    def _fixed(self, i, n):
        zeros, below, above = self.tails[i]
        mass = n * self.k - below - above
        scale = self.stat["scale"]
        reason = "ok" if n else "no_valid_draws"
        return dict(
            divisor=1.0 if scale == "raw" else scale,
            zeros=zeros,
            below=below,
            above=above,
            binned=mass,
            visible_mass=mass / (n * self.k) if n else None,
            reason=reason,
            error_reason="insufficient_draws" if n == 1 else reason,
        )

    def estimates(self):
        n = self.means[0].count
        edges = self.edges
        x = edges[:-1] + np.diff(edges) / 2
        unit = "E" if self.stat["scale"] == "raw" else "1"
        density_unit = "1/E" if unit == "E" else "1"
        curves = {}
        details = dict(bins="[left,right)", widths_per_draw=self.k)
        scales = deleted = counts = None
        for i, moment in enumerate(self.means):
            prefix = "contrast_" if i else ""
            if self.fitted:
                samples = np.array([v[i] for v in self.samples]).reshape(n, self.k)
                info, c, s, b = _refit(samples, edges)
                if not i:
                    counts, scales, deleted = c, s, b
                else:
                    counts = counts - c
                    deleted = None if deleted is None or b is None else deleted - b
                errors = stats._density_error(deleted, edges, self.k)
            else:
                info = self._fixed(i, n)
                counts = np.array([int(m.real * n) for m in self.bins[i]])
                errors = [
                    _root(
                        m.centered / (n * (n - 1) * self.k**2 * Fraction(float(w)) ** 2)
                    )
                    if n > 1
                    else None
                    for m, w in zip(self.bins[i], np.diff(edges), strict=True)
                ]
            details["contrast" if i else "primary"] = info
            mean = _number(moment.real) if n else None
            spread = _root(moment.centered / (n - 1)) if n > 1 else None
            curves[prefix + "mean"] = series(
                [0.0], [mean], [_se(moment)], n, axis="selection", units="E"
            )
            curves[prefix + "mean_spread"] = series(
                [0.0], [spread], None, n, axis="selection", units="E"
            )
            reason = next(
                (e["reason"] for e in (details["primary"], info) if e["reason"] != "ok"),
                "ok",
            )
            err = next(
                (
                    e["error_reason"]
                    for e in (details["primary"], info)
                    if e["error_reason"] != "ok"
                ),
                "ok",
            )
            density = (
                stats._density(counts, n * self.k, edges)
                if reason == "ok"
                else [None] * len(x)
            )
            curves[prefix + "density"] = _bins(
                x, density, errors, n, unit, density_unit, reason, err
            )
            if not i:
                curves["counts"] = _bins(
                    x,
                    counts if reason == "ok" else [None] * len(x),
                    None,
                    n,
                    unit,
                    "1",
                    reason,
                    err,
                )
                curves["scale"] = series(
                    [0.0],
                    [info["divisor"]],
                    [_se(moment) if self.fitted else 0.0],
                    n,
                    axis="selection",
                    units="E",
                )
                if self.stat["theory"]:
                    self._theory(
                        curves, details, x, n, scales, deleted, unit, density_unit
                    )
        return curves, details

    def _theory(self, curves, details, x, n, scales, deleted, axis, unit):
        model = _parameters(self.plan, self.stat, self.stat["theory"])
        details["theory"] = model
        info = details["primary"]
        reason = model["reason"]
        if reason == "ok" and self.fitted:
            reason = info["reason"]
        point = np.full(len(x), np.nan)
        error = residual_error = None
        if reason == "ok":
            point = widths.density(self.edges, info["divisor"], model)
            if self.fitted and scales is not None:
                replicas = widths.density(self.edges, scales, model)
                error = stats._jackknife(replicas, point.shape)
                residual_error = stats._residual_error(
                    deleted, self.edges, replicas, self.k
                )
            elif not self.fitted:
                error = np.zeros_like(point)
                residual_error = curves["density"]["se"]
        missing = [None] * len(x)
        diff = np.asarray(curves["density"]["estimate"], float) - point
        curves["prediction"] = _bins(
            x,
            point,
            missing if error is None else error,
            n,
            axis,
            unit,
            reason,
            info["error_reason"],
        )
        curves["difference"] = _bins(
            x,
            diff,
            missing if residual_error is None else residual_error,
            n,
            axis,
            unit,
            reason if reason != "ok" else info["reason"],
            info["error_reason"],
        )


def _bins(x, point, se, n, axis, unit, reason, error):
    c = series(x, point, se, n, axis=axis, units=unit)
    for field, status, why in (
        ("estimate", "status", reason),
        ("se", "se_status", reason if reason != "ok" else error),
    ):
        if field == "se" and se is None:
            continue
        c[status] = [
            "ok" if v is not None else why if why != "ok" else "unrepresentable"
            for v in c[field]
        ]
    return c


def validate(plan, m, values):
    stat = m["statistic"]
    d = m["diagnostics"]
    check_failures(m["count"], m["failures"])
    n = m["retained"]
    selected = len(stat["state"])
    names = {"mean", "mean_spread", "scale", "counts", "density"}
    fields = {"bins", "primary", "widths_per_draw"}
    if stat["contrast"]:
        names.update(("contrast_mean", "contrast_mean_spread", "contrast_density"))
        fields.add("contrast")
    if stat["theory"]:
        names.update(("prediction", "difference"))
        fields.add("theory")
        if d["theory"] != _parameters(plan, stat, stat["theory"]):
            raise ValueError("Foreign width comparison")
    if (
        d.keys() != fields
        or values.keys() != names
        or d["bins"] != "[left,right)"
        or d["widths_per_draw"] != selected
    ):
        raise ValueError("Invalid physical widths")
    for item in ("primary", "contrast") if stat["contrast"] else ("primary",):
        e = d[item]
        if set(e) != {
            "reason",
            "error_reason",
            "zeros",
            "below",
            "above",
            "binned",
            "visible_mass",
            "divisor",
        } or any(
            type(e[k]) is not int or not 0 <= e[k] <= n * selected
            for k in ("zeros", "below", "above", "binned")
        ):
            raise ValueError("Inconsistent width bins")
        if e["reason"] == "ok":
            if (
                e["below"] + e["above"] + e["binned"] != n * selected
                or not n
                or e["visible_mass"] != e["binned"] / (n * selected)
                or not e["divisor"] > 0
            ):
                raise ValueError("Inconsistent width coverage")
            if item == "primary" and (
                any(
                    x is None or x < 0 or x != int(x)
                    for x in values["counts"]["estimate"]
                )
                or sum(values["counts"]["estimate"]) != e["binned"]
            ):
                raise ValueError("Inconsistent width mass")
    edges = np.array(stat["edges"])
    x = (edges[:-1] + np.diff(edges) / 2).tolist()
    unit = "E" if stat["scale"] == "raw" else "1"
    primary = d["primary"]
    fitted = stat["scale"] == "mean"
    scale = (
        values["mean"]["estimate"][0]
        if fitted
        else (1.0 if stat["scale"] == "raw" else stat["scale"])
    )
    if (
        values["scale"]["estimate"] != [scale]
        or values["scale"]["se"] != (values["mean"]["se"] if fitted else [0.0])
        or primary["divisor"] != scale
    ):
        raise ValueError("Incorrect width scale")
    for item in ("primary", "contrast") if stat["contrast"] else ("primary",):
        e = d[item]
        if not fitted and e["divisor"] != scale:
            raise ValueError("Incorrect fixed scale")
        if e["reason"] != "ok":
            expected_reason = (
                "no_valid_draws"
                if not n
                else "zero_mean"
                if e["divisor"] == 0
                else "unrepresentable_mean"
            )
            if (
                e["reason"] != expected_reason
                or e["error_reason"] != e["reason"]
                or e["visible_mass"] is not None
                or e["binned"]
                or e["below"]
                or e["above"]
                or n
                and (not fitted or e["divisor"] not in (None, 0.0))
            ):
                raise ValueError("Invalid unavailable width scale")
        elif (
            e["error_reason"]
            not in (
                "ok",
                "insufficient_draws",
                "zero_deleted_mean",
                "unrepresentable_deleted_mean",
            )
            or (e["error_reason"] == "insufficient_draws") != (n == 1)
            or not fitted
            and n > 1
            and e["error_reason"] != "ok"
        ):
            raise ValueError("Invalid width deletion support")
    if primary["reason"] == "ok":
        expected_density = stats._density(
            np.array(values["counts"]["estimate"]), n * selected, edges
        )
        if values["density"]["estimate"] != list(map(finite, expected_density)):
            raise ValueError("Inconsistent width density")
    elif any(
        x is not None for key in ("counts", "density") for x in values[key]["estimate"]
    ):
        raise ValueError("Counts without normalization")
    for name, c in values.items():
        if (
            name in ("mean_spread", "contrast_mean_spread", "counts")
            or n < 2
            and not (name in ("scale", "prediction") and not fitted)
            or name.endswith("density")
            and (
                primary["error_reason"] != "ok"
                or name.startswith("contrast")
                and d["contrast"]["error_reason"] != "ok"
            )
        ) and any(x is not None for x in c["se"]):
            raise ValueError("Width error without supported deletions")
        if (name.endswith("mean") and not n or name.endswith("spread") and n < 2) and c[
            "estimate"
        ] != [None]:
            raise ValueError("Width moment without support")
        scalar = "mean" in name or name == "scale"
        expected = "E" if scalar else "1" if name == "counts" or unit == "1" else "1/E"
        if (
            c["units"] != expected
            or c["axis"] != ("selection" if scalar else unit)
            or c["x"] != ([0.0] if scalar else x)
            or c["retained"] != [n] * len(c["x"])
        ):
            raise ValueError("Invalid width axis")
        if any(
            (a is not None) != (s == "ok")
            for key, status in (("estimate", "status"), ("se", "se_status"))
            for a, s in zip(c[key], c[status], strict=True)
        ):
            raise ValueError("Inconsistent width availability")


def check_model(plan, m, model):
    stat = m["statistic"]
    if (
        model["quantity"] != "density"
        or stat["scale"] == "mean"
        or _parameters(plan, stat, model["law"])["reason"] != "ok"
    ):
        raise ValueError(
            "A fitted scale needs an up-front joint prediction or an independent fixed reference"
        )


def prediction(parent, plan, law, key):
    m = parent.metadata
    check_model(plan, m, dict(law=law, quantity=key))
    stat = m["statistic"]
    params = _parameters(plan, stat, law)
    y = widths.density(
        np.asarray(stat["edges"]), m["diagnostics"]["primary"]["divisor"], params
    )
    return dict(
        parent_id=parent.id,
        law=law,
        quantity=key,
        units=parent.values[key]["units"],
        source=params["assumptions"],
        value=list(map(finite, y)),
        status=["ok" if np.isfinite(v) else "unrepresentable" for v in y],
    )
