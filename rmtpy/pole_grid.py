from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

import numpy as np
from scipy.interpolate import PchipInterpolator

from .ensemble_grid import finite, series
from .families import open_powers as powers
from .families import pole_statistics as stats
from .families import resonances
from .plans import ensemble_for
from .reduction import Moment
from .scattering import AccuracyStatus
from .survival_moments import _number, _root
from .theory import resonances as theory


def _grid(v, *, edges=False):
    if any(isinstance(x, (np.bool_, bool)) for x in np.asarray(v, dtype=object).flat):
        raise ValueError("Require numerical coordinates")
    x = stats.grid(v, edges=edges)
    if edges and not np.isfinite(np.diff(x)).all():
        raise ValueError("Require representable bin widths")
    return x.tolist()


def _coordinate(plan, options):
    name = options.pop("coordinate", "raw")
    degree = options.pop("degree", None)
    affine = options.pop("affine", None)
    if affine is not None:
        affine = _grid(affine)
    powers._coordinate(plan.generation, name, degree, affine)
    return dict(coordinate=name, degree=degree, affine=affine)


def request(plan, count, statistic):
    options = statistic.copy()
    kind = options.pop("kind", None)
    spec = dict(kind=kind)
    if kind == "open_powers":
        grid = _grid(options.pop("times", None))
        window = options.pop("window", None)
        if window is not None and (
            type(window) is not dict
            or any(
                type(v) not in (int, float) or float(v) != v
                for k, v in window.items()
                if k not in ("closed", "kind")
            )
        ):
            raise ValueError("Specify numerical pole window boundaries")
        tile = options.pop("tile", 128)
        if min(grid) < 0 or type(tile) is not int or tile < 1:
            raise ValueError("Specify nonnegative pole times and a positive tile")
        spec.update(
            times=grid,
            window=powers.window_spec(window),
            tile=tile,
            **_coordinate(plan, options),
        )
    else:
        index = options.pop("opening", None)
        if type(index) is not int or not 0 <= index < len(plan.multipliers):
            raise ValueError("Select a pole opening")
        spec["opening"] = index
        if kind in ("complex_histogram", "resonance_histogram"):
            spec["edges"] = _grid(options.pop("edges", None), edges=True)
            if kind == "complex_histogram":
                y = _grid(options.pop("width_edges", None), edges=True)
                if y[0] <= 0 or not (np.diff(np.log10(y)) > 0).all():
                    raise ValueError("Use resolved positive log-width bins")
                spec["width_edges"] = y
            else:
                name = options.pop("observable", None)
                spec["observable"] = name
                if name in ("centers", "gaps"):
                    spec.update(_coordinate(plan, options))
                elif name == "coefficient":
                    degree = options.pop("degree", None)
                    if type(degree) is not int or degree < 1:
                        raise ValueError("Specify a positive coefficient degree")
                    powers.reference(plan.generation, degree)
                    spec.update(degree=degree)
                elif name == "widths":
                    normalization = options.pop("normalization", None)
                    if normalization not in (None, "weisskopf"):
                        raise ValueError("Choose raw or Weisskopf-normalized pole widths")
                    if normalization:
                        theory.physical_compound(plan, index)
                    spec.update(normalization=normalization)
                else:
                    raise ValueError("Choose centers, gaps, coefficient or widths")
        elif kind == "visible_delay":
            spec["energies"] = _grid(options.pop("energies", None))
        elif kind == "delay_correlation":
            x = _grid(options.pop("separations", None))
            center, _, _ = stats.endpoints(
                ensemble_for(plan.generation), options.pop("center", None), x
            )
            spec.update(separations=x, center=center)
        else:
            raise ValueError("Unsupported pole observable")
    if options:
        raise ValueError("Incompatible pole settings")
    return spec


def _size(plan, s):
    if "times" in s:
        return len(s["times"]) * len(plan.multipliers) * 16
    if "edges" in s:
        return len(s["edges"]) * (1 + 4 * len(s.get("width_edges", ())))
    return len(s.get("energies", s.get("separations")))


def checkpoint_bytes(plan, count, s):
    if "times" in s:
        return len(plan.multipliers) * count * (768 + 128 * plan.dimension)
    if "separations" in s:
        return count * (384 + 64 * len(s["separations"]))
    if "edges" in s:
        return 4096 * _size(plan, s) * min(count, plan.dimension + 1) + 8192
    return 4096 * _size(plan, s)


def capacity(plan, count, s):
    size = _size(plan, s)
    staging = checkpoint_bytes(plan, count, s)
    powers_work = 0
    if "times" in s:
        tile = min(s["tile"], 128, len(s["times"]))
        powers_work = tile * (4096 * count + 1024 * plan.dimension)
    degree = s.get("degree") or 0
    fit = (
        64
        * (degree + 1)
        * (
            degree
            + 1
            + plan.dimension
            + ensemble_for(plan.generation).spectral_density.num_lerp_pts
        )
        if "coordinate" in s or degree
        else 0
    )
    return staging + fit + powers_work + size * 4096, size * 4096 + count * len(
        plan.multipliers
    ) * 256 + 32768


def check_failures(count, failures):
    previous = 0
    for i, reasons in failures:
        if (
            type(i) is not int
            or not previous < i <= count
            or reasons != ["failed_opening"]
        ):
            raise ValueError("Invalid pole failure")
        previous = i


class Ratio:
    def __init__(self):
        self.by_size = {}

    def add(self, numerator, size):
        self.by_size[size] = self.by_size.get(size, Moment()).merge(
            Moment.single(numerator)
        )

    def record(self):
        return [[k, m.record()] for k, m in sorted(self.by_size.items())]

    @classmethod
    def restore(cls, rows, n, dimension):
        out = cls()
        for k, record in rows:
            m = Moment.restore(record)
            if (
                type(k) is not int
                or not 0 <= k <= dimension
                or m.imag
                or m.real < 0
                or not m.count
            ):
                raise ValueError("Invalid histogram contribution")
            out.by_size[k] = m
        if sum(m.count for m in out.by_size.values()) != n or out.record() != rows:
            raise ValueError("Invalid histogram support")
        return out

    def estimate(self, area=Fraction(1)):
        size = sum(k * m.count for k, m in self.by_size.items())
        total = sum((m.real * m.count for m in self.by_size.values()), Fraction())
        if not size:
            return total, None, None
        point = _number(total / size / area)
        if size in self.by_size:
            return total, point, None
        omissions = Moment()
        for k, m in self.by_size.items():
            divisor = (size - k) * area
            omissions = omissions.merge(
                Moment(
                    m.count,
                    (total - m.real) / divisor,
                    Fraction(),
                    m.centered / divisor**2,
                )
            )
        n = omissions.count
        return total, point, _root(omissions.centered * (n - 1) / n)


@dataclass(frozen=True)
class MappedPole:
    multiplicity: int | None
    reason: str | None
    levels: list | None
    widths: list | None
    phase_error: float | None
    correction: list | None
    boundary: list | None
    resolution: float | None

    @property
    def valid(self):
        return self.multiplicity is not None

    @property
    def physical_widths(self):
        return np.asarray(self.widths)

    @property
    def center_correction(self):
        return None if self.correction is None else np.asarray(self.correction)

    def boundary_centers(self, window):
        return None if self.boundary is None else np.asarray(self.boundary)


def _project(solution, generation, prepared, s):
    x, info = powers._map(
        [solution], generation, prepared, s["coordinate"], s["degree"], s["affine"]
    )
    multiplicity = solution.multiplicity if solution.valid else None
    if not x:
        return [multiplicity, info["excluded"][0], None, None, None, None, None, None]
    window = s["window"]
    edge = low = resolution = None
    if window and s["coordinate"] == "raw":
        low = solution.center_correction
        if window["kind"] == "hard":
            edge = solution.boundary_centers(window)
    elif window and window["kind"] == "hard" and info["maps"][0] is not None:
        resolution = info["maps"][0]["resolution"]
    return [
        multiplicity,
        None,
        x[0].tolist(),
        solution.physical_widths.tolist(),
        solution.phase_error,
        None if low is None else low.tolist(),
        None if edge is None else edge.tolist(),
        resolution,
    ]


def _views(plan, prepared, s, samples):
    times = np.asarray(s["times"])
    result = []
    for j in range(len(plan.multipliers)):
        columns = [MappedPole(*row[j]) for row in samples]
        levels = {
            i: np.array(p.levels) for i, p in enumerate(columns) if p.reason is None
        }
        _, info = powers._map(
            [], plan.generation, prepared, s["coordinate"], s["degree"], s["affine"]
        )
        info.update(
            retained=len(levels),
            excluded=[p.reason for p in columns],
            maps=[
                None if p.resolution is None else {"resolution": p.resolution}
                for p in columns
            ],
        )
        result.append(
            powers._view(
                columns, levels, info, times, s["window"], plan.generation.precision
            )
        )
    return result


def _opening_failures(plan, rows, count, failures):
    failed = set()
    if len(rows) != len(plan.multipliers):
        raise ValueError("Missing opening support")
    for data in rows:
        previous = 0
        for i, reason in data:
            if (
                type(i) is not int
                or not previous < i <= count
                or reason not in resonances._REASONS[1:]
            ):
                raise ValueError("Invalid opening failure")
            previous = i
            failed.add(i)
    if sorted(failed) != [i for i, _ in failures]:
        raise ValueError("Inconsistent failed openings")


def _powers(plan, prepared, s, samples):
    views = _views(plan, prepared, s, samples)
    times = np.asarray(s["times"])
    data = powers._curves(views, times, s["window"], tile_limit=s["tile"])
    settings = [v.details for v in views]
    status = {k: powers._status(k, a, settings) for k, a in data.items()}
    curves = {}
    details = []
    for j, info in enumerate(settings):
        for name, a in data.items():
            if name.endswith("_se"):
                continue
            count = (
                len(info["paired_positions"])
                if "difference" in name
                else info["retained"]
            )
            for mode in range(2 if a.ndim == 3 else 1):
                index = (j, mode) if a.ndim == 3 else (j,)
                prefix = ("centers_", "poles_")[mode] if a.ndim == 3 else ""
                error = name + "_se"
                curves[f"opening{j}_{prefix}{name}"] = series(
                    times,
                    a[index],
                    data[error][index] if error in data else None,
                    count,
                    axis=info["time_unit"],
                    units="1",
                    status=status[name][index],
                    se_status=status[error][index] if error in data else None,
                )
        detail = {
            k: info[k]
            for k in (
                "multiplicity",
                "argument_divisor",
                "reason",
                "phase_unresolved",
                "error_reason",
                "phase_scale",
                "damping",
                "normalization",
                "log_weight_scale",
                "scaled_normalization",
                "largest_share",
                "effective_rows",
                "min_remaining_scaled_weight",
                "nonempty",
                "paired_reason",
                "width_scale",
                "support",
                "basis",
                "integration",
                "calibration",
                "nodes",
            )
            if k in info
        }
        detail.update(
            excluded=[[i, r] for i, r in enumerate(info["excluded"], 1) if r is not None],
            uncertain_edges=[i + 1 for i in info.get("uncertain_edges", [])],
            retained=info["retained"],
            paired=len(info["paired_positions"]),
        )
        details.append(detail)
    return curves, dict(openings=details)


def _moments(moments, divisor=1):
    n = moments[0].count
    means = [_number(m.real / divisor) if n else None for m in moments]
    spreads = [
        _root(m.centered / ((n - 1) * divisor**2)) if n > 1 else None for m in moments
    ]
    errors = [
        _root(m.centered / (n * (n - 1) * divisor**2)) if n > 1 else None for m in moments
    ]
    return means, spreads, errors


def _midpoints(s):
    edges = np.array(s["edges"])
    return edges[:-1] + np.diff(edges) / 2


def _axis(s):
    if (
        s.get("observable") == "coefficient"
        or s.get("normalization")
        or "width_edges" in s
    ):
        return "1"
    return {"raw": "E", "affine": "x", "ensemble": "state", "fit": "state"}[
        s.get("coordinate", "raw")
    ]


def _ratio_curve(ratios, x, divisors, n, axis, unit, reason):
    totals, means, errors = zip(
        *(r.estimate(d) for r, d in zip(ratios, divisors, strict=True)), strict=True
    )
    status = [
        "ok" if v is not None else reason if not any(r.by_size) else "unrepresentable"
        for r, v in zip(ratios, means, strict=True)
    ]
    se_status = [
        "ok"
        if v is not None
        else "insufficient_draws"
        if n < 2
        else "empty_deletion"
        if sum(k * m.count for k, m in r.by_size.items()) in r.by_size
        else "unrepresentable"
        for r, v in zip(ratios, errors, strict=True)
    ]
    return [int(t) for t in totals], series(
        x, means, errors, n, axis=axis, units=unit, status=status, se_status=se_status
    )


def _histogram(s, bins, moments, n):
    x = _midpoints(s)
    dx = list(map(Fraction, np.diff(s["edges"])))
    unit = _axis(s)
    curves = {}
    if "width_edges" not in s:
        counts, curves["density"] = _ratio_curve(
            bins,
            x,
            dx,
            n,
            unit,
            "1" if unit == "1" else "1/" + unit,
            "no_eligible_values",
        )
        curves["counts"] = series(
            x, counts if n else [None] * len(x), None, n, axis=unit, units="1"
        )
        if moments:
            mean, spread, se = _moments(moments)
            curves["mean"] = series([s["degree"]], mean, se, n, axis="degree", units="1")
            curves["spread"] = series(
                [s["degree"]], spread, None, n, axis="degree", units="1"
            )
        return curves
    y = np.array(s["width_edges"])
    _, curves["conditional_mean"] = _ratio_curve(
        bins[: len(x)], x, [Fraction(1)] * len(x), n, "1", "1", "empty_bin"
    )
    for j, (dy, dlog) in enumerate(zip(np.diff(y), np.diff(np.log10(y)), strict=True)):
        rows = bins[(j + 1) * len(x) : (j + 2) * len(x)]
        prefix = f"width{j}_"
        for key, area in (
            ("conditional_mass", [Fraction(1)] * len(x)),
            ("density", [d * Fraction(dy) for d in dx]),
            ("log_density", [d * Fraction(dlog) for d in dx]),
        ):
            counts, curves[prefix + key] = _ratio_curve(
                rows, x, area, n, "1", "1", "no_positive_widths"
            )
        curves[prefix + "counts"] = series(
            x, counts if n else [None] * len(x), None, n, axis="1", units="1"
        )
    return curves


class PoleSummary:
    def __init__(self, plan, s):
        self.plan = plan
        self.s = s
        self.kind = s["kind"]
        self.second_pass = self.kind in ("open_powers", "delay_correlation")
        self.samples = []
        self.opening_failures = [[] for _ in plan.multipliers]
        self.excluded = []
        self.n = 0
        self.moments = []
        self.bins = []
        self.details = {}
        self.ensemble = ensemble_for(plan.generation)
        self.prepared = None
        self.scale = None
        if "coordinate" in s:
            self.prepared = powers._coordinate(
                plan.generation, s["coordinate"], s["degree"], s["affine"]
            )
        if self.kind == "visible_delay":
            self.probes = np.asarray(s["energies"])
            self.moments = [Moment()] * len(self.probes)
        elif self.kind == "delay_correlation":
            _, spacing, self.probes = stats.endpoints(
                self.ensemble, s["center"], s["separations"]
            )
            self.details.update(spacing=spacing)
        elif "edges" in s:
            self.edges = np.array(s["edges"])
            self.bins = [
                Ratio()
                for _ in range((len(self.edges) - 1) * len(s.get("width_edges", [1])))
            ]
            self.details.update(
                edge_rule="left inclusive, final right inclusive",
                eligible=0,
                included=0,
                excluded_values=0,
                underflow=0,
                overflow=0,
            )
            if "width_edges" in s:
                self.y = np.asarray(s["width_edges"])
                self.representatives = np.sqrt(self.y[:-1]) * np.sqrt(self.y[1:])
                self.details.update(zero_width_count=0, outside_centers=0)
            if s.get("observable") == "coefficient":
                self.density = powers.reference(plan.generation, s["degree"]).density
                self.moments = [Moment()]
            if s.get("observable") == "widths":
                self.details.update(zero_width_count=0)
                if s["normalization"]:
                    compound = theory.physical_compound(plan, s["opening"])
                    grid, data, info = theory.weisskopf(compound)
                    self.scale = PchipInterpolator(
                        grid, data["weisskopf"], extrapolate=False
                    )
                    self.details["reference"] = info["source"]

    def accept(self, row):
        solutions = [
            resonances.opening(row, j) for j in range(len(self.opening_failures))
        ]
        for records, p in zip(self.opening_failures, solutions, strict=True):
            if not p.valid:
                records.append([row.index, p.reason])
        if self.kind == "open_powers":
            self.samples.append(
                [
                    _project(p, self.plan.generation, self.prepared, self.s)
                    for p in solutions
                ]
            )
            self.n += 1
            return
        p = solutions[self.s["opening"]]
        reason = p.reason
        if p.valid:
            if self.kind == "complex_histogram":
                self._complex(p)
            elif self.kind == "resonance_histogram":
                reason = self._histogram(p)
            else:
                trace = p.trace(self.probes)
                if not np.isfinite(trace).all():
                    reason = "unresolved_trace"
                elif self.kind == "visible_delay":
                    self.moments = [
                        m.merge(Moment.single(z))
                        for m, z in zip(self.moments, trace, strict=True)
                    ]
                else:
                    self.samples.append(trace.tolist())
        if reason == "ok":
            self.n += 1
        else:
            self.excluded.append([row.index, reason])

    def _histogram(self, p):
        s = self.s
        name = s["observable"]
        if name in ("centers", "gaps"):
            levels, info = powers._map(
                [p],
                self.plan.generation,
                self.prepared,
                s["coordinate"],
                s["degree"],
                s["affine"],
            )
            if not levels:
                return info["excluded"][0]
            data = levels[0] if name == "centers" else p.gaps(levels[0])
        elif name == "coefficient":
            c = self.density.compute_variate_coeffs(p.poles.real)[s["degree"]]
            if not np.isfinite(c):
                return "nonfinite_coefficient"
            data = np.array([c])
            self.moments[0] = self.moments[0].merge(Moment.single(c))
        else:
            data = p.widths
            if self.scale is not None:
                data, valid = stats.local_widths(
                    self.ensemble, p.poles.real, data, scale=self.scale
                )
                self.details["excluded_values"] += int((~valid).sum())
            self.details["zero_width_count"] += int(np.count_nonzero(data == 0))
        counts = np.histogram(data, self.edges)[0]
        self.details["eligible"] += len(data)
        self.details["included"] += int(counts.sum())
        self.details["underflow"] += int((data < self.edges[0]).sum())
        self.details["overflow"] += int((data > self.edges[-1]).sum())
        for ratio, x in zip(self.bins, counts, strict=True):
            ratio.add(int(x), len(data))
        return "ok"

    def _complex(self, p):
        counts, tails = stats._complex_bins(p, self.ensemble, self.edges, self.y)
        for key, v in tails.items():
            self.details[key] += v
        self.details["eligible"] += self.plan.dimension - tails["excluded_values"]
        included = int(counts.sum())
        self.details["included"] += included
        n = len(counts)
        for r, c in zip(self.bins[:n], counts, strict=True):
            r.add(
                sum(
                    int(a) * Fraction(b)
                    for a, b in zip(c, self.representatives, strict=True)
                ),
                int(c.sum()),
            )
        for r, c in zip(self.bins[n:], counts.T.flat, strict=True):
            r.add(int(c), included)

    def projection(self, row):
        if self.excluded and self.excluded[-1][0] == row.index:
            return self.excluded[-1][1]
        return self.samples[-1]

    def projections(self, count, failures):
        discarded = dict(self.excluded)
        it = iter(self.samples)
        for i in range(1, count + 1):
            yield discarded[i] if i in discarded else next(it)

    def snapshot(self):
        return dict(
            opening_failures=self.opening_failures,
            excluded=self.excluded,
            n=self.n,
            moments=[m.record() for m in self.moments],
            bins=[r.record() for r in self.bins],
            samples=self.samples,
            details=self.details,
        )

    def restore(self, data, count, failures):
        self.opening_failures = data["opening_failures"]
        _opening_failures(self.plan, self.opening_failures, count, failures)
        self.excluded = data["excluded"]
        self.n = count - len(self.excluded)
        if self.kind == "open_powers":
            if self.excluded:
                raise ValueError("Open powers require per-opening support")
        else:
            _support(self.excluded, count, self.opening_failures[self.s["opening"]])
        if (
            len(self.moments) != len(data["moments"])
            or len(self.bins) != len(data["bins"])
            or data["details"].keys() != self.details.keys()
            or len(data["samples"]) != (self.n if self.second_pass else 0)
        ):
            raise ValueError("Inconsistent pole checkpoint")
        self.moments = list(map(Moment.restore, data["moments"]))
        if any(m.count != self.n or m.imag for m in self.moments):
            raise ValueError("Invalid pole moment")
        self.bins = [
            Ratio.restore(rows, self.n, self.plan.dimension) for rows in data["bins"]
        ]
        self.samples = data["samples"]
        for k, v in self.details.items():
            if type(v) is not int and data["details"][k] != v:
                raise ValueError("Changed histogram normalization")
        self.details = data["details"]
        if self.snapshot() != data:
            raise ValueError("Inconsistent pole sample")

    def estimates(self):
        s = self.s
        n = self.n
        d = dict(opening_failures=self.opening_failures, **self.details)
        if self.kind == "open_powers":
            curves, settings = _powers(self.plan, self.prepared, s, self.samples)
            return curves, d | settings
        d.update(excluded=self.excluded)
        if "edges" in s:
            return _histogram(s, self.bins, self.moments, n), d
        curves = {}
        if self.kind == "visible_delay":
            channels = self.plan.contacts.channels
            mean, spread, se = _moments(self.moments, channels)
            trace, _, trace_se = _moments(self.moments)
            for name, point, error in (
                ("delay", mean, se),
                ("trace_mean", trace, trace_se),
                ("delay_spread", spread, None),
            ):
                missing = (
                    ("insufficient_draws" if n < 2 else "unrepresentable")
                    if name == "delay_spread"
                    else ("no_visible_trace" if not n else "unrepresentable")
                )
                curves[name] = series(
                    self.probes,
                    point,
                    error,
                    n,
                    axis="E",
                    units="1/E",
                    status=["ok" if z is not None else missing for z in point],
                    se_status=[
                        "ok"
                        if z is not None
                        else "insufficient_draws"
                        if n < 2
                        else "unrepresentable"
                        for z in error
                    ]
                    if error is not None
                    else None,
                )

        else:
            x = s["separations"]
            traces = np.asarray(self.samples).reshape(n, len(self.probes))
            center = traces[:, -1]
            first, second = np.split(traces[:, :-1], 2, axis=1)
            v, se = stats.correlation(first, second, center)
            reason = (
                "insufficient_draws"
                if n < 2
                else "zero_center_delay"
                if not center.any()
                else "unrepresentable"
            )
            error = (
                "insufficient_draws"
                if n < 3
                else "zero_center_delay_in_deletion"
                if np.count_nonzero(center) < 2
                else "unrepresentable"
            )
            curves["correlation"] = series(
                x,
                v,
                se,
                n,
                axis="1",
                units="1",
                status=["ok" if np.isfinite(a) else reason for a in v],
                se_status=["ok" if np.isfinite(a) else error for a in se],
            )
        return curves, d


def _support(excluded, count, raw):
    previous = 0
    for i, why in excluded:
        if (
            type(i) is not int
            or not previous < i <= count
            or type(why) is not str
            or not why
            or why == "ok"
        ):
            raise ValueError("Invalid excluded pole position")
        previous = i
    if not dict(raw).items() <= dict(excluded).items():
        raise ValueError("Lost pole failure")
    return set(dict(excluded))


def _power_axes(plan, m):
    d = m["diagnostics"]
    s = m["statistic"]
    if d.keys() != {"opening_failures", "openings"} or len(d["openings"]) != len(
        plan.multipliers
    ):
        raise ValueError("Inconsistent openings")
    axes = {}
    x = s["times"]
    axis = "1/" + _axis(s)
    count = m["count"]
    for j, info in enumerate(d["openings"]):
        if info.keys() - {
            "multiplicity",
            "argument_divisor",
            "reason",
            "phase_unresolved",
            "error_reason",
            "phase_scale",
            "damping",
            "normalization",
            "log_weight_scale",
            "scaled_normalization",
            "largest_share",
            "effective_rows",
            "min_remaining_scaled_weight",
            "nonempty",
            "paired_reason",
            "width_scale",
            "support",
            "basis",
            "integration",
            "calibration",
            "nodes",
            "excluded",
            "uncertain_edges",
            "retained",
            "paired",
        }:
            raise ValueError("Unexpected pole details")
        excluded = _support(info["excluded"], count, d["opening_failures"][j])
        if j == 0:
            first = excluded
        n = count - len(excluded)
        paired = count - len(first | excluded)
        unresolved = info["phase_unresolved"]
        if (
            info["retained"] != n
            or info["paired"] != paired
            or any(type(i) is not int or not 0 <= i < len(x) for i in unresolved)
            or unresolved != sorted(set(unresolved))
            or any(
                type(i) is not int or not 1 <= i <= count or i in excluded
                for i in info["uncertain_edges"]
            )
            or (info["reason"] == "no_eligible_draws") != (n == 0)
            or info["argument_divisor"] != (info["multiplicity"] if s["window"] else 1)
        ):
            raise ValueError("Inconsistent paired pole support")
        axes[f"opening{j}_contrast"] = (x, n, axis, "1")
        for mode in ("centers", "poles"):
            prefix = f"opening{j}_{mode}_"
            for name in (
                "ordinary",
                "ordinary_spread",
                "plugin",
                "connected",
                "ordinary_difference",
                "connected_difference",
                "deficit",
            ):
                if name == "deficit" and s["window"]:
                    continue
                axes[prefix + name] = (
                    x,
                    paired if "difference" in name else n,
                    axis,
                    "1",
                )
    return axes


def _histogram_axes(plan, s, d, n, values):
    keys = {
        "opening_failures",
        "excluded",
        "edge_rule",
        "eligible",
        "included",
        "excluded_values",
        "underflow",
        "overflow",
    }
    if "width_edges" in s:
        keys.update(("zero_width_count", "outside_centers"))
    if s.get("observable") == "widths":
        keys.add("zero_width_count")
        if s["normalization"]:
            keys.add("reference")
    if (
        d.keys() != keys
        or d["edge_rule"] != "left inclusive, final right inclusive"
        or any(
            type(d[k]) is not int or not 0 <= d[k] <= n * plan.dimension
            for k in keys - {"opening_failures", "excluded", "edge_rule", "reference"}
        )
        or d["eligible"]
        != d["included"]
        + d["underflow"]
        + d["overflow"]
        + d.get("outside_centers", 0)
        + (d["zero_width_count"] if "width_edges" in s else 0)
        or ("width_edges" in s or s.get("observable") in ("widths", "centers"))
        and d["eligible"] + d["excluded_values"] != n * plan.dimension
        or s.get("observable") == "coefficient"
        and d["eligible"] != n
    ):
        raise ValueError("Inconsistent pole bin coverage")
    axes = {}
    x = _midpoints(s).tolist()
    unit = _axis(s)
    names = ["counts", "density"]
    mass = 0
    if "width_edges" in s:
        axes["conditional_mean"] = (x, n, "1", "1")
        prefixes = [f"width{i}_" for i in range(len(s["width_edges"]) - 1)]
        names.extend(("conditional_mass", "log_density"))
    else:
        prefixes = [""]
        if s["observable"] == "coefficient":
            axes["mean"] = axes["spread"] = ([float(s["degree"])], n, "degree", "1")
    for pre in prefixes:
        for name in names:
            axes[pre + name] = (
                x,
                n,
                unit,
                "1" if name == "counts" or unit == "1" else "1/" + unit,
            )
        for v in values[pre + "counts"]["estimate"]:
            if (v is not None) != (n > 0) or v is not None and (v < 0 or v != int(v)):
                raise ValueError("Invalid pole counts")
            mass += v or 0
    if mass != d["included"]:
        raise ValueError("Inconsistent pole mass")
    return axes


def validate(plan, m, values):
    s = m["statistic"]
    d = m["diagnostics"]
    count = m["count"]
    check_failures(count, m["failures"])
    _opening_failures(plan, d["opening_failures"], count, m["failures"])
    if s["kind"] == "open_powers":
        axes = _power_axes(plan, m)
    else:
        n = count - len(
            _support(d["excluded"], count, d["opening_failures"][s["opening"]])
        )
        if "edges" in s:
            axes = _histogram_axes(plan, s, d, n, values)
        elif "energies" in s:
            if d.keys() != {"opening_failures", "excluded"}:
                raise ValueError("Unexpected trace details")
            axes = {
                k: (s["energies"], n, "E", "1/E")
                for k in ("delay", "delay_spread", "trace_mean")
            }
        else:
            spacing = stats.endpoints(
                ensemble_for(plan.generation), s["center"], s["separations"]
            )[1]
            if (
                d.keys() != {"opening_failures", "excluded", "spacing"}
                or d["spacing"] != spacing
            ):
                raise ValueError("Incorrect separation scale")
            axes = {"correlation": (s["separations"], n, "1", "1")}
    if values.keys() != axes.keys():
        raise ValueError("Unexpected pole quantities")
    for key, c in values.items():
        x, n, axis, unit = axes[key]
        minimum = 1 + int(
            "connected" in key or key.endswith("spread") or key == "correlation"
        )
        if (
            c["axis"] != axis
            or c["units"] != unit
            or c["x"] != x
            or c["retained"] != [n] * len(x)
        ):
            raise ValueError("Inconsistent pole axis or support")
        for field, reason in (("estimate", "status"), ("se", "se_status")):
            if any(
                (v is not None) != (r == "ok")
                for v, r in zip(c[field], c[reason], strict=True)
            ):
                raise ValueError("Inconsistent pole status")
            if (
                n < minimum + int(field == "se")
                or field == "se"
                and key.endswith(("counts", "spread", "plugin"))
            ) and any(v is not None for v in c[field]):
                raise ValueError("Insufficient pole support")
        if s["kind"] == "open_powers":
            j = int(key.split("_")[0][7:])
            settings = d["openings"]
            related = [settings[j], settings[0]] if "difference" in key else [settings[j]]
            for info in related:
                if (
                    info["reason"] != "ok"
                    or info["damping"] != "ok"
                    and ("poles_" in key or key.endswith("contrast"))
                ):
                    missing = range(len(x))
                else:
                    missing = info["phase_unresolved"]
                if any(
                    c["estimate"][i] is not None or c["se"][i] is not None
                    for i in missing
                ):
                    raise ValueError("Resolved a withheld pole point")


_DELAY = ("universal_1", "universal_2", "ericson_1", "ericson_2")


def check_model(plan, m, model):
    s = m["statistic"]
    key = model["quantity"]
    law = model["law"]
    if not (
        law == "closed_density"
        and key == "delay"
        and s["kind"] == "visible_delay"
        or law in ("weak", "ideal")
        and key == "density"
        and s.get("normalization") == "weisskopf"
        or law in ("weisskopf", "moldauer")
        and key == "conditional_mean"
        and s["kind"] == "complex_histogram"
        or law in _DELAY
        and key == "correlation"
        and s["kind"] == "delay_correlation"
    ):
        raise ValueError("Incompatible pole reference")


def prediction(parent, plan, law, key):
    m = parent.metadata
    check_model(plan, m, dict(quantity=key, law=law))
    s = m["statistic"]
    curve = parent.values[key]
    x = np.asarray(curve["x"])
    status = None
    if law == "closed_density":
        ensemble = ensemble_for(plan.generation)
        values = (
            2
            * np.pi
            * plan.dimension
            * ensemble.spectral_density.weight_pdf(x)
            / plan.contacts.channels
        )
        source = "Closed density per physical channel, lossless background"
    else:
        compound = theory.physical_compound(plan, s["opening"])
        if law in ("weak", "ideal"):
            _, data, info = theory.benchmarks(compound, widths=x)
            values = data[law]
            source = law + " at bin centers. " + info["interpretation"]
        elif law in ("weisskopf", "moldauer"):
            grid, data, info = theory.weisskopf(compound)
            y = data[law]
            energies = x * plan.generation.radius
            values = (
                PchipInterpolator(grid, y, extrapolate=False)(energies)
                if np.isfinite(y).all()
                else np.full_like(x, np.nan)
            )
            source = f"{law} ({info['backend']}) at bin centers, unconditioned"
        else:
            _, data, info = theory.delay_predictions(
                compound, separations=x, center=s["center"]
            )
            values = data[law]
            status = [
                AccuracyStatus(int(code)).name.lower()
                if isfinite(y)
                else info["reasons"].get(law, "unavailable")
                for code, y in zip(data[law + "_accuracy_status"], values, strict=True)
            ]
            source = f"{law} ({info['backend']}) fixed contacts, historical benchmark"
    return dict(
        parent_id=parent.id,
        quantity=key,
        units=curve["units"],
        law=law,
        source=source,
        value=list(map(finite, values)),
        status=status or ["ok" if isfinite(v) else "unavailable" for v in values],
    )
