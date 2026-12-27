from dataclasses import dataclass

import numpy as np
import psutil

from ..coordinates import ambiguous_cut, map_levels
from ..power import (
    PairedPower,
    common_weights,
    deletion_error,
    level_weights,
    paired_power,
    phase_origin,
    trace_pair,
    window_spec,
)
from ..records import POWER_METHOD, ResonanceResult
from .resonances import opening
from .spectra import _reference as reference
from .spectra import _time_grid


def _coordinate(generation, coordinate, degree, affine):
    if coordinate not in ("raw", "affine", "ensemble", "fit"):
        raise ValueError("Unknown pole coordinate")
    if (degree is not None) != (coordinate == "fit"):
        raise ValueError("Specify a positive polynomial degree only for a fit")
    if (affine is not None) != (coordinate == "affine"):
        raise ValueError("Specify scale and shift only for an affine map")
    if coordinate == "raw":
        return "E", 1.0, None
    if coordinate == "affine":
        parameters = np.asarray(affine)
        if (
            parameters.dtype.kind not in "iuf"
            or parameters.shape != (2,)
            or not np.isfinite(parameters).all()
            or parameters[0] <= 0
        ):
            raise ValueError("Require a positive finite scale and a finite offset")
        return "x", float(parameters[0]), None
    count = reference(generation, degree)
    basis = 1 + count.density.max_polynomial_degree
    workspace = 64 * basis * (count.density.num_lerp_pts + generation.dimension + basis)
    if workspace > psutil.virtual_memory().available:
        raise MemoryError("Count interpolation exceeds available workspace")
    uniform = coordinate == "ensemble" and generation.law == "Poisson"
    scale = 0.5 * generation.dimension / generation.radius if uniform else None
    return "state", scale, count


def mapped(run, opening_index, *, coordinate="raw", degree=None, affine=None):
    generation = run.plan.generation
    prepared = _coordinate(generation, coordinate, degree, affine)
    return _map(
        (opening(row, opening_index) for row in run.rows),
        generation,
        prepared,
        coordinate,
        degree,
        affine,
    )


def _map(solutions, generation, prepared, coordinate, degree, affine):
    unit, scale, count = prepared
    details = dict(
        coordinate=coordinate,
        unit=unit,
        time_unit="1/" + unit,
        width_scale=scale,
        degree=degree,
        affine=None if affine is None else np.asarray(affine, dtype=float).tolist(),
        maps=[],
        excluded=[],
    )
    if count is not None:
        details.update(
            support=list(count.density.support),
            basis={"Poisson": "Legendre", "SYK": "Q-Hermite"}.get(
                generation.law, "Chebyshev U"
            ),
            calibration="per complete row" if degree else "fixed ensemble density",
            integration=count.integration if scale is None else "uniform count from E=0",
            nodes=len(count.grid),
        )
    levels = {}
    for i, solution in enumerate(solutions):
        details["maps"].append(None)
        if not solution.valid:
            details["excluded"].append(solution.reason)
            continue
        centers = solution.centers
        x = centers
        reason = None
        if coordinate == "affine":
            with np.errstate(over="ignore", invalid="ignore"):
                x = scale * centers + float(affine[1])
            if not np.isfinite(x).all():
                reason = "nonfinite coordinate"
        if count is not None:
            result = map_levels(
                centers, coordinate=coordinate, degree=degree, reference=count
            )
            x, reason = result.values, result.reason
            details["maps"][-1] = dict(
                coefficients=result.coefficients.tolist(),
                coordinates=None if x is None else x.tolist(),
                mass_residual=result.mass_residual,
                resolution=result.resolution,
                minimum_polynomial=result.minimum_polynomial,
                minimum_slope=result.minimum_slope,
            )
        if reason in (None, "collapsed levels") and coordinate != "raw":
            groups = solution.groups
            distinct = (groups[1:] != groups[:-1]) | (groups[1:] == 0)
            collapsed = (np.diff(x) == 0) & distinct & (np.diff(centers) != 0)
            reason = "collapsed levels" if collapsed.any() else None
        details["excluded"].append(reason)
        if reason is None:
            levels[i] = x
    details["retained"] = len(levels)
    return levels, details


@dataclass(frozen=True)
class View:
    levels: dict
    widths: dict
    windows: dict | None
    arguments: np.ndarray
    multiplicity: int
    details: dict


def _view(solutions, levels, details, times, window, precision):
    """Prepare the pole and center traces of one opening for common arguments.

    Keep every algebraic contribution. For z = E − iΓ/2 the raw pole contributes
    exp(−iEu) exp(−Γu/2) and its center contributes exp(−iEu). Full width Γ has
    energy units. For t ≥ 0 use u = t for a complete trace and u = t/g for a
    window with one resolved multiplicity g.

    Return a View and update details with mapping, support and damping status.
    Mixed multiplicity can veto a window. A nonlinear coordinate without a usable
    width map can withhold damping even when center data remain usable.
    """
    groups = [s.multiplicity if s.valid else None for s in solutions]
    surviving = set(groups) - {None}
    g = surviving.pop() if len(surviving) == 1 else 0
    scale = details["width_scale"]
    widths = {}
    for i, x in levels.items():
        gamma = solutions[i].physical_widths
        if scale is None:
            if gamma.any():
                details["damping"] = "nonlinear_width_map_unavailable"
            widths[i] = np.zeros_like(x)
        else:
            with np.errstate(over="ignore"):
                widths[i] = scale * gamma
            if not np.isfinite(widths[i]).all() or ((gamma > 0) & (widths[i] == 0)).any():
                details["damping"] = "unrepresentable_width"
                widths[i] = np.zeros_like(x)
    details.setdefault("damping", "ok")
    # Only a window needs a common resolved multiplicity across draws at this opening.
    divisor = 1 if window is None else g
    details.update(
        multiplicity=g or None,
        row_multiplicities=groups,
        argument_divisor=divisor or None,
        reason="ok",
        phase_unresolved=[],
        error_reason="ok",
    )
    arguments = np.zeros_like(times)
    windows = None
    if not levels:
        details["reason"] = "no_eligible_draws"
    elif not divisor:
        details["reason"] = "mixed_or_unresolved_multiplicity"
    else:
        arguments = times / divisor
        d = len(next(iter(levels.values())))
        if window is None:
            details["normalization"] = d**2
        else:
            coordinates = levels.copy()
            if window["kind"] == "hard":
                unresolved = []
                for i, x in levels.items():
                    if details["coordinate"] == "raw":
                        coordinates[i] = solutions[i].boundary_centers(window)
                        if coordinates[i] is None:
                            unresolved.append(i)
                    elif details["maps"][i] is not None and ambiguous_cut(
                        x, window, details["maps"][i]["resolution"]
                    ):
                        unresolved.append(i)
                if unresolved:
                    details.update(
                        reason="unresolved_window_boundary", uncertain_edges=unresolved
                    )
                    return View(levels, widths, None, arguments, g, details)
            windows = {
                i: level_weights(
                    x,
                    window=window,
                    correction=solutions[i].center_correction
                    if details["coordinate"] == "raw"
                    else None,
                )
                for i, x in coordinates.items()
            }
            _, diagonal, shift = common_weights(list(windows.values()))
            total = float(diagonal.sum())
            if shift is None:
                details["reason"] = "unresolved_gaussian_scale"
            elif not total:
                details["reason"] = "zero_pooled_weight"
            else:
                norm = d * g * total / len(levels)
                scale2 = float(np.exp(2 * shift))
                details.update(
                    log_weight_scale=shift if np.isfinite(shift) else None,
                    normalization=norm * scale2 if scale2 else None,
                    scaled_normalization=norm,
                    scaled_squared_weights=diagonal.tolist(),
                    largest_share=float(diagonal.max() / total),
                    effective_rows=total**2 / float(diagonal @ diagonal),
                    min_remaining_scaled_weight=float(
                        np.delete(diagonal, diagonal.argmax()).sum()
                    ),
                    nonempty=sum(bool(w.weights.any()) for w in windows.values()),
                )
                if details["nonempty"] == 1 and len(levels) > 1:
                    details["error_reason"] = "zero_deletion_weight"
        eps = float(np.finfo(precision).eps)
        error = max(float(abs(x).max()) for x in levels.values()) * eps
        if scale is not None:
            error = max(error, scale * max(solutions[i].phase_error for i in levels))
        with np.errstate(over="ignore", invalid="ignore"):
            caution = (arguments > 0) & (arguments * error >= np.sqrt(eps))
        details["phase_scale"] = error if np.isfinite(error) else None
        details["phase_unresolved"] = np.flatnonzero(caution).tolist()
        arguments[caution] = 0
    return View(levels, widths, windows, arguments, g, details)


@dataclass(frozen=True)
class WindowPair(PairedPower):
    loss: np.ndarray
    multiplicity: int
    plateau_count: int


def _reduce(view, positions, tile, single=None):
    windows = None if view.windows is None else [view.windows[i] for i in positions]
    if windows is not None and not any(w.weights.any() for w in windows):
        return None
    origin = phase_origin([view.levels[i] for i in positions])
    rows = [
        trace_pair(
            view.levels[i],
            widths=view.widths[i],
            origin=origin,
            arguments=view.arguments[tile],
            window=None if view.windows is None else view.windows[i],
        )
        for i in positions
    ]
    result = paired_power(
        rows,
        dimension=len(view.levels[positions[0]]),
        windows=windows,
        multiplicity=view.multiplicity,
        single=single,
    )
    if windows is None:
        return result
    d = len(view.levels[positions[0]])
    factors, diagonal, _ = common_weights(windows)
    if all(w.pivot is None and w.weights.sum() <= 1 for w in windows):
        result.values["ordinary"][0] = 1 / (d * view.multiplicity)
        changes = result.changes["ordinary"][:, 0]
        changes[np.isfinite(changes)] = 0
        result.values["ordinary_se"][0] = deletion_error(changes)
    core = windows[0].core
    if windows[0].pivot is not None and all(w.core == core for w in windows):
        offset = np.array([w.power_offset for w in windows])
    else:
        core = d
        offset = np.array(
            [
                -d * w.scatter
                if w.pivot is not None
                else w.weights.sum() * (w.weights.sum() - d)
                for w in windows
            ]
        )
    losses = np.stack([row.deficit for row in rows]) - offset[:, None, None]
    loss = np.sum(factors[:, None, None] ** 2 * losses, axis=0) / (
        d * view.multiplicity * diagonal.sum()
    )
    return WindowPair(result.values, result.changes, loss, view.multiplicity, core)


def _difference(current: PairedPower, first: PairedPower, name):
    difference = current.values[name] - first.values[name]
    changes = current.changes[name] - first.changes[name]
    if name == "ordinary":
        scale = current.values[name] + first.values[name]
        if "deficit" in current.values:
            deficits = current.values["deficit"] + first.values["deficit"]
            coherent = deficits < scale
            difference[coherent] = (
                first.values["deficit"][coherent] - current.values["deficit"][coherent]
            )
            scale = np.minimum(scale, deficits)
        elif (
            isinstance(current, WindowPair)
            and isinstance(first, WindowPair)
            and current.multiplicity == first.multiplicity
            and current.plateau_count == first.plateau_count
        ):
            losses = abs(current.loss) + abs(first.loss)
            coherent = (losses < scale) & (
                abs(difference) < np.sqrt(np.finfo(float).eps) * scale
            )
            difference[coherent] = (first.loss - current.loss)[coherent]
            scale = np.where(coherent, losses, scale)
        left, right = current.values["contrast"], first.values["contrast"]
        via_centers = abs(difference[0]) + abs(left) + abs(right) < scale[1]
        difference[1, via_centers] = (difference[0] + (left - right))[via_centers]
        damping_change = current.changes["contrast"] - first.changes["contrast"]
        changes[:, 1, via_centers] = (changes[:, 0] + damping_change)[:, via_centers]
    return difference, deletion_error(changes)


def _curves(views, times, window, single=None, *, tile_limit=128):
    names = [
        "ordinary",
        "ordinary_se",
        "ordinary_spread",
        "plugin",
        "connected",
        "connected_se",
        "ordinary_difference",
        "ordinary_difference_se",
        "connected_difference",
        "connected_difference_se",
    ]
    if window is None:
        names += ["deficit", "deficit_se"]
    if single is not None:
        if type(single) is not int or any(single not in v.levels for v in views):
            raise ValueError("Select a row retained at all openings")
        names.append("single")
    shape = len(views), 2, len(times)
    n = max(len(v.levels) for v in views)
    d = max((len(x) for v in views for x in v.levels.values()), default=0)
    available = psutil.virtual_memory().available - 512 * len(views) * len(times)
    tile_size = min(128, tile_limit, available // (2048 * n + 512 * d + 1))
    if tile_size < 1:
        raise MemoryError("Insufficient memory for paired pole power")
    values = {k: np.full(shape, np.nan) for k in names}
    for name in ("contrast", "contrast_se"):
        values[name] = np.full((len(views), len(times)), np.nan)
    first = views[0]
    for s, view in enumerate(views):
        paired = sorted(view.levels.keys() & first.levels.keys())
        info = view.details
        info["paired_positions"] = paired
        if info["reason"] != "ok":
            continue
        positions = list(view.levels)
        selected = None if single is None else positions.index(single)
        for start in range(0, len(times), tile_size):
            tile = slice(start, start + tile_size)
            full = _reduce(view, positions, tile, selected)
            for name, data in full.values.items():
                values[name][s, ..., tile] = data
            if not paired or first.details["reason"] != "ok":
                continue
            current = (
                full if len(paired) == len(view.levels) else _reduce(view, paired, tile)
            )
            baseline = current if not s else _reduce(first, paired, tile)
            if current is None or baseline is None:
                info["paired_reason"] = "zero_pooled_weight"
                continue
            for name in ("ordinary", "connected"):
                diff, se = _difference(current, baseline, name)
                values[name + "_difference"][s, :, tile] = diff
                values[name + "_difference_se"][s, :, tile] = se
        for name, data in values.items():
            related = [view, first] if "difference" in name else [view]
            for other in related:
                data[s][..., other.details["phase_unresolved"]] = np.nan
                if other.details["damping"] != "ok":
                    if name.startswith("contrast"):
                        data[s] = np.nan
                    else:
                        data[s, 1] = np.nan
    return values


def point_status(result, name):
    return _status(name, result.payload[name], result.details["openings"])


def _status(name, values, settings):
    status = np.full(values.shape, "ok", dtype=object)
    if name == "times":
        return status
    paired = "difference" in name
    for s, info in enumerate(settings):
        n = len(info["paired_positions"]) if paired else info["retained"]
        minimum = 1 + name.startswith("connected") + name.endswith(("_se", "_spread"))
        status[s] = "insufficient_draws" if n < minimum else "zero_deletion_weight"
        if paired and "paired_reason" in info:
            status[s] = info["paired_reason"]
        for other in [settings[0], info] if paired else [info]:
            if other["damping"] != "ok":
                if name.startswith("contrast"):
                    status[s] = other["damping"]
                else:
                    status[s, 1] = other["damping"]
            status[s][..., other["phase_unresolved"]] = "phase_unresolved"
            if other["reason"] != "ok":
                status[s] = other["reason"]
    return np.where(np.isnan(values), status, "ok")


def estimate(run, *, statistic, uncertainty):
    if (
        statistic.get("kind") != "open_powers"
        or uncertainty != "delete_draw"
        or not {"times", "window"} <= statistic.keys()
        or statistic.keys()
        - {"kind", "times", "window", "coordinate", "degree", "affine", "single"}
    ):
        raise ValueError(
            "Request open powers with times, a window and whole-draw deletion"
        )
    times = _time_grid(statistic["times"])
    if np.any(times < 0):
        raise ValueError("Open power requires nonnegative times")
    window = window_spec(statistic["window"])
    coordinate = statistic.get("coordinate", "raw")
    plan = run.plan
    rows = run.rows
    if (
        256 * len(rows) * len(plan.multipliers) * plan.dimension
        > psutil.virtual_memory().available
    ):
        raise MemoryError("Insufficient memory for resonance maps")
    views = []
    for s in range(len(plan.multipliers)):
        levels, info = mapped(
            run,
            s,
            coordinate=coordinate,
            degree=statistic.get("degree"),
            affine=statistic.get("affine"),
        )
        solutions = [opening(row, s) for row in rows]
        views.append(
            _view(solutions, levels, info, times, window, plan.generation.precision)
        )
    values = _curves(views, times, window, statistic.get("single"))
    common = set.intersection(*(set(v.levels) for v in views))
    details = dict(
        modes=["centers", "poles"],
        algorithm=POWER_METHOD,
        single=statistic.get("single"),
        multipliers=list(plan.multipliers),
        window=window,
        coordinate=coordinate,
        time_unit=views[0].details["time_unit"],
        openings=[v.details for v in views],
        selection="Per opening. Difference from first opening on common Hamiltonians",
        excluded_count=int(run.valid.sum()) - len(common),
        contrast="Ordinary pole power minus center power at the same opening",
        uncertainty="Whole-draw deletions refit pooled weight. Spread uses full pooled denominator",
        connected="Sample complex variance. Correction of numerator leaves possible ratio bias",
        phase_screen="sqrt(input epsilon) for one relative epsilon or raw forward sensitivity",
        axes={
            k: ["opening", "mode", "time"] if v.ndim == 3 else ["opening", "time"]
            for k, v in values.items()
        },
        units={k: "1" for k in values},
    )
    return ResonanceResult(
        parent_id=run.id,
        membership=run.membership,
        generation=plan.generation,
        retained=len(common),
        times=times,
        details=details,
        coordinate=coordinate,
        time_unit=details["time_unit"],
        kind="resonances",
        method="open_powers",
        values=values,
    )
