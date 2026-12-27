from dataclasses import dataclass

import attrs
import numpy as np
import psutil

from .. import multiplets
from ..coordinates import CountReference, ambiguous_cut, distinct_gaps, map_levels
from ..draws import Draw, check_input, component_digest
from ..evolution import phase_diagnostics
from ..plans import ensemble_for
from ..power import (
    common_weights,
    complete_power,
    estimate_power,
    level_weights,
    phase_origin,
    trace_amplitude,
    trace_increment,
    window_spec,
)
from ..records import POWER_METHOD, Estimate, Observation, Plan, Prediction, Run, withhold
from ..solves import eigensystem
from ..theory.spectra import (
    bulk_calibration,
    bulk_connected,
    gaussian_bulk,
    poisson_power,
    uniform_window,
)


def measure(draw: Draw, *, plan: Plan, workspace: None = None) -> Observation:
    if workspace is not None or plan.experiment != "spectra":
        raise ValueError("Require a spectrum plan without additional workspace")
    check_input(draw, plan)
    evidence = None
    if multiplets.requires_centers(plan.generation):
        evidence = multiplets.centers(draw.matrix, plan.generation)
    if draw.levels is None:
        scale = max(float(np.abs(column).max()) for column in draw.matrix.T)
        spectrum = eigensystem(draw.matrix, vectors=False)
        levels, status, reason = spectrum.energies, spectrum.status, spectrum.reason
        if evidence is not None and reason != "ok":
            evidence.fill(np.nan)
    else:
        levels, status, reason = draw.levels, None, "ok"
        scale = float(np.abs(levels).max())
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=levels.astype(float, copy=False),
        evidence=evidence,
        key_digest=component_digest(draw.key),
        status=status,
        reason=reason,
        scale=scale,
        frame_digest=component_digest(draw.frame_key) if draw.frame_key else None,
        coefficient_fingerprint=draw.coefficient_fingerprint,
    )


def _time_grid(times):
    values = np.asarray(times)
    if values.dtype.kind not in "iuf" or values.ndim != 1 or not values.size:
        raise ValueError("Supply times as a nonempty real vector")
    grid = values.astype(np.float64)
    if not np.isfinite(grid).all():
        raise ValueError("Supply finite times")
    return grid


def _reference(generation, degree):
    if degree is not None and (type(degree) is not int or degree < 1):
        raise ValueError("Require a positive integer fit degree")
    density = ensemble_for(generation).spectral_density
    return CountReference(attrs.evolve(density, max_polynomial_degree=degree or 0))


def _mapped(rows, coordinate, degree, eligible):
    if coordinate not in ("raw", "ensemble", "fit") or (coordinate == "fit") != (
        degree is not None
    ):
        raise ValueError("Specify raw, ensemble or fit with degree")
    generation = rows.plan.generation
    reference = None if coordinate == "raw" else _reference(generation, degree)
    observations = rows.rows
    if reference is not None:
        k = reference.density.max_polynomial_degree + 1
        interpolation = (
            64 * k * (reference.density.num_lerp_pts + generation.dimension + k)
        )
        fitted = 128 * len(observations) * (generation.dimension + k)
        if interpolation + fitted > psutil.virtual_memory().available:
            raise MemoryError("Spectral coordinate workspace exceeds available memory")
    if eligible is None:
        eligible = range(len(observations))
    selection = set(eligible)
    if len(selection) != len(eligible) or any(
        type(i) is not int or not 0 <= i < len(observations) for i in selection
    ):
        raise ValueError("Require unique positions in the parent run")
    excluded = []
    unresolved = []
    mapped = {}
    diagnostics = []
    for index, row in enumerate(observations):
        if not row.valid or index not in selection:
            excluded.append(row.reason if not row.valid else "outside selection")
            diagnostics.append(None)
            continue
        levels = multiplets.levels(row, generation)
        if levels is None:
            unresolved.append(index)
            levels = row.energies
        result = map_levels(
            levels,
            coordinate=coordinate,
            reference=reference,
            degree=degree,
            multiplicity=generation.multiplicity,
        )
        excluded.append(result.reason)
        if result.reason is None:
            mapped[index] = result.values
        if coordinate != "raw":
            diagnostics.append(
                dict(
                    coefficients=result.coefficients.tolist(),
                    mass_residual=result.mass_residual,
                    resolution=result.resolution,
                    minimum_slope=result.minimum_slope,
                    minimum_polynomial=result.minimum_polynomial,
                    coordinates=None if result.values is None else result.values.tolist(),
                )
            )
    details = dict(
        coordinate=coordinate,
        time_unit="1/E" if coordinate == "raw" else "1/state",
        degree=degree,
        excluded=excluded,
        unresolved_multiplets=unresolved,
        excluded_count=int(rows.valid.sum()) - len(mapped),
    )
    if reference is not None:
        details.update(
            basis={"SYK": "Q-Hermite", "Poisson": "Legendre"}.get(
                generation.law, "Chebyshev U"
            ),
            calibration="fixed ensemble density"
            if degree is None
            else "per complete row",
            support=list(reference.density.support),
            integration=reference.integration,
            nodes=len(reference.grid),
            maps=diagnostics,
        )
    return mapped, details


def _block_diagnostics(mapped, g, times, precision):
    evidence = []
    latest = float(np.abs(times).max())
    for index, x in mapped.items():
        blocks = x.reshape(-1, g)
        split = float(np.max(blocks[:, -1] - blocks[:, 0]))
        gap = float(np.min(blocks[1:, 0] - blocks[:-1, -1])) if len(blocks) > 1 else None
        evidence.append(
            dict(
                position=index,
                largest_split=split,
                minimum_interblock_gap=gap,
                unresolved=gap is not None and gap <= split,
                split_phase=split * latest if np.isfinite(split * latest) else None,
                phase_per_relative_epsilon=float(np.abs(x).max())
                * float(np.finfo(precision).eps)
                * latest,
            )
        )
    return evidence


def _windows(rows, mapped, window, details):
    levels = list(mapped.values())
    if window is None:
        return None
    unresolved = details["unresolved_multiplets"]
    if unresolved:
        details["window_reason"] = "unresolved_multiplets"
    if window["kind"] == "hard":
        uncertain = []
        for j, (i, x) in enumerate(mapped.items()):
            if details["coordinate"] == "raw":
                adjusted = multiplets.boundary_levels(
                    rows.rows[i], rows.plan.generation, window
                )
                if adjusted is None:
                    uncertain.append(i)
                else:
                    levels[j] = adjusted
            elif ambiguous_cut(x, window, details["maps"][i]["resolution"]):
                uncertain.append(i)
        if uncertain:
            details["uncertain_edges"] = uncertain
            details.setdefault("window_reason", "unresolved_window_boundary")
    generation = rows.plan.generation
    refine = (
        details["coordinate"] == "raw"
        and window["kind"] == "gaussian"
        and multiplets.requires_centers(generation)
    )
    windows = []
    for i, x in zip(mapped, levels, strict=True):
        correction = None
        if refine and i not in unresolved:
            correction = rows.rows[i].evidence[generation.dimension // 2 :].repeat(2)
        windows.append(level_weights(x, window=window, correction=correction))
    return windows


def _normalization(windows, count, dimension, g, details):
    if windows is None:
        details["normalization"] = dimension**2
        return np.ones(count), dimension**2
    factors, diagonal, shift = common_weights(windows)
    total = float(diagonal.sum())
    norm = dimension * g * total / count if total else None
    scale2 = float(np.exp(2 * shift)) if shift is not None else 0.0
    details.update(
        normalization=norm * scale2 if norm and scale2 else None,
        scaled_normalization=norm,
        log_weight_scale=shift if shift is not None and np.isfinite(shift) else None,
        squared_weights=(scale2 * diagonal).tolist() if scale2 else None,
        scaled_squared_weights=diagonal.tolist(),
        nonempty=sum(bool(w.weights.any()) for w in windows),
        support="positive" if total else "empty",
        largest_share=float(diagonal.max() / total) if total else None,
        effective_rows=total**2 / float(diagonal @ diagonal) if total else None,
        min_remaining_scaled_weight=float(np.delete(diagonal, diagonal.argmax()).sum())
        if total
        else None,
    )
    return factors, norm


def _qualify_phases(rows, mapped, arguments, details, series, extra):
    observations = rows.rows

    def diagnostics(selection):
        return phase_diagnostics(
            [observations[index] for index in selection],
            times=arguments,
            generation=rows.plan.generation,
            levels=None if details["coordinate"] == "raw" else selection.values(),
        )

    evidence = diagnostics(mapped)
    withhold(
        details,
        series | extra,
        ("ordinary", "connected", "plugin", "deficit"),
        evidence["phase_unresolved"],
        "phase_unresolved",
    )
    single = details["single"]
    if single is not None:
        selected = diagnostics({single: mapped[single]})
        withhold(
            details, extra, ("single",), selected["phase_unresolved"], "phase_unresolved"
        )
        evidence.update({"single_" + key: value for key, value in selected.items()})
    details["diagnostics"] = list(evidence)
    details["phase_check"] = (
        "Flag phase sensitivity, physical residual times argument or split phase "
        "reaching sqrt(generation epsilon) radians. This screen cannot bound "
        "forward error. Mapped coordinates omit raw residuals. An auxiliary "
        "Poisson solve does not determine physical energy errors."
    )
    extra.update(
        {key: value.astype(float, copy=False) for key, value in evidence.items()}
    )


def estimate(
    rows: Run, *, statistic, uncertainty: str, changes=None, tile_limit=128
) -> Estimate:
    if (
        statistic.get("kind") != "power"
        or uncertainty != "delete_draw"
        or not {"times", "window"} <= statistic.keys()
        or statistic.keys()
        - {"kind", "times", "window", "coordinate", "degree", "eligible", "single"}
    ):
        raise ValueError("Request spectral power with whole-draw deletion")
    times = _time_grid(statistic["times"])
    coordinate = statistic.get("coordinate", "raw")
    mapped, details = _mapped(
        rows, coordinate, statistic.get("degree"), statistic.get("eligible")
    )
    single = statistic.get("single")
    if single is not None and (type(single) is not int or single not in mapped):
        raise ValueError("Select a retained row position")
    generation = rows.plan.generation
    d, g = generation.dimension, generation.multiplicity
    window = window_spec(statistic["window"])
    grid_bytes = 512 * len(times)
    if grid_bytes + 16 * d * len(mapped) > psutil.virtual_memory().available:
        raise MemoryError("Insufficient room for spectral weights and output grid")
    arguments = times if window is None else times / g
    details.update(
        window=window,
        argument_divisor=1 if window is None else g,
        algorithm=POWER_METHOD,
        blocks=_block_diagnostics(mapped, g, arguments, generation.precision),
        single=single,
    )
    windows = _windows(rows, mapped, window, details)
    factors, norm = _normalization(windows, len(mapped), d, g, details)
    origin = phase_origin(mapped.values()) if mapped else 0.0
    series = {name: np.empty_like(times) for name in Estimate.arrays if name != "times"}
    extra = dict(ordinary_spread=np.full_like(times, np.nan))
    if window is None:
        extra["deficit"] = np.full_like(times, np.nan)
    if single is not None:
        extra["single"] = np.full_like(times, np.nan)
        position = list(mapped).index(single)
    bytes_per_time = 768 * len(mapped) + 128 * d
    tile_size = min(
        min(tile_limit, 128),
        (psutil.virtual_memory().available - grid_bytes) // bytes_per_time,
    )
    if tile_size < 1:
        raise MemoryError("Insufficient room for spectral inference")
    unresolved = phase_diagnostics(
        [rows.rows[index] for index in mapped],
        times=arguments,
        generation=generation,
        levels=None if coordinate == "raw" else mapped.values(),
    )["phase_unresolved"]
    safe_times = np.where(unresolved, 0.0, times)
    safe_arguments = np.where(unresolved, 0.0, arguments)
    for start in range(0, len(times), tile_size):
        tile = slice(start, start + tile_size)
        amplitudes = np.empty((len(mapped), times[tile].size), dtype=np.complex128)
        increments = np.empty_like(amplitudes)
        window_deficits = np.empty(amplitudes.shape) if windows is not None else None
        complete_rows = None
        if windows is None:
            powers = np.empty(amplitudes.shape)
            deficits = np.empty_like(powers)
            for i, x in enumerate(mapped.values()):
                increments[i], _ = trace_increment(
                    x, arguments=safe_arguments[tile], origin=origin, window=None
                )
                amplitudes[i], powers[i], deficits[i] = complete_power(
                    x, times=safe_times[tile], multiplicity=g
                )
            complete_rows = powers, deficits
            if mapped:
                extra["deficit"][tile] = deficits.mean(axis=0)
        else:
            for i, x in enumerate(mapped.values()):
                increments[i], window_deficits[i] = trace_increment(
                    x, arguments=safe_arguments[tile], origin=origin, window=windows[i]
                )
                amplitudes[i] = trace_amplitude(
                    x,
                    times=safe_times[tile],
                    window=windows[i],
                    multiplicity=g,
                    widths=None,
                )
            if norm:
                powers = np.abs(amplitudes * factors[:, None]) ** 2 / norm
        tile_changes = {} if changes is not None else None
        power = estimate_power(
            amplitudes,
            dimension=d,
            window=windows,
            multiplicity=g,
            uncertainty=uncertainty,
            complete_rows=complete_rows,
            increments=increments,
            window_deficits=window_deficits,
            changes=tile_changes,
        )
        if changes is not None:
            for grid_position in changes:
                j = grid_position - start
                if 0 <= j < times[tile].size:
                    selected = {
                        name: delta[:, j].copy()
                        for name, delta in tile_changes.items()
                        if name not in ("plateau", "offset")
                    }
                    if "plateau" in tile_changes:
                        for key in ("plateau", "offset"):
                            selected[key] = float(tile_changes[key][0, j])
                    if selected and windows is not None:
                        selected["dephasing"] = float(
                            (factors**2 @ window_deficits[:, j]) / (norm * len(mapped))
                        )
                    changes[grid_position] = selected
        for name, values in series.items():
            values[tile] = getattr(power, name)
        if norm:
            if len(mapped) > 1:
                extra["ordinary_spread"][tile] = power.ordinary_spread
            if single is not None:
                extra["single"][tile] = powers[position]
    if window is None:
        extra["deficit_se"] = series["ordinary_se"].copy()
    if "window_reason" in details:
        details["support"] = "unresolved"
        withhold(
            details,
            series | extra,
            ("ordinary", "connected", "plugin", "single"),
            np.ones(len(times), dtype=bool),
            details["window_reason"],
        )
    _qualify_phases(rows, mapped, arguments, details, series, extra)
    return Estimate(
        parent_id=rows.id,
        membership=rows.membership,
        generation=generation,
        retained=len(mapped),
        times=times,
        coordinate=coordinate,
        time_unit=details["time_unit"],
        details=details,
        extra=extra,
        **series,
    )


def predict(rows: Run, *, model, reference: None) -> Prediction:
    if (
        reference is not None
        or not {"law", "times"} <= model.keys()
        or model.keys() - {"law", "times", "coordinate", "window"}
    ):
        raise ValueError("Specify a spectral law and grid without external calibration")
    generation = rows.plan.generation
    d, g = generation.dimension, generation.multiplicity
    times = _time_grid(model["times"])
    coordinate = model.get("coordinate", "raw")
    if coordinate not in ("raw", "ensemble"):
        raise ValueError(
            "Fitting each spectrum changes fluctuations. No prediction available"
        )
    window = window_spec(model.get("window"))
    law = model["law"]
    details = dict(window=window, coordinate=coordinate, model=law + "-v3a")
    extra = {}
    if law in ("uniform", "paired_uniform"):
        if generation.law != "Poisson" or (law == "paired_uniform" and g != 2):
            raise ValueError("Require matching independent uniform energy blocks")
        radius = generation.radius if coordinate == "raw" else d / 2
        if window is None:
            ordinary, connected = poisson_power(
                times, dimension=d, multiplicity=g, radius=radius
            )
            extra["deficit"] = (d // g - 1) * connected
        else:
            ordinary, connected = uniform_window(
                times, dimension=d, multiplicity=g, radius=radius, window=window
            )
        details["assumptions"] = (
            "Independent uniform blocks, one energy per symmetry block"
        )
    elif law == "bulk":
        ensemble = ensemble_for(generation)
        symmetry = ensemble.universality_class
        if symmetry not in ("GOE", "GUE", "GSE") or (
            coordinate == "raw" and generation.law != symmetry
        ):
            raise ValueError("Require a Wigner-Dyson comparison in its density domain")
        if window is None:
            parameters = dict(
                symmetry=symmetry,
                dimension=d,
                coordinate=coordinate,
                radius=generation.radius,
            )
            connected = bulk_connected(times, **parameters)
            ordinary, deficit = bulk_calibration(times, **parameters)
            details["assumptions"] = (
                "Bulk approximation at band center. Unreliable at short times"
            )
            details["outside_unit_interval"] = np.flatnonzero(
                (ordinary > 1) | (deficit < 0)
            ).tolist()
            details["log_singularity"] = np.flatnonzero(np.isnan(connected)).tolist()
        elif (
            coordinate == "ensemble"
            and window["kind"] == "gaussian"
            and window["center"] == 0
        ):
            ordinary = np.full_like(times, np.nan)
            connected = gaussian_bulk(
                times,
                dyson_index=ensemble.dyson_index,
                dimension=d,
                width=window["width"],
            )
            details["assumptions"] = (
                "Stationary Gaussian convolution at band center, connected only"
            )
        else:
            raise ValueError("No bulk comparison for this window and coordinate")
    else:
        raise ValueError("Unknown spectral law")
    details["argument_divisor"] = 1 if window is None else g
    return Prediction(
        parent_id=rows.id,
        membership=rows.membership,
        generation=generation,
        retained=int(rows.valid.sum()),
        times=times,
        ordinary=ordinary,
        connected=connected,
        coordinate=coordinate,
        time_unit="1/E" if coordinate == "raw" else "1/state",
        details=details,
        extra=extra,
    )


@dataclass(frozen=True)
class Histogram:
    edges: np.ndarray
    counts: np.ndarray
    density: np.ndarray
    se: np.ndarray
    underflow: np.ndarray
    overflow: np.ndarray
    details: dict

    def plot(self, axes):
        steps = axes.stairs(self.density, self.edges, label=self.details["quantity"])
        centers = (self.edges[:-1] + self.edges[1:]) / 2
        axes.errorbar(
            centers, self.density, yerr=self.se, fmt="none", color=steps.get_edgecolor()
        )
        axes.set_xlabel(self.details["units"])
        axes.set_ylabel(
            "Conditional density" if self.details["conditional"] else "Density"
        )
        if (
            self.details["quantity"] == "levels"
            and self.details["coordinate"] == "raw"
            and axes.get_autoscaley_on()
        ):
            axes.set_ylim(
                0,
                max(
                    3.25 / (np.pi * self.details["radius"]),
                    float(np.max(self.density, initial=0)),
                ),
            )
        return steps

    def export(self, path):
        _export_analysis(path, self)


@dataclass(frozen=True)
class Coefficients:
    values: np.ndarray
    mean: np.ndarray
    spread: np.ndarray
    se: np.ndarray
    grid: np.ndarray
    reference: np.ndarray
    mean_profile: np.ndarray
    details: dict

    def plot(self, axes):
        axes.set_xlabel("Energy")
        axes.set_ylabel("Density")
        return (
            axes.plot(self.grid, self.reference, label="Reference")[0],
            axes.plot(self.grid, self.mean_profile, label="Mean signed fit")[0],
        )

    def export(self, path):
        _export_analysis(path, self)


def _export_analysis(path, result):
    import json

    arrays = {k: v for k, v in vars(result).items() if k != "details"}
    np.savez(path, details=json.dumps(result.details, allow_nan=False), **arrays)


def coefficient_statistics(rows, *, degree, grid):
    density = _reference(rows.plan.generation, None if degree == 0 else degree).density
    grid = _time_grid(grid)
    values = np.array(
        [density.compute_variate_coeffs(row.energies) for row in rows.rows if row.valid]
    )
    if not len(values):
        raise ValueError("No complete rows")
    mean = values.mean(axis=0)
    spread = values.std(axis=0, ddof=1) if len(values) > 1 else np.full_like(mean, np.nan)
    details = dict(
        parent_id=rows.id,
        membership=rows.membership,
        degree=degree,
        units="E",
        excluded=[None if row.valid else row.reason for row in rows.rows],
    )
    return Coefficients(
        values,
        mean,
        spread,
        spread / np.sqrt(len(values)),
        grid,
        density.weight_pdf(grid),
        density.variate_pdf(grid, coeffs=mean),
        details,
    )


def histogram(
    rows,
    *,
    edges,
    quantity="levels",
    coordinate="raw",
    degree=None,
    coefficient=None,
    conditional=False,
    eligible=None,
):
    edges = np.array(edges, dtype=float, copy=True)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Require finite increasing edges")
    if quantity not in ("levels", "state_spacings", "distinct_gaps", "coefficient"):
        raise ValueError("Unknown spectral observation")
    mapped, details = _mapped(rows, coordinate, degree, eligible)
    g = rows.plan.generation.multiplicity
    units = "E" if coordinate == "raw" else "state"
    if quantity == "coefficient":
        if coordinate != "raw" or type(coefficient) is not int or coefficient < 0:
            raise ValueError("Select a coefficient from the complete raw spectrum")
        density = _reference(rows.plan.generation, coefficient or 1).density
        units = "1"
    if quantity in ("state_spacings", "distinct_gaps"):
        diagnostics = _block_diagnostics(
            mapped, g, np.array([0.0]), rows.plan.generation.precision
        )
        for item in diagnostics:
            if item["unresolved"]:
                index = item["position"]
                del mapped[index]
                details["excluded"][index] = "unresolved symmetry blocks"
                details["excluded_count"] += 1
        details["blocks"] = diagnostics
    if 64 * (len(mapped) + 1) * (len(edges) + 1) > psutil.virtual_memory().available:
        raise MemoryError("Histogram reduction exceeds available memory")
    counts = np.zeros((len(mapped), len(edges) + 1), dtype=np.int64)
    for i, levels in enumerate(mapped.values()):
        sample = levels
        if quantity == "coefficient":
            sample = density.compute_variate_coeffs(levels)[[coefficient]]
        if quantity in ("state_spacings", "distinct_gaps"):
            gaps = distinct_gaps(levels, multiplicity=g)
            sample = np.repeat(gaps / g, g) if quantity == "state_spacings" else gaps
        counts[i] = np.bincount(
            np.searchsorted(edges, sample, side="right"), minlength=len(edges) + 1
        )
    bins = counts[:, 1:-1]
    totals = (bins if conditional else counts).sum(axis=1)
    pooled = bins.sum(axis=0)
    widths = np.diff(edges)
    density_values = (
        pooled / (totals.sum() * widths) if totals.sum() else np.full_like(widths, np.nan)
    )
    se = np.full_like(widths, np.nan)
    if len(mapped) > 1 and (totals.sum() > totals).all():
        deletions = (pooled - bins) / ((totals.sum() - totals[:, None]) * widths)
        se = np.sqrt(len(mapped) - 1) * deletions.std(axis=0)
    details.update(
        parent_id=rows.id,
        membership=rows.membership,
        quantity=quantity,
        units=units,
        coefficient=coefficient,
        conditional=conditional,
        endpoints="[left,right)",
        multiplicity=g,
        radius=rows.plan.generation.radius,
        global_spacing=2 * rows.plan.generation.radius / rows.plan.dimension
        if coordinate == "raw"
        else 1.0,
    )
    return Histogram(
        edges, bins, density_values, se, counts[:, 0], counts[:, -1], details
    )
