import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .records import Estimate, Prediction, StateResult, validate_result

QUANTITIES = ("ordinary", "connected")


def plot(
    estimate: Estimate | StateResult,
    *,
    predictions: Iterable[Prediction | StateResult],
    axes,
    quantity=None,
) -> tuple:
    if isinstance(estimate, StateResult):
        return _plot_states(estimate, tuple(predictions), axes, quantity or "survival")
    if quantity is not None:
        raise ValueError("A power plot displays ordinary and connected power together")
    predictions = tuple(predictions)
    if type(estimate) is not Estimate:
        raise TypeError("Expected an estimate of ordinary and connected power")
    validate_result(estimate)
    for curve in predictions:
        if type(curve) is not Prediction:
            raise TypeError("Expected a prediction of ordinary and connected power")
        validate_result(curve)
        if (
            curve.parent_id != estimate.parent_id
            or curve.generation != estimate.generation
            or curve.membership != estimate.membership
            or curve.coordinate != estimate.coordinate
            or curve.details.get("window") != estimate.details.get("window")
            or curve.retained != estimate.attempted - estimate.failed
            or not np.array_equal(curve.times, estimate.times)
        ):
            raise ValueError("Power comparisons require the same run, draws and times")

    artists = []
    for quantity in QUANTITIES:
        values = getattr(estimate, quantity)
        errors = getattr(estimate, quantity + "_se")
        available = np.isfinite(values)
        label = quantity.capitalize()
        if estimate.status(quantity) != "ok":
            label += " (unavailable)"
        elif estimate.se_status(quantity) != "ok":
            label += " (SE unavailable)"
        else:
            label += " ± SE"
        points = axes.errorbar(
            estimate.times[available],
            values[available],
            yerr=errors[available] if estimate.se_status(quantity) == "ok" else None,
            fmt="o",
            label=label,
        )
        artists.append(points)

    order = slice(None)
    if predictions and np.any(estimate.times[1:] < estimate.times[:-1]):
        order = np.argsort(estimate.times, kind="stable")
    for curve in predictions:
        model = (
            "Band-center bulk approximation"
            if curve.method == "bulk-v3"
            else curve.method
        )
        for i, quantity in enumerate(QUANTITIES):
            values = getattr(curve, quantity).copy()
            if quantity == "ordinary":
                values[curve.details.get("outside_unit_interval", [])] = np.nan
            missing = np.count_nonzero(~np.isfinite(values))
            (line,) = axes.plot(
                curve.times[order],
                values[order],
                color=artists[i].lines[0].get_color(),
                label=f"{model} ({quantity})"
                + (f" · {missing} unavailable" if missing else ""),
            )
            artists.append(line)
    if "single" in estimate.extra:
        position = estimate.details["single"]
        (points,) = axes.plot(
            estimate.times,
            estimate.extra["single"],
            ".",
            label=f"Ordinary · row {position}",
        )
        artists.append(points)

    label = "Physical time" if estimate.coordinate == "raw" else "Conjugate time"
    axes.set_xlabel(f"{label} [{estimate.time_unit}]")
    axes.set_ylabel(f"Spectral power [{estimate.unit}]")
    counts = f"Draws used {estimate.retained}/{estimate.attempted}"
    if estimate.failed:
        counts += f" ({estimate.failed} failed)"
    if estimate.excluded:
        counts += f" ({estimate.excluded} excluded)"
    axes.legend(title=counts)
    return tuple(artists)


def export(
    result: Estimate | Prediction | StateResult,
    *,
    selection: str,
    destination: str | Path,
) -> None:
    if type(result) not in (Estimate, Prediction, StateResult):
        raise TypeError("Expected a power estimate or prediction")
    if selection != "values_and_errors" and not (
        selection == "all_series" and type(result) is Estimate
    ):
        raise ValueError("Select values_and_errors or all_series for a power estimate")
    validate_result(result)
    generation = result.generation
    metadata = dict(
        table="summary",
        selection=selection,
        id=result.id if result.id is not None else "unsaved",
        parent_id=result.parent_id,
        reference_ids=json.dumps(result.reference_ids),
        method=result.method,
        uncertainty=result.uncertainty,
        law=generation.law,
        frame=generation.frame,
        dimension=generation.dimension,
        multiplicity=generation.multiplicity,
        radius=generation.radius,
        normalization=result.details.get("normalization", generation.dimension**2),
        window=json.dumps(result.details.get("window")),
        argument_divisor=result.details.get("argument_divisor", 1),
        single_position=result.details.get("single"),
        assumptions=result.details.get("assumptions"),
        excluded=result.excluded,
        initial=result.details.get("initial"),
        basis_name=generation.basis,
        sector=generation.sector,
        calibration=result.details.get("law"),
        overlap=result.details.get("overlap"),
        hbar=1,
        coordinate=result.coordinate,
        energy_unit=generation.energy_unit,
        time_unit=result.time_unit,
        unit=result.unit,
        attempted=result.attempted,
        retained=result.retained,
        failed=result.failed,
    )
    columns = (
        *metadata,
        "time",
        "basis",
        "quantity",
        "value",
        "status",
        "spread",
        "se",
        "se_status",
    )
    with Path(destination).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        if isinstance(result, StateResult):
            names = sorted(k for k in result.values if not k.endswith(("_se", "_spread")))
        elif selection == "all_series":
            names = (*QUANTITIES, "plugin") + (
                ("single",) if "single" in result.extra else ()
            )
        else:
            names = QUANTITIES
        payload = result.payload
        for name in names:
            values = payload[name]
            errors = payload.get(name + "_se")
            spread = payload.get(name + "_spread")
            for index in np.ndindex(values.shape):
                value = values[index]
                i = index[-1]
                status = "ok"
                error = None if errors is None else errors[index]
                se_status = "not_applicable" if errors is None else "ok"
                if isinstance(result, StateResult):
                    if np.isinf(value):
                        status = "divergent"
                    if np.isnan(value):
                        status = "unavailable"
                        if name.startswith("kl") and i in result.details.get(
                            "unresolved_kl", []
                        ):
                            status = "unresolved_leakage"
                    if error is not None and not np.isfinite(error):
                        se_status = "unavailable"
                elif name in ("single", "plugin"):
                    if not np.isfinite(value):
                        status = "unavailable"
                else:
                    status = result.status(name)
                    se_status = result.se_status(name)
                    if status == "ok" and not np.isfinite(value):
                        status = "unsupported"
                    if name == "ordinary" and i in result.details.get(
                        "outside_unit_interval", []
                    ):
                        status = "outside_unit_interval"
                    if se_status == "ok" and not np.isfinite(error):
                        se_status = "unavailable"
                writer.writerow(
                    dict(
                        **metadata,
                        time=result.times[i],
                        basis=index[0] if values.ndim == 2 else None,
                        quantity=name,
                        value=value if not np.isnan(value) else None,
                        status=status,
                        spread=spread[index]
                        if spread is not None and np.isfinite(spread[index])
                        else None,
                        se=error if se_status == "ok" else None,
                        se_status=se_status,
                    )
                )


def _plot_states(estimate, predictions, axes, quantity):
    validate_result(estimate)
    if estimate.kind != "estimate":
        raise ValueError("Start with an empirical state estimate")
    for curve in predictions:
        if not isinstance(curve, StateResult) or curve.kind != "prediction":
            raise ValueError("Expected a population comparison")
        validate_result(curve)
        if (
            curve.parent_id != estimate.parent_id
            or curve.membership != estimate.membership
            or curve.generation != estimate.generation
            or curve.retained != estimate.retained
            or curve.details["initial"] != estimate.details["initial"]
            or not np.array_equal(curve.times, estimate.times)
        ):
            raise ValueError("Require the same physical run, preparation and grid")
    series = []
    if quantity in estimate.values:
        series.append((estimate, quantity, "observed"))
    key = {"populations": "prediction", "survival": "predicted_survival"}.get(
        quantity, quantity
    )
    if key != quantity or not series:
        for curve in predictions:
            if key not in curve.values:
                raise ValueError(f"Missing predicted quantity {key}")
            label = curve.details["law"]
            if curve.details["overlap"]:
                label += " (" + curve.details["overlap"] + ")"
            series.append((curve, key, label))
    if not series:
        raise ValueError(f"Quantity {quantity} unavailable for this selection")
    artists = []
    for result, key, label in series:
        y = result.values[key]
        se = result.values.get(key + "_se", np.full_like(y, np.nan))
        for j, (levels, errors) in enumerate(
            zip(np.atleast_2d(y), np.atleast_2d(se), strict=True)
        ):
            keep = np.isfinite(levels)
            visible = errors[keep]
            title = label + (f" [{j}]" if y.ndim == 2 else "")
            if not keep.all():
                title += f" ({int((~keep).sum())} unavailable)"
            if not np.isfinite(visible).all():
                title += " (SE incomplete)"
            artists.append(
                axes.errorbar(
                    result.times[keep],
                    levels[keep],
                    yerr=visible if np.isfinite(visible).any() else None,
                    fmt="o" if result.kind == "estimate" else "x",
                    label=title,
                )
            )
    if axes.get_autoscaley_on() and quantity in (
        "hs",
        "kl",
        "hs_excess",
        "kl_excess",
        "distance",
        "survival",
        "populations",
    ):
        from ._plotting import _set_tick_aligned_ylim

        _set_tick_aligned_ylim(axes, nonnegative=True)
    axes.set_xlabel("Physical time [1/E]")
    axes.set_ylabel(quantity.replace("_", " ").capitalize() + " [1]")
    axes.legend(
        title=f"Seed {estimate.details['initial']} · draws {estimate.retained}/{estimate.attempted}"
    )
    return tuple(artists)
