import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .records import Estimate, Prediction, validate_result

QUANTITIES = ("ordinary", "connected")


def plot(estimate: Estimate, *, predictions: Iterable[Prediction], axes) -> tuple:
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
            or curve.retained != estimate.retained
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
        for i, quantity in enumerate(QUANTITIES):
            (line,) = axes.plot(
                curve.times[order],
                getattr(curve, quantity)[order],
                color=artists[i].lines[0].get_color(),
                label=f"Paired Poisson ({quantity})",
            )
            artists.append(line)

    axes.set_xlabel(f"Time [{estimate.time_unit}]")
    axes.set_ylabel(f"Spectral power [{estimate.unit}]")
    counts = f"Draws used {estimate.retained}/{estimate.attempted}"
    if estimate.failed:
        counts += f" ({estimate.failed} failed)"
    axes.legend(title=counts)
    return tuple(artists)


def export(
    result: Estimate | Prediction, *, selection: str, destination: str | Path
) -> None:
    if type(result) not in (Estimate, Prediction):
        raise TypeError("Expected a power estimate or prediction")
    if selection != "values_and_errors":
        raise ValueError("Select values_and_errors for a power summary")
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
        normalization=generation.dimension**2,
        hbar=1,
        coordinate=result.coordinate,
        energy_unit=generation.energy_unit,
        time_unit=result.time_unit,
        unit=result.unit,
        attempted=result.attempted,
        retained=result.retained,
        failed=result.failed,
    )
    columns = (*metadata, "time", "quantity", "value", "status", "se", "se_status")
    with Path(destination).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for quantity in QUANTITIES:
            status = result.status(quantity)
            se_status = result.se_status(quantity)
            values = getattr(result, quantity)
            errors = getattr(result, quantity + "_se") if se_status == "ok" else None
            for i, time in enumerate(result.times):
                writer.writerow(
                    dict(
                        **metadata,
                        time=time,
                        quantity=quantity,
                        value=values[i] if status == "ok" else None,
                        status=status,
                        se=errors[i] if errors is not None else None,
                        se_status=se_status,
                    )
                )
