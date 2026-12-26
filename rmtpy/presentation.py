import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .records import (
    DelayResult,
    Estimate,
    Prediction,
    ResonanceResult,
    StateResult,
    SweepResult,
    TransmissionResult,
    WidthResult,
    validate_result,
)

QUANTITIES = ("ordinary", "connected")


def _mark_unavailable(axes, times, missing):
    affected = {}
    for statuses in missing:
        for reason in np.unique(statuses):
            if reason not in ("ok", "diagnostic_only"):
                affected.setdefault(reason, np.zeros(len(times), dtype=bool))
                affected[reason] |= statuses == reason
    for i, (reason, mask) in enumerate(affected.items()):
        axes.plot(
            times[mask],
            np.full_like(times[mask], 0.045),
            "v",
            transform=axes.get_xaxis_transform(),
            color=("firebrick", "darkviolet", "saddlebrown", "teal")[i % 4],
            scaley=False,
            label=reason.replace("_", " "),
        )


def plot(
    estimate: Estimate
    | StateResult
    | WidthResult
    | ResonanceResult
    | DelayResult
    | TransmissionResult
    | SweepResult,
    *,
    predictions: Iterable[
        Prediction
        | StateResult
        | WidthResult
        | ResonanceResult
        | DelayResult
        | TransmissionResult
        | SweepResult
    ],
    axes,
    quantity=None,
    **settings,
) -> tuple:
    if isinstance(estimate, DelayResult):
        from . import delay_plots

        comparisons = tuple(predictions)
        if quantity is not None or len(comparisons) > 1 or estimate.kind != "delays":
            raise ValueError(
                "Select a numerical delay view and at most one saved prediction"
            )
        return delay_plots.plot(
            estimate,
            axes=axes,
            prediction=comparisons[0] if comparisons else None,
            **settings,
        )
    if isinstance(estimate, SweepResult):
        from . import sweep_plots

        return sweep_plots.plot(
            estimate, axes=axes, predictions=predictions, quantity=quantity, **settings
        )
    if isinstance(estimate, TransmissionResult):
        from . import transmission_plots

        return transmission_plots.plot(
            estimate, axes=axes, predictions=predictions, quantity=quantity, **settings
        )
    if settings:
        raise ValueError("Unsupported plotting options")
    if isinstance(estimate, ResonanceResult):
        from . import pole_plots

        return pole_plots.plot(estimate, tuple(predictions), axes, quantity)
    if isinstance(estimate, WidthResult):
        return _plot_widths(estimate, tuple(predictions), axes, quantity)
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
    missing = []
    for quantity in QUANTITIES:
        values = getattr(estimate, quantity)
        errors = getattr(estimate, quantity + "_se")
        available = np.isfinite(values)
        label = quantity.capitalize()
        if not available.all():
            label += f" ({int((~available).sum())} unavailable)"
        if available.any() and not np.isfinite(errors[available]).all():
            label += " (SE unavailable)"
        elif available.any():
            label += " ± SE"
        points = axes.errorbar(
            estimate.times[available],
            values[available],
            yerr=errors[available] if np.isfinite(errors[available]).any() else None,
            fmt="o",
            label=label,
        )
        artists.append(points)
        if not available.all():
            missing.append(estimate.point_status(quantity))

    order = slice(None)
    if predictions and np.any(estimate.times[1:] < estimate.times[:-1]):
        order = np.argsort(estimate.times, kind="stable")
    for curve in predictions:
        model = (
            "Band-center bulk approximation"
            if curve.method == "bulk-v3a"
            else curve.method
        )
        for i, quantity in enumerate(QUANTITIES):
            values = getattr(curve, quantity).copy()
            if quantity == "ordinary":
                values[curve.details.get("outside_unit_interval", [])] = np.nan
            count = np.count_nonzero(~np.isfinite(values))
            (line,) = axes.plot(
                curve.times[order],
                values[order],
                color=artists[i].lines[0].get_color(),
                label=f"{model} ({quantity})"
                + (f" · {count} unavailable" if count else ""),
            )
            artists.append(line)
            if count:
                missing.append(curve.point_status(quantity))
    if "single" in estimate.extra:
        position = estimate.details["single"]
        single = estimate.extra["single"]
        count = np.count_nonzero(~np.isfinite(single))
        (points,) = axes.plot(
            estimate.times,
            single,
            ".",
            label=f"Ordinary · row {position}"
            + (f" · {count} unavailable" if count else ""),
        )
        artists.append(points)
        if count:
            missing.append(estimate.point_status("single"))

    _mark_unavailable(axes, estimate.times, missing)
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
    result: Estimate
    | Prediction
    | StateResult
    | WidthResult
    | ResonanceResult
    | DelayResult
    | TransmissionResult
    | SweepResult,
    *,
    selection: str,
    destination: str | Path,
    **settings,
) -> None:
    if isinstance(result, SweepResult) and selection == "display":
        from .sweep_plots import export_display

        return export_display(result, destination, **settings)
    if settings:
        raise ValueError("Extra options apply only to display export")
    if isinstance(
        result, DelayResult | ResonanceResult | TransmissionResult | SweepResult
    ):
        from . import pole_plots

        return pole_plots.export(result, selection, destination)
    if isinstance(result, WidthResult):
        return _export_widths(result, selection, destination)
    if type(result) not in (Estimate, Prediction, StateResult):
        raise TypeError("Expected a power estimate or prediction")
    if selection != "values_and_errors" and not (
        selection == "all_series" and isinstance(result, Estimate | Prediction)
    ):
        raise ValueError("Select values_and_errors or all_series for a power result")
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
        "role",
        "value",
        "status",
        "spread",
        "se",
        "se_status",
    )
    with Path(destination).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        payload = result.payload
        names = QUANTITIES
        if isinstance(result, StateResult) or selection == "all_series":
            names = sorted(
                name
                for name in payload
                if name != "times" and not name.endswith(("_se", "_spread"))
            )
        for name in names:
            values = payload[name]
            errors = payload.get(name + "_se")
            spread = payload.get(name + "_spread")
            diagnostic = name in result.details.get("diagnostics", ())
            statuses = result.point_status(name)
            se_statuses = (
                result.point_status(name + "_se") if errors is not None else None
            )
            for index in np.ndindex(values.shape):
                value = values[index]
                i = index[-1]
                status = statuses[index]
                error = None if errors is None else errors[index]
                se_status = (
                    "not_applicable" if se_statuses is None else se_statuses[index]
                )
                writer.writerow(
                    dict(
                        **metadata,
                        time=result.times[i],
                        basis=index[0] if values.ndim == 2 else None,
                        quantity=name,
                        role="diagnostic" if diagnostic else "physical",
                        value=value if not np.isnan(value) else None,
                        status=status,
                        spread=spread[index]
                        if spread is not None and np.isfinite(spread[index])
                        else None,
                        se=error if se_status in ("ok", "diagnostic_only") else None,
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
    missing = []
    for result, key, label in series:
        y = result.values[key]
        se = result.values.get(key + "_se", np.full_like(y, np.nan))
        statuses = np.atleast_2d(result.point_status(key))
        if key.removesuffix("_se") in result.details.get("diagnostics", ()):
            label += " (raw diagnostic)"
        for j, (levels, errors) in enumerate(
            zip(np.atleast_2d(y), np.atleast_2d(se), strict=True)
        ):
            keep = np.isfinite(levels) & (statuses[j] != "outside_unit_interval")
            visible = errors[keep]
            title = label + (f" [{j}]" if y.ndim == 2 else "")
            if not keep.all():
                title += f" ({int((~keep).sum())} unavailable)"
            if key + "_se" in result.values and not np.isfinite(visible).all():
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
            if not keep.all():
                missing.append(statuses[j])
    _mark_unavailable(axes, estimate.times, missing)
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
    name = quantity.replace("_", " ").capitalize().replace("Kl", "KL").replace("Hs", "HS")
    axes.set_ylabel(name + " [1]")
    axes.legend(
        title=f"Seed {estimate.details['initial']} · draws {estimate.retained}/{estimate.attempted}"
    )
    return tuple(artists)


def _width_decade(value, position):
    if value <= 0:
        return ""
    exponent = round(np.log10(value))
    return rf"$10^{{{exponent:+d}}}$" if exponent else "$10^{0}$"


def _plot_widths(estimate, predictions, axes, quantity):
    validate_result(estimate)
    if estimate.kind != "estimate" or quantity not in (None, "density", "log_density"):
        raise ValueError("Expected a width density estimate")
    edges = estimate.edges
    details = estimate.details
    for curve in predictions:
        validate_result(curve)
        if (
            not isinstance(curve, WidthResult)
            or curve.kind != "prediction"
            or curve.parent_id != estimate.parent_id
            or curve.membership != estimate.membership
            or curve.retained != estimate.retained
            or not np.array_equal(curve.edges, edges)
            or any(
                curve.details[key] != details[key]
                for key in ("selection", "scale", "divisor")
            )
        ):
            raise ValueError(
                "Width comparisons require matching contacts, draws, scales and edges"
            )
    if quantity == "log_density":
        if edges[0] <= 0:
            raise ValueError("Logarithmic width display requires positive edges")
        axes.set_xscale("log")
        axes.set_yscale("log")
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_formatter(_width_decade)
    selection = details["selection"]
    channel, state = selection["channel"], selection["state"]
    index = str(state) if channel == "total" else f"{state},{channel}"
    symbol = rf"\Gamma_{{{index}}}"
    label = "all channels" if channel == "total" else f"channel {selection['label']}"
    title = f"{estimate.generation.law} ${symbol}$ PDF, {label}, m={selection['multiplier']:g}"
    axes.set_title(title)
    if details["scale"] == "mean":
        axes.set_xlabel(rf"${symbol}/\overline{{{symbol}}}$")
        axes.set_ylabel(rf"$\overline{{{symbol}}}\,\widehat{{f}}_{{{symbol}}}$")
    elif estimate.unit == "E":
        axes.set_xlabel(rf"${symbol}$ [E]")
        axes.set_ylabel("Density [1/E]")
    else:
        axes.set_xlabel(rf"${symbol}$ / ({details['divisor']:g} E)")
        axes.set_ylabel("Density")
    label = (
        f"MC, {details['binned']}/{estimate.retained} visible, {estimate.failed} failed"
    )
    if details["reason"] != "ok":
        label = details["reason"].replace("_", " ")
    heights = estimate.values["density"]
    errors = estimate.values["density_se"]
    show = np.isfinite(errors).all()
    bars = axes.bar(
        edges[:-1],
        heights,
        width=np.diff(edges),
        align="edge",
        edgecolor="white",
        alpha=0.55,
        yerr=errors if show else None,
        label=label + (", ± SE" if show else ""),
    )
    artists = [bars]
    for curve in predictions:
        reason = curve.details["theory"]["reason"]
        name = (
            "Porter-Thomas benchmark"
            if curve.method == "porter_thomas"
            else "Finite frame"
        )
        if reason != "ok":
            name += " unavailable, " + reason.replace("_", " ")
        artists.append(axes.stairs(curve.values["density"], edges, label=name))
    axes.legend()
    return tuple(artists)


def _export_widths(result, selection, destination):
    if selection != "values_and_errors":
        raise ValueError("Select values_and_errors for a width result")
    validate_result(result)
    details = result.details
    metadata = dict(
        id=result.id or "unsaved",
        parent_id=result.parent_id,
        method=result.method,
        law=result.generation.law,
        attempted=result.attempted,
        valid=result.retained,
        failed=result.failed,
        axis_unit=result.unit,
        density_unit="1/E" if result.unit == "E" else "1",
        mean_unit="E",
        uncertainty=result.uncertainty,
        **details["selection"],
    )
    for key, value in details.items():
        if key != "selection":
            metadata[key] = (
                json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
            )
    statuses = {name: result.point_status(name) for name in result.values}
    with Path(destination).open("w", newline="", encoding="utf-8") as stream:
        for i, left in enumerate(result.edges[:-1]):
            row = dict(metadata, left=left, right=result.edges[i + 1])
            for name, values in sorted(result.values.items()):
                position = 0 if len(values) == 1 else i
                value = values[position]
                row[name] = "" if np.isnan(value) else value
                row[name + "_status"] = statuses[name][position]
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
