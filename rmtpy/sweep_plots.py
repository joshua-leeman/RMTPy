import csv
import json
from pathlib import Path

import numpy as np

from .records import SweepResult, digest, validate_result


def draw_note(retained, attempted):
    low, high = int(retained.min()), int(retained.max())
    counts = str(low) if low == high else f"{low}–{high}"
    return f"{counts}/{attempted} draws"


def display(
    estimate,
    *,
    quantity=None,
    opening=0,
    index=0,
    component="real",
    scale=None,
    horizontal="multiplier",
    weak_only=False,
):
    if not isinstance(estimate, SweepResult) or estimate.kind not in (
        "correlations",
        "enhancement",
    ):
        raise ValueError("Expected an ordered sweep estimate")
    validate_result(estimate)
    details, values = estimate.details, estimate.values
    correlation = estimate.kind == "correlations"
    quantity = quantity or ("normal" if correlation else "F")
    complex_value = quantity in ("normal", "anomalous")
    components = details["pairs" if correlation else "directions"]
    allowed = (
        ("normal", "anomalous", "intensity", "gaussian", "residual")
        if correlation
        else ("F",)
    )
    if (
        quantity not in allowed
        or type(index) is not int
        or not 0 <= index < len(components)
        or type(opening) is not int
        or not 0 <= opening < (len(details["multipliers"]) if correlation else 1)
        or component not in (("real", "imag") if complex_value else ("real",))
        or type(weak_only) is not bool
        or weak_only
        and horizontal != "transmission"
        or horizontal not in ("multiplier", "transmission")
        or correlation
        and horizontal != "multiplier"
    ):
        raise ValueError("Select a measured opening, ordered channels, quantity and axes")
    channels = details["channels"]
    if scale is None:
        if complex_value:
            scale = -channels if component == "imag" else channels
        else:
            scale = channels**2 if correlation else 1
    if type(scale) not in (float, int) or not np.isfinite(scale) or scale == 0:
        raise ValueError("Expected a finite nonzero display factor")
    selection = (opening, slice(None), index) if correlation else (slice(None), index)
    labels = [details["labels"][i] for i in components[index]]
    pair = f"({labels[0]}, {labels[1]})"
    if correlation:
        pair += f"; ({labels[2]}, {labels[3]})"
        xlabel = {
            "width": r"Full gap $\varepsilon/\Gamma_{\rm pred}$",
            "spacing": r"Full gap $\varepsilon/d$",
            "energy": rf"Full gap $\varepsilon$ [{estimate.generation.energy_unit}]",
        }[details["gap_unit"]]
    else:
        xlabel = (
            "Mean transmission per channel"
            if horizontal == "transmission"
            else "Amplitude multiplier"
        )
    prefix = ("Re " if component == "real" else "Im ") if complex_value else ""
    ylabel = f"{scale:g} × " if scale != 1 else ""
    ylabel += f"{prefix}{quantity} {pair}"
    if correlation and details["reverse"]:
        ylabel += " · upper first"
    result = dict(
        factor=scale,
        xlabel=xlabel,
        ylabel=ylabel,
        retained=values["retained"][selection],
        selection=selection,
        component=component,
        channels=labels,
        unit=details["units"][quantity],
        quantity=quantity,
    )
    fields = [quantity]
    if quantity == "F":
        fields.append("plugin")
    elif quantity + "_plugin" in values:
        fields.append(quantity + "_plugin")
    for name in fields:
        raw = values[name][selection]
        if complex_value:
            key = (
                component + "_se" if name == "normal" else name + "_" + component + "_se"
            )
        else:
            key = "se" if quantity == "F" else name + "_se"
        x = estimate.times
        support = True
        if horizontal == "transmission":
            if "T_labels" not in values:
                raise ValueError(
                    "Measure every channel diagonal to plot mean transmission"
                )
            support = (values["T_labels"] == values["labels"][:, :, index]).all(axis=0)
            if weak_only:
                support &= _weak(estimate)
            coordinate = "mean_T_plugin" if name != quantity else "mean_T"
            x = values[coordinate]
            result[name + "_x_se"] = values[coordinate + "_se"]
            result[name + "_x_se_field"] = coordinate + "_se"
        raw_se = values[key][selection]
        y = scale * getattr(raw, component)
        result.update(
            {
                name: raw,
                name + "_se": raw_se,
                name + "_x": x,
                name + "_y": y,
                name + "_y_se": abs(scale) * raw_se,
                name + "_visible": np.isfinite(x) & np.isfinite(y) & support,
            }
        )
    result["fields"] = tuple(fields)
    return result


def export_display(result, destination, **settings):
    data = display(result, **settings)
    labels = result.values["labels"][(slice(None), *data["selection"])]
    enhancement = data["quantity"] == "F"
    error_fields = ("x_se_field", "y_uncertainty") if enhancement else ()
    with Path(destination).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "parent",
                "result",
                "field",
                "channels",
                "component",
                "point",
                "axis",
                "x",
                "x_se",
                "raw",
                "raw_component_se",
                "factor",
                "displayed",
                "displayed_se",
                "unit",
                "visible",
                "retained",
                "support",
                "settings",
                "parent_probe_counts",
                *error_fields,
            )
        )
        for field in data["fields"]:
            errors = ()
            if enhancement:
                errors = (
                    data.get(field + "_x_se_field", ""),
                    result.details["uncertainty"],
                )
            for i, x in enumerate(data[field + "_x"]):
                support = [
                    (key, int(label))
                    for key, label in zip(result.membership, labels[:, i], strict=True)
                    if label >= 0
                ]
                writer.writerow(
                    (
                        result.parent_id,
                        result.id,
                        field,
                        json.dumps(data["channels"]),
                        data["component"],
                        i,
                        data["xlabel"],
                        x,
                        data[field + "_x_se"][i] if field + "_x_se" in data else "",
                        data[field][i],
                        data[field + "_se"][i],
                        data["factor"],
                        data[field + "_y"][i],
                        data[field + "_y_se"][i],
                        data["unit"],
                        data[field + "_visible"][i],
                        data["retained"][i],
                        json.dumps(support),
                        json.dumps(settings, allow_nan=False),
                        json.dumps(result.details["probe_counts"], sort_keys=True),
                        *errors,
                    )
                )


def _weak(result):
    rms = np.hypot.reduce(result.details["effective"]) / np.sqrt(
        result.details["channels"]
    )
    return abs(result.times) * rms <= np.sqrt(result.generation.radius) * (1 + 1e-12)


def _references(
    estimate,
    predictions,
    opening,
    index,
    quantity,
    component,
    horizontal,
    scale,
    weak_only,
):
    correlation = estimate.kind == "correlations"
    key = "pairs" if correlation else "directions"
    measured = tuple(estimate.details[key][index])
    reverse = estimate.details["reverse"]
    if reverse:
        measured = measured[2:] + measured[:2]
    for prediction in predictions:
        validate_result(prediction)
        details = prediction.details
        if (
            not isinstance(prediction, SweepResult)
            or prediction.kind != estimate.kind + "_prediction"
            or prediction.parent_id != estimate.parent_id
            or prediction.generation != estimate.generation
            or prediction.membership != estimate.membership
            or quantity not in ("normal", "intensity", "F")
            or correlation
            and details["gap_unit"] != estimate.details["gap_unit"]
        ):
            raise ValueError("Select a comparison for this parent, quantity and gap unit")
        pairs = list(map(tuple, details[key]))
        if measured not in pairs:
            raise ValueError("Ordered channels absent from the prediction")
        slot = pairs.index(measured)
        values = prediction.values
        label = f"{details['branch']} · {details['law'].replace('_', ' ')}"
        x = prediction.times
        if correlation:
            if tuple(details["multipliers"]) != tuple(estimate.details["multipliers"]):
                raise ValueError("Prediction has different openings")
            selection = (opening, slice(None), slot)
            curve = values["normal"][selection]
            if reverse:
                curve = curve.conj()
            if quantity == "intensity":
                y = abs(curve) ** 2
                label += " · zero-mean circular Gaussian"
            else:
                y = getattr(curve, component)
        else:
            selection = (slice(None), slot)
            y = values["F"][selection]
            if horizontal == "transmission":
                x = np.mean(values["T"], axis=1)
            if details["branch"] == "bulk":
                label += f" approximation, β = {details['dyson_index']}"
                if details["dyson_index"] == 4:
                    label += " (provisional)"
        valid = values["valid"][selection] & np.isfinite(x) & np.isfinite(y)
        if weak_only:
            valid &= _weak(prediction)
        if not valid.all():
            label += f" ({(~valid).sum()} unavailable)"
        order = np.argsort(prediction.times, kind="stable")
        yield label, x[order], np.where(valid, scale * y, np.nan)[order]


def _measurement(ax, data, field, show, plugin):
    x, y = data[field + "_x"], data[field + "_y"]
    visible = data[field + "_visible"]
    label = "Plug-in" if plugin else "Corrected"
    if data["quantity"] == "F" and not plugin:
        label += " (approx.)"
    if not visible.all():
        label += f" ({(~visible).sum()} unavailable)"
    errors = {}
    if show:
        for axis in ("x", "y"):
            se = data.get(field + "_" + axis + "_se")
            if se is None:
                continue
            ok = np.isfinite(se) & (se >= 0)
            if (ok & visible).any():
                errors[axis + "err"] = np.where(ok, se, np.nan)[visible]
            if (~ok & visible).any():
                label += f" ({(~ok & visible).sum()} without {axis} SE)"
        if data["quantity"] == "F":
            if "xerr" in errors:
                label += " · x ± SE"
            if "yerr" in errors:
                label += " · y ± shared SE (approx.)"
        elif errors:
            label += " ± SE"
    color = "#ab4e1a" if plugin else "black"
    artist = ax.errorbar(
        x[visible],
        y[visible],
        **errors,
        fmt="s" if plugin else "o",
        color=color,
        markerfacecolor="none" if plugin else color,
        markersize=4 if plugin else 3,
        label=label,
        zorder=3 if plugin else 4,
    )
    if "yerr" in errors and data["quantity"] != "F":
        order = np.argsort(x, kind="stable")
        se = data[field + "_y_se"]
        band = np.where(visible & (se >= 0) & np.isfinite(se), se, np.nan)
        ax.fill_between(
            x[order], (y - band)[order], (y + band)[order], color=color, alpha=0.09
        )
    return artist


def plot(
    estimate,
    *,
    axes,
    predictions,
    quantity=None,
    opening=0,
    index=0,
    component="real",
    scale=None,
    horizontal="multiplier",
    weak_only=False,
    show_uncertainty=True,
    xlim=None,
    ylim=None,
):
    from .families.transmission import probe_note

    panels = np.atleast_1d(axes).ravel()
    quantity = quantity or ("normal" if estimate.kind == "correlations" else "F")
    if len(panels) != 1 and (
        len(panels) != 2 or quantity not in ("normal", "anomalous") or scale is not None
    ):
        raise ValueError(
            "Use one panel or a real and imaginary pair with default factors"
        )
    parts = (component,) if len(panels) == 1 else ("real", "imag")
    predictions = tuple(predictions)
    artists = []
    for ax, part in zip(panels, parts, strict=True):
        data = display(
            estimate,
            quantity=quantity,
            opening=opening,
            index=index,
            component=part,
            scale=scale,
            horizontal=horizontal,
            weak_only=weak_only,
        )
        curves = list(
            _references(
                estimate,
                predictions,
                opening,
                index,
                quantity,
                part,
                horizontal,
                data["factor"],
                weak_only,
            )
        )
        handles = [
            _measurement(ax, data, name, show_uncertainty, i > 0)
            for i, name in enumerate(data["fields"])
        ]
        for label, x, y in curves:
            marker = "x" if np.isfinite(y).sum() <= 1 else None
            handles.extend(ax.plot(x, y, label=label, marker=marker))
        if quantity == "residual":
            handles.append(
                ax.axhline(0, color="#0072B2", linestyle="--", label="Gaussian reference")
            )
        ax.set_ylabel(data["ylabel"])
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        else:
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, 0), max(hi, 0))
        ax.legend(handles=handles)
        artists.extend(handles)
    details = estimate.details
    title = "Connected elastic enhancement" + (" · weak branch" if weak_only else "")
    if estimate.kind == "correlations":
        title = f"Ordered correlation · m = {details['multipliers'][opening]:g}"
    panels[0].set_title(
        f"{title} · E = {details['center']:g} {estimate.generation.energy_unit}"
        + " · "
        + draw_note(data["retained"], estimate.attempted)
        + probe_note(details)
    )
    panels[-1].set_xlabel(data["xlabel"])
    return tuple(artists)


def plot_saved(store, estimate_id, prediction_ids, *, show_uncertainty):
    import matplotlib.pyplot as plt

    from . import api

    store = Path(store)
    prediction_ids = tuple(prediction_ids)
    version = digest((prediction_ids, show_uncertainty))
    estimate = api.load(estimate_id, store=store)
    curves = [api.load(key, store=store) for key in prediction_ids]
    views = []
    if estimate.kind == "correlations":
        for opening, _ in enumerate(estimate.details["multipliers"]):
            for i, (a, b, c, f) in enumerate(estimate.details["pairs"]):
                for quantity in ("normal", "intensity", "residual"):
                    if quantity != "normal" and (a == b or (a, b) != (c, f)):
                        continue
                    views.append(
                        (
                            f"{opening}-{i}-{quantity}",
                            dict(quantity=quantity, opening=opening, index=i),
                        )
                    )
    elif estimate.kind == "enhancement":
        for i, _ in enumerate(estimate.details["directions"]):
            for horizontal in ("multiplier", "transmission"):
                views.append((f"{i}-{horizontal}", dict(horizontal=horizontal, index=i)))
    else:
        raise ValueError("Select a saved sweep estimate")
    for name, options in views:
        panels = 2 if options.get("quantity") == "normal" else 1
        fig, axes = plt.subplots(panels, layout="constrained", figsize=(8, 4 * panels))
        try:
            api.plot(
                estimate,
                predictions=() if options.get("quantity") == "residual" else curves,
                axes=axes,
                show_uncertainty=show_uncertainty,
                **options,
            )
            fig.savefig(store / f"{estimate_id}-{version}-{name}_plot.png")
        finally:
            plt.close(fig)
