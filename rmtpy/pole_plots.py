import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

from .records import ResonanceResult, validate_result


def _series(ax, x, y, se, label, **style):
    order = np.argsort(x, kind="stable")
    (line,) = ax.plot(x[order], y[order], label=label, **style)
    if se is not None and np.isfinite(se).any():
        ax.fill_between(
            x[order], (y - se)[order], (y + se)[order], color=line.get_color(), alpha=0.14
        )
    return line


def _powers(ax, estimate, quantity):
    series = ("ordinary", "connected", "plugin") if quantity is None else (quantity,)
    artists = []
    for name in series:
        if name not in estimate.values or name.endswith(("_se", "_spread")):
            raise ValueError("Choose a saved power or contrast")
        values = estimate.values[name]
        errors = estimate.values.get(name + "_se")
        for idx in np.ndindex(values.shape[:-1]):
            i = idx[0]
            m = estimate.details["multipliers"][i]
            mode = (
                estimate.details["modes"][idx[1]]
                if len(idx) > 1
                else "poles minus centers"
            )
            label = f"{i} (m={m:g}) {mode} {name.replace('_', ' ')}"
            if np.isnan(values[idx]).all():
                label += " · " + str(estimate.point_status(name)[idx][0]).replace(
                    "_", " "
                )
            artists.append(
                _series(
                    ax,
                    estimate.times,
                    values[idx],
                    None if errors is None else errors[idx],
                    label,
                    linestyle={"ordinary": "-", "connected": "--", "plugin": ":"}.get(
                        name, "-"
                    ),
                )
            )
    ax.set(
        xlabel=f"Time [{estimate.time_unit}]",
        ylabel="Power",
        title=f"Resonance form factors · {estimate.coordinate}",
    )
    return artists


def _overlay(estimate, prediction, ax, quantity):
    validate_result(prediction)
    if (
        not isinstance(prediction, ResonanceResult)
        or prediction.kind != "resonance_prediction"
        or prediction.parent_id != estimate.parent_id
        or prediction.details["opening"] != estimate.details.get("opening")
    ):
        raise ValueError("Different resonance source or opening")
    values = prediction.values
    x = prediction.times
    radius = estimate.generation.radius
    if prediction.method == "weisskopf" and estimate.method == "complex_histogram":
        return [
            _series(
                ax,
                x / radius,
                np.where(values[name] > 0, values[name], np.nan),
                None,
                f"{label} ({prediction.details['backend']})",
                color=color,
                linestyle=style,
            )
            for name, label, color, style in (
                ("weisskopf", "Weisskopf theory", "Lime", "-"),
                ("moldauer", "Moldauer–Simonius", "White", "--"),
            )
        ]
    if (
        prediction.method == "transmission_overlay"
        and estimate.method == "complex_histogram"
    ):
        valid = values["measured"] > 0
        return [
            ax.errorbar(
                x[valid] / radius,
                values["measured"][valid],
                yerr=values["measured_se"][valid]
                if prediction.details["realizations"] > 1 and quantity != "points"
                else None,
                fmt="o",
                color="White",
                markeredgecolor="Black",
                markersize=3,
                label="Weisskopf estimate (Monte Carlo)",
            )
        ]
    if prediction.method == "pole_width_benchmarks" and estimate.details.get(
        "reference_id"
    ):
        return [
            _series(ax, x, values[name], None, label)
            for name, label in (
                ("weak", "Porter–Thomas benchmark"),
                ("ideal", "Perfect coupling benchmark"),
            )
        ]
    if (
        prediction.method == "delay_references"
        and estimate.method == "delay_correlation"
        and prediction.details["center"] == estimate.details["center"]
    ):
        return [
            _series(ax, x, values[name], None, label)
            for name, label in (
                ("universal_1", "VWZ"),
                ("universal_2", "GUE"),
                ("ericson_1", "Ericson β=1"),
                ("ericson_2", "Ericson β=2"),
            )
        ]
    raise ValueError("Comparison is incompatible with this observable")


def plot(estimate, predictions, ax, quantity):
    from .presentation import _width_decade

    validate_result(estimate)
    a = estimate.values
    x = estimate.times
    info = estimate.details
    if (
        quantity is not None
        and estimate.method != "open_powers"
        and not (estimate.method == "complex_histogram" and quantity == "points")
    ):
        raise ValueError("Select a quantity on an open power estimate")
    if estimate.method == "open_powers":
        artists = _powers(ax, estimate, quantity)
    elif estimate.method == "resonance_histogram":
        edges = a["edges"]
        artists = [
            ax.bar(
                edges[:-1],
                a["density"],
                width=np.diff(edges),
                align="edge",
                alpha=0.6,
                label=f"{info['included']}/{info['eligible']} in range",
            )
        ]
        artists.append(
            ax.errorbar(
                x,
                a["density"],
                yerr=a["density_se"],
                fmt="none",
                color="black",
                label="Draw SE",
            )
        )
        observable = info["observable"].capitalize()
        if info.get("reference_id"):
            observable = "Width / local Weisskopf scale"
        if info.get("zero_width_count"):
            ax.text(
                0.98,
                0.95,
                f"Zero widths {info['zero_width_count']}",
                transform=ax.transAxes,
                ha="right",
                va="top",
            )
        ax.set(
            xlabel=f"{observable} [{estimate.time_unit}]",
            ylabel=f"Density [{estimate.unit}]",
            title=f"Resonances · {estimate.coordinate}",
        )
    elif estimate.method == "complex_histogram":
        artists = [
            ax.pcolormesh(
                a["edges"], a["width_edges"], a["conditional_mass"].T, cmap="magma"
            )
        ]
        artists.append(
            _series(
                ax,
                x,
                a["conditional_mean"],
                a["conditional_mean_se"],
                "Conditional mean width",
                color="Cyan",
            )
        )
        ax.set(
            yscale="log",
            xlabel="$E / E_0$",
            ylabel=r"$\Gamma / d(E)$",
            title="Resonance poles · conditional bin mass",
            facecolor="black",
        )
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(FuncFormatter(_width_decade))
    elif estimate.method in ("visible_delay", "delay_correlation"):
        trace = estimate.method == "visible_delay"
        name = "delay" if trace else "correlation"
        artists = [
            ax.errorbar(
                x,
                a[name],
                yerr=a[name + "_se"],
                fmt="o",
                markersize=3,
                label="Monte Carlo ± SE",
            )
        ]
        if trace and "density_reference" in a:
            artists.append(
                _series(ax, x, a["density_reference"], None, "Closed density comparison")
            )
        ax.set(
            xlabel="Energy [E]" if trace else r"$\varepsilon/d$",
            ylabel="Tr Q / channels [1/E]" if trace else "Normalized covariance",
            title="Wigner delay" if trace else "Wigner delay correlation",
        )
    else:
        raise ValueError("Draw a numerical result with its optional predictions")
    for prediction in predictions:
        artists.extend(_overlay(estimate, prediction, ax, quantity))
    if estimate.method == "complex_histogram":
        ax.set(
            xlim=(a["edges"][0], a["edges"][-1]),
            ylim=(a["width_edges"][0], a["width_edges"][-1]),
        )
        ax.minorticks_off()
        ax.legend(fontsize="small", facecolor="black", labelcolor="white")
    else:
        ax.legend(fontsize="small")
    return tuple(artists)


def export(result, selection, destination):
    validate_result(result)
    if selection not in ("values_and_errors", "all_series"):
        raise ValueError("Choose values_and_errors or all_series")
    with Path(destination).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "parent",
                "result",
                "method",
                "field",
                "index",
                "value",
                "unit",
                "status",
                "settings",
            )
        )
        settings = json.dumps(result.details, allow_nan=False, sort_keys=True)
        for name, values in result.payload.items():
            statuses = result.point_status(name)
            unit = (
                result.time_unit
                if name == "times"
                else result.details.get("units", {}).get(name, result.unit)
            )
            for idx, value in np.ndenumerate(values):
                writer.writerow(
                    (
                        result.parent_id,
                        result.id,
                        result.method,
                        name,
                        json.dumps(idx),
                        str(value),
                        unit,
                        statuses[idx],
                        settings,
                    )
                )
                settings = ""
