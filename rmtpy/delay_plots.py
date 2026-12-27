import numpy as np
from matplotlib.ticker import NullLocator

from .naming import format_number
from .records import Estimate, validate_result


def _power(overlay, result, bounds):
    if overlay is None:
        return None
    if isinstance(overlay, dict):
        from .api import load

        if set(overlay) != {"store", "estimates"}:
            raise ValueError("Specify a spectral store and saved estimates")
        curves = [load(i, store=overlay["store"]) for i in overlay["estimates"]]
    else:
        curves = [overlay]
    variants = {}
    for curve in curves:
        if (
            type(curve) is not Estimate
            or curve.id is None
            or curve.generation != result.generation
            or curve.parent_id != curves[0].parent_id
        ):
            raise ValueError("Select saved powers of one matching ensemble and sector")
        validate_result(curve)
        key = curve.coordinate, curve.details.get("degree")
        if (
            key in variants
            or curve.details["window"] is not None
            or curve.details["argument_divisor"] != 1
        ):
            raise ValueError(
                "Select distinct complete spectral powers at the physical clock"
            )
        variants[key] = curve
    power = variants.get((result.coordinate, result.details.get("degree")))
    if (
        power is None
        or power.time_unit != result.unit
        or not np.any(
            (power.times >= bounds[0]) & (power.times <= bounds[1]) & (power.ordinary > 0)
        )
    ):
        raise ValueError("No overlapping power on the selected delay coordinate")
    return power


def _comparison(prediction, result, m, e, scale):
    if prediction is None:
        return None
    validate_result(prediction)
    if (
        result.method not in ("proper", "adjusted")
        or prediction.kind != "delay_prediction"
        or prediction.parent_id != result.parent_id
        or prediction.coordinate != result.coordinate
        or prediction.details["degree"] != result.details.get("degree")
    ):
        raise ValueError("Select a matching proper or adjusted delay comparison")
    matches = np.flatnonzero(prediction.times == result.times[e])
    if not len(matches):
        raise ValueError("Comparison does not include this physical energy")
    if np.array_equal(prediction.times, result.times):
        i = e
    elif len(matches) == 1:
        i = int(matches[0])
    else:
        raise ValueError("Ambiguous comparison slots at the selected energy")
    values = prediction.values
    if not values["valid"][m, i]:
        return None
    T = values["T"][m, i]
    if result.method == "adjusted" and not np.array_equal(
        result.values["T"][m, e], T, equal_nan=True
    ):
        raise ValueError("Inconsistent channel transmissions for adjusted times")
    t_H = result.values["heisenberg"][m, e]
    if (
        result.coordinate == "raw"
        and np.isfinite(t_H)
        and not np.isclose(
            t_H, values["heisenberg"][i], rtol=16 * np.finfo(float).eps, atol=0
        )
    ):
        raise ValueError("Inconsistent local Heisenberg times")
    label = r"Eq.\ (16)"
    if not np.all(T[0] == T):
        label += " (mean-transmission approx.)"
    if result.coordinate != "raw":
        label += " · unit spacing approx."
    j = int(result.method == "adjusted")
    x = values["x"] / scale
    y = values[result.method][m, i] * scale
    edges = values["edge_x"][m, i, j] / scale
    pdf = values["edge_pdf"][m, i, j] * scale
    inside = (edges >= x[0]) & (edges <= x[-1])
    times, indices = np.unique(np.r_[x, edges[inside]], return_index=True)
    return label, times, np.r_[y, pdf[inside]][indices], edges[:, 0], y


def _band(ax, x, y, se, *, color, positive=False):
    low, high = y - se, y + se
    valid = np.isfinite(low) & np.isfinite(high)
    if positive:
        valid &= low > 0
    if np.any(valid):
        ax.fill_between(x, low, high, where=valid, color=color, alpha=0.2)


def _draw_power(ax, power, scale, uncertainty):
    twin = ax.twinx()
    d = power.generation.dimension
    twin.set_yscale("log", base=d)
    twin.set_ylim(d**-2.2, d**0.2)
    twin.set_ylabel(
        "Spectral power"
        if power.coordinate == "raw"
        else "Spectral power (separate count map)"
    )
    order = np.argsort(power.times, kind="stable")
    order = order[power.times[order] > 0]
    x = power.times[order] / scale
    for name, color in (("ordinary", "#0072B2"), ("connected", "#D54300")):
        y = getattr(power, name)[order]
        twin.plot(
            x,
            np.where(y > 0, y, np.nan),
            label=f"{name} ({power.retained}/{power.attempted})",
            color=color,
        )
        if uncertainty:
            _band(
                twin,
                x,
                y,
                getattr(power, name + "_se")[order],
                color=color,
                positive=True,
            )
    twin.legend(loc="lower right", fontsize=8)
    return twin


def _markers(ax, result, m, e, scale, symbol, mean_label, reference_label, uncertainty):
    values = result.values
    if "reference" in values and 0 < values["reference"][m, e] < np.inf:
        ref = values["reference"][m, e] / scale
        name = (
            rf"{symbol}_{{\mathrm{{W}}}}"
            if result.method == "adjusted"
            else rf"{symbol}_{{\mathrm{{H}}}} / C"
        )
        label = rf"${name} / {symbol}_0 = {format_number(ref)}$"
        if uncertainty and "reference_se" in values:
            error = values["reference_se"][m, e] / scale
            if 0 < error < np.inf:
                label = label[:-1] + rf" \pm {format_number(error)}$"
        ax.axvline(ref, ls="--", color="#495466", label=reference_label + label)
    mean = values["mean"][m, e] / scale
    if 0 < mean < np.inf:
        label = rf"\overline{{{symbol}}} / {symbol}_0 = {format_number(mean)}"
        if uncertainty:
            se = values["mean_se"][m, e] / scale
            error = format_number(se) if np.isfinite(se) else r"\mathrm{N/A}"
            label += rf" \pm {error}"
        ax.axvline(mean, color="#A03F7B", label=f"{mean_label}${label}$")


def _adjusted_errors(result, uncertainty):
    if result.method == "adjusted" and uncertainty:
        return (
            f"\nOne pointwise SE where available · fixed T ({result.details['source']})"
        )
    return ""


def _energy(result, m, scale, uncertainty, axes, xlim, ylim):
    from matplotlib import pyplot as plt

    ax = axes if axes is not None else plt.subplots(layout="constrained")[1]
    order = np.argsort(result.times, kind="stable")
    x = result.times[order]
    y = result.values["mean"][m, order] / scale
    name = result.method
    if name == "adjusted":
        name = f"Transmission-adjusted time delay\n({result.details['model']})"
    label = f"{name} · m = {result.details['multipliers'][m]:g}"
    label += _adjusted_errors(result, uncertainty)
    (line,) = ax.plot(x, y, "o-", label=label)
    if uncertainty:
        _band(
            ax, x, y, result.values["mean_se"][m, order] / scale, color=line.get_color()
        )
    ax.set(
        xlabel=f"Energy [{result.time_unit}]",
        ylabel=f"Mean / {scale:g} [{result.unit}]",
        xlim=xlim,
        ylim=ylim,
    )
    ax.legend()
    return ax.figure


def _log_range(data):
    positive = data[np.isfinite(data) & (data > 0)]
    if not len(positive):
        return 1.0e-3, 1.0
    bounds = 10 ** np.array(
        [np.floor(np.log10(positive.min())), np.ceil(np.log10(positive.max()))]
    )
    return bounds if bounds[0] != bounds[1] else bounds * np.array([0.1, 10.0])


def plot(
    result,
    *,
    axes=None,
    prediction=None,
    strength=0,
    slot=0,
    view="distribution",
    scale=1.0,
    uncertainty=True,
    xlim=None,
    ylim=None,
    log_ylim=None,
    overlay=None,
    mean_label="",
    reference_label="",
):
    from matplotlib import pyplot as plt

    validate_result(result)
    if (
        result.kind != "delays"
        or view not in ("distribution", "energy")
        or type(strength) is not int
        or not 0 <= strength < len(result.values["mean"])
        or type(slot) is not int
        or not 0 <= slot < len(result.times)
        or not isinstance(scale, (float, int))
        or isinstance(scale, bool)
        or not 0 < scale < np.inf
    ):
        raise ValueError(
            "Select a measured delay view, strength, slot and positive scale"
        )
    m, e = strength, slot
    if view == "energy":
        if prediction is not None or overlay is not None or log_ylim is not None:
            raise ValueError("Distribution comparisons require a density view")
        return _energy(result, m, scale, uncertainty, axes, xlim, ylim)
    values = result.values
    if "density" not in values:
        raise ValueError("Choose logarithmic bins to plot a distribution")
    edges = values["edges"] / scale
    y = values["density"][m, e] * scale
    se = values["density_se"][m, e] * scale
    bounds = (edges[0], edges[-1]) if xlim is None else xlim
    for limits, positive in ((bounds, True), (ylim, False), (log_ylim, True)):
        if limits is not None and (
            len(limits) != 2
            or not 0 <= limits[0] < limits[1] < np.inf
            or positive
            and limits[0] == 0
        ):
            raise ValueError("Select increasing finite limits, positive on log axes")
    power = _power(overlay, result, np.asarray(bounds) * scale)
    comparison = _comparison(prediction, result, m, e, scale)
    symbol = "t" if result.coordinate == "raw" else r"\tau"
    title = result.method.replace("_", " ").capitalize()
    if result.method == "adjusted":
        title = f"Transmission-adjusted time delay\n({result.details['model']})"
    title += f" · {result.coordinate} · m = {result.details['multipliers'][m]:g} · $E = {result.times[e]}$"
    title += _adjusted_errors(result, uncertainty)
    color = "#947BC4" if result.method == "adjusted" else "#E2A338"
    auto = _log_range(y if comparison is None else np.r_[y, comparison[-1]])
    top, bottom = (
        axes
        if axes is not None
        else plt.subplots(2, 1, sharex=True, figsize=(8, 7), layout="constrained")[1]
    )
    top.set_title(title)
    bottom.set_xlabel(rf"${symbol} / {symbol}_0$")
    top.figure.supxlabel(
        rf"${symbol}_0 = {format_number(scale)}$ [{result.unit}]", fontsize=9
    )
    for ax in (top, bottom):
        ax.set_xscale("log")
        if ax is bottom:
            ax.set_yscale("log", nonpositive="clip")
            ax.set_ylim(auto if log_ylim is None else log_ylim)
            ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(rf"${symbol}_0\widehat{{f}}$")
        visible = np.isfinite(y)
        if ax is bottom:
            visible &= y > 0
        count = values["retained"][m, e]
        label = f"Retained {count} / {result.attempted} draws · tails included"
        ax.bar(
            edges[:-1][visible],
            y[visible],
            width=np.diff(edges)[visible],
            align="edge",
            alpha=0.55,
            color=color,
            label=label,
        )
        if uncertainty:
            valid = visible & np.isfinite(se)
            if np.any(valid):
                centers = np.sqrt(edges[:-1]) * np.sqrt(edges[1:])
                ax.errorbar(
                    centers[valid],
                    y[valid],
                    se[valid],
                    fmt="none",
                    ecolor="#465772",
                    capsize=2,
                )
        if comparison is not None:
            label, x, pdf, support, _ = comparison
            if ax is bottom:
                pdf = np.ma.masked_where((x < support[0]) | (x > support[1]), pdf)
            ax.plot(x, pdf, label=label, color="#163750")
        if ax is top:
            ax.set_ylim((0, None) if ylim is None else ylim)
        foreground = ax if power is None else _draw_power(ax, power, scale, uncertainty)
        _markers(
            foreground,
            result,
            m,
            e,
            scale,
            symbol,
            mean_label,
            reference_label,
            uncertainty,
        )
        ax.set_xlim(bounds)
        if ax is top:
            handles, labels = ax.get_legend_handles_labels()
            if power is not None:
                extra, captions = foreground.get_legend_handles_labels()
                handles += extra[2:]
                labels += captions[2:]
            ax.legend(handles, labels, fontsize=8, loc="upper right")
    return top.figure
