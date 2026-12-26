import numpy as np

from .records import TransmissionResult, validate_result
from .simulations.correlation_plotting import configure_correlation_y_axis
from .simulations.plot_axes import PlotAxes, power_of_ten_labels
from .theory.transmission_prediction import transmission_theory_label


def _references(estimate, predictions, opening, quantity, index, component):
    for prediction in predictions:
        validate_result(prediction)
        if (
            not isinstance(prediction, TransmissionResult)
            or prediction.kind != "transmission_prediction"
            or prediction.parent_id != estimate.parent_id
            or prediction.details["opening"] != opening
        ):
            raise ValueError("Different transmission parent or opening")
        values = prediction.values
        label = transmission_theory_label(prediction.details["backend"])
        if quantity == "cov":
            pairs = list(map(tuple, prediction.details["pairs"]))
            pair = tuple(estimate.details["pairs"][index])
            if "cov" not in values or pair not in pairs:
                raise ValueError(
                    "Request the measured zero-gap component in the prediction"
                )
            for branch, curve in zip(
                prediction.details["branches"], values["cov"], strict=True
            ):
                yield (
                    branch + " · " + label,
                    prediction.times,
                    getattr(curve[:, pairs.index(pair)], component),
                )
        elif quantity == "T":
            yield label, prediction.times, values["T"][:, index]
        elif quantity in ("escape", "width"):
            yield label, prediction.times, values[quantity]
        else:
            raise ValueError("No matching prediction for this statistic")


def plot(
    estimate,
    *,
    axes,
    predictions,
    quantity=None,
    opening=0,
    index=0,
    show_uncertainty=True,
    component="real",
    ylim=None,
    scale=1.0,
):
    from .families.transmission import probe_note
    from .sweep_plots import draw_note

    validate_result(estimate)
    quantity = quantity or "T"
    if (
        estimate.kind != "transmission"
        or component not in ("real", "imag")
        or type(opening) is not int
        or not 0 <= opening < len(estimate.details["multipliers"])
        or type(index) is not int
        or index < 0
        or not np.isfinite(scale)
        or scale == 0
        or quantity not in estimate.values
        or quantity + "_se" not in estimate.values
    ):
        raise ValueError("Specify a measured quantity, opening, component and channel")
    panels = tuple(axes) if isinstance(axes, (tuple, list, np.ndarray)) else (axes,)
    if len(panels) != 1 and (len(panels) != 2 or quantity not in ("escape", "width")):
        raise ValueError("Use a linear panel or stacked linear and log panels for escape")
    x = estimate.times
    data = estimate.values[quantity]
    errors = estimate.values[quantity + "_se"]
    dims = estimate.details["axes"][quantity]
    if "multiplier" in dims:
        axis = dims.index("multiplier")
        data, errors = (np.take(a, opening, axis=axis) for a in (data, errors))
    corrected = "estimator" in dims
    if dims[-1] in ("slot", "channel", "pair", "column"):
        if index >= data.shape[-1]:
            raise ValueError("This component was not measured")
        errors = np.take(errors, index, axis=data.ndim - 1)
        data = data[..., index]
    if np.iscomplexobj(data):
        data = getattr(data, component)
        errors = errors[..., int(component == "imag")]
    if not corrected:
        data, errors = data[None, :], errors[None, :]
    labels = ("Corrected", "Plug-in") if corrected else (quantity + " · " + component,)
    if quantity.endswith("cov"):
        title = f"{component} covariance {tuple(estimate.details['pairs'][index])}"
    elif dims[-1] == "channel":
        title = f"{quantity} · {estimate.details['labels'][index]}"
    else:
        title = quantity.replace("_", " ")
    if quantity.startswith("delta_"):
        title += f" · {estimate.details['contrast']}"
    if scale != 1:
        title = f"{scale:g} × {title}"
    unit = estimate.details["units"][quantity]
    references = list(
        _references(estimate, predictions, opening, quantity, index, component)
    )
    artists = []
    for panel, ax in enumerate(panels):
        first = len(artists)
        if panel:
            ax.set_yscale("log", nonpositive="mask")
            exponents = range(-4, 5, 2)
            ax.set_yticks(10.0 ** np.arange(-4, 5, 2), power_of_ten_labels(exponents))
            ax.set_ylim(1e-5, 1e5)
        extents = []
        for i, (label, points, se) in enumerate(zip(labels, data, errors, strict=True)):
            y = scale * points
            mask = np.isfinite(y)
            if panel:
                mask &= y > 0
            valid_errors = (se >= 0) & np.isfinite(se) & mask
            yerr = None
            if show_uncertainty and valid_errors.any():
                yerr = np.where(valid_errors, abs(scale) * se, np.nan)
                extents.extend([y - yerr, y + yerr])
                yerr = yerr[mask]
                label += " ± SE"
            if not mask.any():
                label += " (unavailable)" if not panel else " (no positive points)"
            else:
                missing = len(mask) - mask.sum()
                if missing:
                    label += f" ({missing} omitted)"
                unresolved = (mask & ~valid_errors).sum()
                if show_uncertainty and unresolved:
                    label += f" ({unresolved} without uncertainty)"
            extents.append(y)
            artists.append(
                ax.errorbar(
                    x[mask],
                    y[mask],
                    yerr=yerr,
                    fmt="s" if i else "o",
                    color="#b64f1b" if i else "black",
                    markerfacecolor="none" if i else "black",
                    markersize=4 if i else 3,
                    label=label,
                    zorder=4 - i,
                )
            )
        for label, grid, curve in references:
            order = np.argsort(grid, kind="stable")
            y = scale * curve
            extents.append(y)
            marker = "x" if grid.min() == grid.max() else None
            artists.extend(ax.plot(grid[order], y[order], label=label, marker=marker))
        if not panel:
            if quantity.endswith("cov"):
                style = PlotAxes()
                low, high = configure_correlation_y_axis(
                    style,
                    extents=extents,
                    references=scale
                    * np.concatenate([curve for _, _, curve in references])
                    if references
                    else None,
                    ylim=ylim or (),
                )
                ax.set_yticks(style.yticks, style.ytick_labels)
                margin = 0 if ylim else 0.05 * (high - low)
                ax.set_ylim(low - margin, high + margin)
            elif ylim:
                ax.set_ylim(ylim)
            elif quantity == "T":
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, 0), max(hi, 1.25))
        ax.margins(x=0.05)
        ax.set_ylabel(f"{title} [{unit}]")
        ax.legend(handles=artists[first:])
    panels[-1].set_xlabel(f"Energy [{estimate.generation.energy_unit}]")
    if quantity.startswith("delta_"):
        title = "Transmission contrast"
        title += " · " + draw_note(estimate.values["delta_retained"], estimate.attempted)
        if estimate.details["pairing"] == "independent":
            title += " vs " + draw_note(
                estimate.values["reference_retained"],
                estimate.details["reference_attempted"],
            )
    else:
        title = f"Transmission · m = {estimate.details['multipliers'][opening]:g}"
        title += " · " + draw_note(
            estimate.values["retained"][opening], estimate.attempted
        )
    panels[0].set_title(title + probe_note(estimate.details))
    return tuple(artists)
