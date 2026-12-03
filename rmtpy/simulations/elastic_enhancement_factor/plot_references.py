"""Precomputed plot support; rendering never evaluates scattering theory."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, override

import attrs
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import brentq, minimize_scalar

from ..base_data import Data
from ..scattering_diagnostics import accuracy_options
from ..scattering_theory import predict_scattering_inputs, stored_scattering_inputs
from .couplings import ChannelPairs, to_channel_pairs
from .elastic_enhancement_factor_data import ElasticEnhancementFactorData
from .elastic_enhancement_factor_theory import (
    correlation_enhancement_reference,
    elastic_enhancement_reference,
)

if TYPE_CHECKING:
    from .elastic_enhancement_factor_simulation import ElasticEnhancementFactorSimulation

PLOT_REFERENCE_PATH = Path("elastic_enhancement_factor/plot_theory.npz")
VIEWS: tuple[
    tuple[Literal["coupling", "transmission"], Literal["correlation", "ericson"]], ...
] = (
    ("coupling", "correlation"),
    ("transmission", "correlation"),
    ("transmission", "ericson"),
)
DIAGNOSTICS = (
    "outer_error",
    "inner_error_estimate",
    "accuracy_status",
    "inner_order_used",
)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class EnhancementPlotReferences(Data):
    num_open_channels: int = attrs.field(validator=attrs.validators.ge(2))
    channel_pairs: ChannelPairs = attrs.field(converter=to_channel_pairs)
    coupling_multipliers: np.ndarray = attrs.field(converter=np.copy)
    total_transmission: np.ndarray = attrs.field(converter=np.copy)
    enhancement: np.ndarray = attrs.field(converter=np.copy)
    # Last axis: aa, bb, ab for each entry of DIAGNOSTICS, in that order.
    diagnostics: np.ndarray = attrs.field(converter=np.copy)
    inner_evaluations: np.ndarray = attrs.field(converter=np.copy)
    messages: np.ndarray = attrs.field(converter=np.copy)
    ericson_t: np.ndarray = attrs.field(converter=np.copy)
    ericson_dyson_indices: tuple[int, ...] = attrs.field(converter=tuple)
    ericson_enhancement: np.ndarray = attrs.field(converter=np.copy)
    ericson_absolute_error: np.ndarray = attrs.field(converter=np.copy)
    ericson_messages: np.ndarray = attrs.field(converter=np.copy)
    # Axes: pair, VIEWS index, uncertainty disabled/enabled, lower/upper.
    axis_limits: np.ndarray = attrs.field(converter=np.copy)

    def __attrs_post_init__(self) -> None:
        k, p, t = (
            len(self.coupling_multipliers),
            len(self.channel_pairs),
            len(self.ericson_t),
        )
        shapes = {
            "coupling_multipliers": (k,),
            "total_transmission": (k,),
            "enhancement": (2, k, p),
            "diagnostics": (2, k, p, 12),
            "inner_evaluations": (2, k),
            "messages": (2, k, p, 3),
            "axis_limits": (p, 3, 2, 2),
        }
        for name in ("ericson_enhancement", "ericson_absolute_error", "ericson_messages"):
            shapes[name] = (len(self.ericson_dyson_indices), t)
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"Invalid plot reference shape: {name}.")
            values = getattr(self, name)
            if values.dtype.kind not in "US" and (
                values.dtype.kind not in "fi" or np.isinf(values).any()
            ):
                raise ValueError(f"Invalid plot reference values: {name}.")
        if (
            k < 2
            or np.any(np.diff(self.coupling_multipliers) <= 0)
            or np.any(self.coupling_multipliers <= 0)
            or not np.isfinite(self.coupling_multipliers).all()
            or not np.isfinite(self.total_transmission).all()
            or not np.isfinite(self.axis_limits).all()
            or np.any(self.axis_limits[..., 0] >= self.axis_limits[..., 1])
            or np.any(self.axis_limits[:, 0] <= 0)
            or t < 2
            or self.ericson_t.ndim != 1
            or not np.isfinite(self.ericson_t).all()
            or np.any(self.ericson_t < 0)
            or np.any(np.diff(self.ericson_t) <= 0)
        ):
            raise ValueError("Invalid plot reference support.")

    @property
    @override
    def to_path(self) -> Path:
        return PLOT_REFERENCE_PATH


def _errors(values: np.ndarray, show: bool) -> np.ndarray | None:
    valid = np.isfinite(values) & (values >= 0)
    return np.where(valid, values, np.nan) if show and np.any(valid) else None


def _original_limits(data: ElasticEnhancementFactorData) -> np.ndarray:
    """Ask Matplotlib for the original views, before extending any reference."""
    limits = np.empty((len(data.channel_pairs), 3, 2, 2))
    for pair in range(len(data.channel_pairs)):
        for view, (coordinate, comparison) in enumerate(VIEWS):
            for show in (False, True):
                ax = Figure().subplots()
                coupling = coordinate == "coupling"
                selected = (
                    data.coupling_alphas <= 0 if comparison == "ericson" else slice(None)
                )
                if coupling:
                    ax.set_xscale("log")
                x = (
                    data.coupling_multipliers
                    if coupling
                    else data.total_transmission / data.num_open_channels
                )
                ax.errorbar(
                    x[selected],
                    data.enhancement_factor[selected, pair],
                    xerr=None
                    if coupling
                    else _errors(
                        data.total_transmission_standard_error[selected]
                        / data.num_open_channels,
                        show,
                    ),
                    yerr=_errors(data.enhancement_standard_error[selected, pair], show),
                    fmt="o",
                    linestyle="none",
                )
                if comparison == "ericson":
                    for y in data.ericson_enhancement:
                        ax.plot(data.ericson_t / data.num_open_channels, y)
                else:
                    x = (
                        data.theory_coupling_multipliers
                        if coupling
                        else data.theory_total_transmission / data.num_open_channels
                    )
                    for y in data.theory_enhancement[:, :, pair]:
                        ax.plot(x, y)
                limits[pair, view, int(show)] = ax.get_xlim()
    return limits


def _pack_diagnostics(source, prefix=""):
    return np.concatenate(
        [
            np.concatenate(
                (
                    getattr(source, prefix + "elastic_" + name),
                    getattr(source, prefix + "inelastic_" + name)[..., None],
                ),
                axis=-1,
            )
            for name in DIAGNOSTICS
        ],
        axis=-1,
    )


def _pack_messages(source, prefix=""):
    return np.concatenate(
        (
            np.asarray(getattr(source, prefix + "elastic_messages"), dtype=str),
            np.asarray(getattr(source, prefix + "inelastic_messages"), dtype=str)[
                ..., None
            ],
        ),
        axis=-1,
    )


def compute_plot_references(
    simulation: ElasticEnhancementFactorSimulation,
) -> EnhancementPlotReferences:
    data = simulation.data
    limits = _original_limits(data)
    original_transmission_limits = limits[:, 1].copy()
    channels = data.num_open_channels
    base = data.theory_coupling_multipliers
    prepared = {float(x): stored_scattering_inputs(data, i) for i, x in enumerate(base)}
    original_log_knots = {float(np.log(x)): float(x) for x in base}

    def transmission(log_coupling):
        strength = original_log_knots.get(
            float(log_coupling), float(np.exp(log_coupling))
        )
        if strength not in prepared:
            prepared[strength] = predict_scattering_inputs(
                compound=simulation.compound, coupling_multiplier=strength
            )
        return float(np.mean(prepared[strength].transmissions))

    # Locate extrema using the actual profile, including widely separated channel scales.
    scales = (
        np.sqrt(simulation.compound.ensemble.spectral_radius)
        / simulation.compound.couplings[simulation.compound.couplings > 0]
    )
    log_knots = np.unique(
        np.r_[np.log(base), np.log(scales), np.log(limits[:, 0].reshape(-1))]
    )
    log_knots = np.unique(
        np.r_[
            log_knots,
            np.linspace(
                log_knots[0] - np.log(4),
                log_knots[-1] + np.log(4),
                max(9, int(np.ptp(log_knots) / np.log(2)) + 5),
            ),
        ]
    )
    values = np.array([transmission(x) for x in log_knots])
    extrema = []
    for i in range(1, len(log_knots) - 1):
        maximum = values[i] >= max(values[i - 1], values[i + 1])
        minimum = values[i] <= min(values[i - 1], values[i + 1])
        if maximum or minimum:
            sign = -1 if maximum else 1
            result = minimize_scalar(
                lambda x, sign=sign: sign * transmission(x),
                bounds=(log_knots[i - 1], log_knots[i + 1]),
                method="bounded",
                options={"xatol": 1e-10},
            )
            if not result.success:
                raise RuntimeError("Could not locate a transmission turning point.")
            extrema.append(float(result.x))
    log_knots = np.unique(np.r_[log_knots, extrema])
    maximum = max(transmission(x) for x in log_knots)
    # W is a ratio of vanishing variances at T=0. Use a resolved positive endpoint.
    floor = np.sqrt(np.finfo(float).eps)
    limits[:, 1, :, 0] = np.maximum(limits[:, 1, :, 0], floor)
    limits[:, 1, :, 1] = np.minimum(limits[:, 1, :, 1], maximum)
    limits[:, 2, :, 0] = np.maximum(limits[:, 2, :, 0], 0)
    limits[:, 2, :, 1] = np.minimum(limits[:, 2, :, 1], 1)
    # Undefined pairs have no reference curve whose domain could constrain the view.
    valid_pairs = np.any(np.isfinite(data.theory_enhancement), axis=(0, 1))
    limits[~valid_pairs, 1] = original_transmission_limits[~valid_pairs]
    targets = np.unique(limits[valid_pairs, 1].reshape(-1))
    roots = []
    if targets.size:
        for side in (0, -1):
            edge = float(log_knots[side])
            for _ in range(64):
                if transmission(edge) <= targets[0]:
                    break
                edge += -np.log(2) if side == 0 else np.log(2)
                log_knots = np.unique(np.r_[log_knots, edge])
            else:
                raise RuntimeError("Could not bracket the transmission plot boundary.")
        values = np.array([transmission(x) for x in log_knots])
        for target in targets:
            for left, right, a, b in zip(
                log_knots[:-1], log_knots[1:], values[:-1], values[1:], strict=True
            ):
                if min(a, b) <= target <= max(a, b):
                    roots.append(
                        float(
                            brentq(
                                lambda x, target=target: transmission(x) - target,
                                left,
                                right,
                                xtol=1e-12,
                            )
                        )
                    )
    coupling_edges = limits[:, 0].reshape(-1)
    needed = np.unique(np.r_[np.log(base), np.log(coupling_edges), roots, extrema])
    # Resolve the extensions without replacing the user's interior theory grid.
    extensions = []
    for left, right in ((needed[0], np.log(base[0])), (np.log(base[-1]), needed[-1])):
        if left < right:
            extensions.extend(
                np.linspace(
                    left, right, min(13, max(3, int((right - left) / np.log(2)) + 2))
                )
            )
    grid = np.unique(
        np.r_[base, coupling_edges, np.exp(roots), np.exp(extrema), np.exp(extensions)]
    )
    base_points = set(base)
    extra = np.array([x for x in grid if float(x) not in base_points])
    for x in extra:
        if float(x) not in prepared:
            prepared[float(x)] = predict_scattering_inputs(
                compound=simulation.compound, coupling_multiplier=float(x)
            )
    enhancement = data.theory_enhancement
    diagnostics = _pack_diagnostics(data, "theory_")
    messages = _pack_messages(data, "theory_")
    evaluations = data.theory_inner_evaluations
    if len(extra):
        reference = correlation_enhancement_reference(
            compound=simulation.compound,
            coupling_multipliers=extra,
            channel_pairs=data.channel_pairs,
            prepared_inputs=tuple(prepared[float(x)] for x in extra),
            inner_order=simulation.theory_inner_order,
            **accuracy_options(simulation),
            atol=simulation.theory_atol,
            rtol=simulation.theory_rtol,
        )
        order = np.argsort(np.r_[base, extra])
        enhancement = np.concatenate((enhancement, reference.enhancement), axis=1)[
            :, order
        ]
        diagnostics = np.concatenate((diagnostics, _pack_diagnostics(reference)), axis=1)[
            :, order
        ]
        messages = np.concatenate((messages, _pack_messages(reference)), axis=1)[:, order]
        evaluations = np.concatenate((evaluations, reference.inner_evaluations), axis=1)[
            :, order
        ]
    ericson_grid = np.unique(np.r_[data.ericson_t, channels * limits[:, 2].reshape(-1)])
    ericson_points = set(data.ericson_t)
    ericson_extra = np.array([x for x in ericson_grid if x not in ericson_points])
    ericson_order = np.argsort(np.r_[data.ericson_t, ericson_extra])
    ericson = (
        [
            elastic_enhancement_reference(
                ericson_extra,
                dyson_index=beta,
                atol=simulation.theory_atol,
                rtol=simulation.theory_rtol,
            )
            for beta in data.ericson_dyson_indices
        ]
        if len(ericson_extra)
        else []
    )
    ericson_values, ericson_errors = data.ericson_enhancement, data.ericson_absolute_error
    ericson_messages = np.asarray(data.ericson_messages, dtype=str)
    if ericson:
        ericson_values = np.concatenate(
            (ericson_values, [x.value for x in ericson]), axis=1
        )[:, ericson_order]
        ericson_errors = np.concatenate(
            (ericson_errors, [x.absolute_error for x in ericson]), axis=1
        )[:, ericson_order]
        ericson_messages = np.concatenate(
            (ericson_messages, np.asarray([x.messages for x in ericson], dtype=str)),
            axis=1,
        )[:, ericson_order]
    return EnhancementPlotReferences(
        realizs=data.realizs,
        num_open_channels=channels,
        channel_pairs=data.channel_pairs,
        coupling_multipliers=grid,
        total_transmission=np.array(
            [np.sum(prepared[float(x)].transmissions) for x in grid]
        ),
        enhancement=enhancement,
        diagnostics=diagnostics,
        inner_evaluations=evaluations,
        messages=messages,
        ericson_t=ericson_grid,
        ericson_dyson_indices=data.ericson_dyson_indices,
        ericson_enhancement=ericson_values,
        ericson_absolute_error=ericson_errors,
        ericson_messages=ericson_messages,
        axis_limits=limits,
    )
