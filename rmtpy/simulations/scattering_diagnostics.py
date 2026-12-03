"""Storage and forwarding of numerical scattering accuracy assessments."""

import numpy as np

ACCURACY_SUFFIXES = ("inner_error_estimate", "accuracy_status", "inner_order_used")


def initialize_accuracy(data, prefix, shape, *, work_shape=None):
    for suffix in ACCURACY_SUFFIXES:
        integer = suffix != "inner_error_estimate"
        value = np.zeros(shape, dtype=np.int64) if integer else np.full(shape, np.nan)
        object.__setattr__(data, f"{prefix}_{suffix}", value)
    if work_shape is not None:
        object.__setattr__(
            data, f"{prefix}_inner_evaluations", np.zeros(work_shape, dtype=np.int64)
        )


def copy_accuracy(
    data, result, *, prefix="theory", index=(), selection=(), work_index=None
):
    for suffix in ACCURACY_SUFFIXES:
        getattr(data, f"{prefix}_{suffix}")[index] = getattr(result, suffix)[selection]
    if work_index is not None:
        getattr(data, f"{prefix}_inner_evaluations")[work_index] = (
            result.inner_evaluations
        )


def reset_accuracy(data):
    """Integer diagnostic arrays use zero for pending/unverified results."""
    for name in data._statistics:
        if name.endswith(("accuracy_status", "inner_order_used", "inner_evaluations")):
            getattr(data, name).fill(0)
        elif name.endswith("inner_error_estimate"):
            getattr(data, name).fill(np.nan)


def accuracy_options(simulation):
    return dict(
        inner_mode=simulation.theory_inner_mode,
        max_inner_order=simulation.theory_max_inner_order,
        on_nonconvergence=simulation.theory_on_nonconvergence,
    )


def validate_accuracy_options(simulation):
    cap = simulation.theory_max_inner_order
    if cap is not None and (
        isinstance(cap, bool)
        or not isinstance(cap, int)
        or cap < simulation.theory_inner_order
    ):
        raise ValueError(
            "theory_max_inner_order must be an integer at least theory_inner_order."
        )
