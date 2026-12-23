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


def reset_accuracy(data):
    """Integer diagnostic arrays use zero for pending/unverified results."""
    for name in data._statistics:
        if name.endswith(("accuracy_status", "inner_order_used", "inner_evaluations")):
            getattr(data, name).fill(0)
        elif name.endswith("inner_error_estimate"):
            getattr(data, name).fill(np.nan)
