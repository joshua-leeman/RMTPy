from collections.abc import Iterable
from numbers import Real
from typing import cast

import numpy as np


def normalize_coupling_multipliers(value: object) -> tuple[float, ...]:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, Real):
        values = (value,)
    else:
        try:
            values = tuple(cast(Iterable[object], value))
        except TypeError as exc:
            raise TypeError(
                "Coupling multipliers must be a scalar or one-dimensional iterable."
            ) from exc
    if not values:
        raise ValueError("Coupling multipliers must not be empty.")
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) for x in values):
        raise TypeError("Coupling multipliers must contain real numbers, not booleans.")
    result = tuple(float(cast(float, x)) for x in values)
    if any(
        not np.isfinite(x) or x <= 0 or not np.isfinite(x * x) or x * x == 0
        for x in result
    ):
        raise ValueError(
            "Coupling multipliers and their squares must be positive and finite."
        )
    if len(set(result)) != len(result):
        raise ValueError("Coupling multipliers must be unique.")
    return result
