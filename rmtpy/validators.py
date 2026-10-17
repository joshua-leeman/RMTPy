import math

import numpy as np


def is_finite_number(_inst: object, _attr: object, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError("Value must be finite.")


def validate_array(
    array: object,
    /,
    *,
    shape: tuple[int, ...],
    dtype: type[np.generic],
    allow_nan: bool = False,
) -> None:
    if (
        not isinstance(array, np.ndarray)
        or array.shape != shape
        or not np.issubdtype(array.dtype, dtype)
        or (np.any(np.isinf(array)) if allow_nan else not np.all(np.isfinite(array)))
    ):
        description = "finite or NaN" if allow_nan else "finite"
        raise ValueError(
            f"Array must be a {description} {dtype.__name__} array of shape {shape}.",
        )


def validate_aligned_series(
    series_1: np.ndarray[tuple[int], np.dtype[np.floating]],
    series_2: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
) -> None:
    if series_1.shape != series_2.shape:
        raise ValueError(
            "Aligned series must have identical shapes; "
            + f"received {series_1.shape} and {series_2.shape}."
        )


def _validate_even_number(number: int) -> None:
    if number % 2 != 0:
        raise ValueError("`number` must be an even integer.")


def is_even_number(_inst: object, _attr: object, number: int) -> None:
    _validate_even_number(number)
