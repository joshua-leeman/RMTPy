import hashlib
import math
import re
from numbers import Real
from pathlib import Path
from typing import cast

import attrs
import numpy as np

DEFAULT_SIGNIFICANT_FIGURES: int = 5
PATH_DECIMAL_PLACES: int = 5
MAX_PATH_LABEL_LENGTH: int = 100


def format_fixed_decimal(value: float, /) -> str:
    """Format a displayed parameter to two decimals without negative zero."""
    label = f"{value:.2f}"
    return "0.00" if label == "-0.00" else label


def format_number(
    value: float, /, *, precision: int = DEFAULT_SIGNIFICANT_FIGURES
) -> str:
    label = format(0.0 if value == 0 else value, f".{precision}g")
    if "e" in label:
        mantissa, exponent = label.split("e")
        label = f"{mantissa}e{int(exponent)}"

    return label


def number_token(value: float, /) -> str:
    if math.isnan(value):
        raise ValueError("NaN cannot be encoded as a path value.")
    magnitude = format(abs(value), f".{PATH_DECIMAL_PLACES}f").rstrip("0").rstrip(".")
    sign = "n" if value < 0 and magnitude != "0" else "p"
    return sign + magnitude.replace(".", "d")


def build_hashed_id(
    array: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    /,
    *,
    num_hex: int = 16,
) -> str:
    hash_object = hashlib.sha256()
    hash_object.update(str(array.dtype).encode())
    hash_object.update(str(array.shape).encode())
    hash_object.update(array.tobytes())

    return hash_object.hexdigest()[:num_hex]


def grid_label(
    grid: np.ndarray[tuple[int], np.dtype[np.floating]], /, *, name: str
) -> str:
    first = float(cast(np.floating, grid[0]))
    last = float(cast(np.floating, grid[-1]))
    expected = np.linspace(first, last, len(grid))
    tolerance = 32 * np.finfo(np.float64).eps
    scale = np.maximum(np.abs(expected), last - first)
    spacing = ""
    if not np.all(np.abs(grid - expected) <= tolerance * scale):
        if np.any(grid <= 0):
            return f"{name}ID_{build_hashed_id(grid)}"
        first, last = math.log10(first), math.log10(last)
        expected = np.logspace(first, last, len(grid))
        if not np.allclose(grid, expected, rtol=tolerance, atol=0):
            return f"{name}ID_{build_hashed_id(grid)}"
        spacing = "log_"

    lower = number_token(first)
    upper = number_token(last)

    return f"{name}_{spacing}{lower}_{upper}_{len(grid)}"


def indices_label(
    indices: np.ndarray[tuple[int, ...], np.dtype[np.integer]], /, *, name: str
) -> str:
    if indices.size == 0:
        return f"{name}_none"

    rows = indices.reshape(-1, indices.shape[-1]).tolist()
    label = name + "_" + "_".join(str(index) for row in rows for index in row)
    if len(label) > MAX_PATH_LABEL_LENGTH:
        return f"{name}_{len(rows)}_ID_{build_hashed_id(indices)}"

    return label


def insert_underscores(string: str, /) -> str:
    string = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", string)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", string)


def to_latex(instance: attrs.AttrsInstance, /, *, latex_name: str = "") -> str:
    latex_str = "$" + latex_name
    for label, attr in attrs.fields_dict(type(instance)).items():
        latex_label = attr.metadata.get("latex_name")
        if latex_label is None:
            continue
        elif isinstance(latex_label, str):
            value = cast(object, getattr(instance, label))
            if value is None and attr.metadata.get("omit_if_none"):
                continue
            text = (
                format_number(cast(float, value))
                if isinstance(value, float | np.floating)
                else str(value)
            )
            latex_str += rf"\ {latex_label}={text}"
        else:
            raise ValueError("Attribute 'latex_label' must be a string.")

    return latex_str + "$"


def to_path(instance: attrs.AttrsInstance, /, *, root: Path) -> Path:
    for name, attr in attrs.fields_dict(type(instance)).items():
        dir_name = attr.metadata.get("dir_name")
        if dir_name is None:
            continue

        elif isinstance(dir_name, str):
            value = cast(object, getattr(instance, name))
            if value is None and attr.metadata.get("omit_if_none"):
                continue
            if isinstance(value, int | np.integer):
                label = str(int(cast(int, value))).replace("-", "n")
            elif isinstance(value, Real):
                label = number_token(float(value))
            else:
                label = re.sub(r"[^\w]", "_", str(value))
            root /= f"{dir_name}_{label}"
        else:
            raise ValueError("Attribute 'dir_name' must be a string.")

    return root
