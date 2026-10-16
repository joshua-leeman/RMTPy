from collections.abc import Mapping
from typing import cast


def validate_positive_integer(value: object, /, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TypeError(f"`{label}` must be a positive integer.")


def validate_mapping(value: object, /, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in cast(dict[object, object], value)
    ):
        raise TypeError(f"{label} must be a mapping with string keys.")

    return cast(dict[str, object], value)


def reject_unknown_keys(
    mapping: Mapping[str, object], allowed: set[str], /, *, label: str
) -> None:
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} key(s): `{', '.join(sorted(unknown))}`.")
