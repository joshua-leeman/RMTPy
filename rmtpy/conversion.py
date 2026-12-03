import re
from typing import cast

import attrs
import cattrs
import numpy as np
from numpy.typing import DTypeLike

type SourceDict = dict[str, str | dict[str, object]]
type AttrsFields = tuple[attrs.Attribute[object], ...]


RMT_CONVERTER: cattrs.Converter = cattrs.Converter()


def _structure_dtype(value: DTypeLike, _: object) -> np.dtype[np.generic]:
    return np.dtype(value)


def _unstructure_dtype(dtype: np.dtype[np.generic]) -> str:
    return dtype.name


RMT_CONVERTER.register_structure_hook(np.dtype, _structure_dtype)
RMT_CONVERTER.register_unstructure_hook(np.dtype, _unstructure_dtype)


def to_key_of_registry(string: str, /) -> str:
    return re.sub(r"[_ ]", "", string).lower()


def source_parameters(instance: attrs.AttrsInstance, /) -> dict[str, object]:
    return {
        (field.alias or field.name): cast(object, getattr(instance, field.name))
        for field in cast(AttrsFields, attrs.fields(type(instance)))
        if field.init
        and not (
            field.metadata.get("omit_if_none") and getattr(instance, field.name) is None
        )
    }


def is_source_dict(_inst: object, _attr: object, configuration: object) -> None:
    if not isinstance(configuration, dict):
        raise TypeError("`configuration` must be a dict.")

    mapping = cast(dict[object, object], configuration)
    for key, item in mapping.items():
        if not isinstance(key, str):
            raise TypeError("`configuration` keys must be strings.")
        if isinstance(item, str):
            continue
        if not isinstance(item, dict):
            raise TypeError("`configuration` values must be strings or dicts.")

        nested = cast(dict[object, object], item)
        for nested_key in nested:
            if not isinstance(nested_key, str):
                raise TypeError("`configuration` nested keys must be strings.")


def canonicalize_source_dict(
    source: SourceDict,
    /,
    *,
    registry: dict[str, type[attrs.AttrsInstance]],
) -> SourceDict:
    if set(source) != {"type", "parameters"}:
        raise ValueError("Source keys must be exactly `type` and `parameters`.")

    type_name = source["type"]
    if not isinstance(type_name, str):
        raise TypeError("Configuration `type` must be a string.")

    parameters = source["parameters"]
    if not isinstance(parameters, dict):
        raise TypeError("Configuration `parameters` must be a dictionary.")

    registry_key = to_key_of_registry(type_name)
    try:
        registered_cls = registry[registry_key]
    except KeyError as exc:
        raise ValueError(f"Unknown configuration type {type_name!r}.") from exc

    fields = cast(AttrsFields, attrs.fields(registered_cls))
    normalize = getattr(registered_cls, "_normalize_source_parameters", None)
    if normalize is not None:
        parameters = normalize(parameters)
    init_field_names = {field.alias or field.name for field in fields if field.init}
    required_field_names = {
        field.alias or field.name
        for field in fields
        if field.init and not field.metadata.get("omit_if_none")
    }
    parameter_names = set(parameters)

    if not required_field_names <= parameter_names <= init_field_names:
        missing_init_fields = tuple(sorted(required_field_names - parameter_names))
        extra_parameters = tuple(sorted(parameter_names - init_field_names))
        raise ValueError(
            f"Invalid parameters for {registered_cls.__name__}: "
            + f" missing={missing_init_fields}, extra={extra_parameters}."
        )

    return {"type": registered_cls.__name__, "parameters": parameters}
