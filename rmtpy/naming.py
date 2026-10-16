import re
from pathlib import Path
from typing import cast

import attrs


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
            latex_str += rf"\ {latex_label}={getattr(instance, label)}"
        else:
            raise ValueError("Attribute 'latex_label' must be a string.")

    return latex_str + "$"


def to_path(instance: attrs.AttrsInstance, /, *, root: Path) -> Path:
    for name, attr in attrs.fields_dict(type(instance)).items():
        dir_name = attr.metadata.get("dir_name")
        if dir_name is None:
            continue
        elif isinstance(dir_name, str):
            value = str(cast(object, getattr(instance, name)))
            value = re.sub(r"[^\w\-.]", "_", value)
            root /= f"{dir_name}_{value.replace('.', 'p')}"
        else:
            raise ValueError("Attribute 'dir_name' must be a string.")

    return root
