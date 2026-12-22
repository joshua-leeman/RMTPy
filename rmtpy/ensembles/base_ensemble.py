import inspect
from pathlib import Path
from typing import ClassVar, cast

import attrs
import numpy as np

from ..conversion import (
    RMT_CONVERTER,
    SourceDict,
    canonicalize_source_dict,
    to_key_of_registry,
)
from ..draws import unsigned
from ..naming import to_latex, to_path

DEFAULT_DTYPE: np.dtype[np.complex128] = np.dtype("complex128")

ENSEMBLE_REGISTRY: dict[str, type[attrs.AttrsInstance]] = {}


def _structure_hook_for_ensemble(
    source: SourceDict | RandomMatrixEnsemble,
    target_ensemble: type[RandomMatrixEnsemble],
) -> RandomMatrixEnsemble:
    if isinstance(source, RandomMatrixEnsemble):
        return source

    if not isinstance(source, dict):
        raise TypeError("`source` is not a RandomMatrixEnsemble.")

    ensemble_dict = canonicalize_source_dict(source, registry=ENSEMBLE_REGISTRY)
    ensemble_type = cast(str, ensemble_dict["type"])
    parameters = cast(dict[str, object], ensemble_dict["parameters"])
    ensemble = ENSEMBLE_REGISTRY[to_key_of_registry(ensemble_type)](**parameters)

    if not isinstance(ensemble, target_ensemble):
        raise TypeError(
            f"Expected {target_ensemble.__name__}, got {type(ensemble).__name__}."
        )

    return ensemble


def _unstructure_hook_for_ensemble(ensemble: RandomMatrixEnsemble) -> SourceDict:
    fields = attrs.fields_dict(type(ensemble))
    parameters = {
        name: RMT_CONVERTER.unstructure(getattr(ensemble, name))
        for name, attr in fields.items()
        if attr.init
    }

    return {
        "type": type(ensemble).__name__,
        "parameters": parameters,
    }


def _register_ensemble_hooks(
    ensemble_cls: type[RandomMatrixEnsemble],
) -> type[RandomMatrixEnsemble]:
    RMT_CONVERTER.register_structure_hook(ensemble_cls, _structure_hook_for_ensemble)
    RMT_CONVERTER.register_unstructure_hook(ensemble_cls, _unstructure_hook_for_ensemble)

    return ensemble_cls


@_register_ensemble_hooks
@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class RandomMatrixEnsemble:
    initialism: ClassVar[str]

    dtype: np.dtype[np.generic] = attrs.field(
        default=DEFAULT_DTYPE,
        converter=np.dtype,
    )
    seed: int | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            lambda value: unsigned(value, bits=128, name="seed")
        ),
    )
    stream: int = attrs.field(
        default=0, converter=lambda value: unsigned(value, bits=128, name="stream")
    )

    @classmethod
    def __attrs_init_subclass__(cls) -> None:
        if inspect.isabstract(cls):
            return

        ENSEMBLE_REGISTRY[to_key_of_registry(cls.__name__)] = cls

    @classmethod
    def create[EnsembleType: RandomMatrixEnsemble](
        cls: type[EnsembleType],
        src: SourceDict | EnsembleType,
    ) -> EnsembleType:
        return RMT_CONVERTER.structure(src, cls)

    @property
    def complex_dtype(self) -> np.dtype[np.complexfloating]:
        return np.dtype(self.dtype.char.upper())

    @property
    def real_dtype(self) -> np.dtype[np.floating]:
        return np.dtype(self.dtype.char.lower())

    @property
    def latex_name(self) -> str:
        return f"\\mathrm{{{type(self).initialism}}}"

    @property
    def token_name(self) -> str:
        return type(self).initialism

    @property
    def to_latex(self) -> str:
        return to_latex(self, latex_name=self.latex_name)

    @property
    def to_path(self) -> Path:
        return to_path(self, root=Path(self.token_name))
