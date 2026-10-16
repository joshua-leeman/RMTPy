import inspect
from collections.abc import Callable, Sequence
from functools import cached_property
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
from ..naming import to_latex, to_path

type SeedLike = (
    None
    | bytes
    | int
    | np.random.SeedSequence
    | np.random.BitGenerator
    | np.random.Generator
    | Sequence[int]
)

DEFAULT_DTYPE: np.dtype[np.complex128] = np.dtype("complex128")

ENSEMBLE_REGISTRY: dict[str, type[attrs.AttrsInstance]] = {}


def _structure_hook_for_ensemble(
    source: SourceDict | RandomMatrixEnsemble,
    target_ensemble: type[RandomMatrixEnsemble],
) -> RandomMatrixEnsemble:
    if isinstance(source, RandomMatrixEnsemble):
        return source

    if isinstance(source, dict):
        ensemble_dict = canonicalize_source_dict(source, registry=ENSEMBLE_REGISTRY)

        ensemble_type = ensemble_dict["type"]
        if not isinstance(ensemble_type, str):
            raise TypeError("Configuration `type` must be a string.")

        parameters = ensemble_dict["parameters"]
        if not isinstance(parameters, dict):
            raise TypeError("Configuration `parameters` must be a dictionary.")

        ensemble_cls = ENSEMBLE_REGISTRY[to_key_of_registry(ensemble_type)]
        ensemble_factory = cast(Callable[..., RandomMatrixEnsemble], ensemble_cls)
        ensemble = ensemble_factory(**parameters)
    else:
        raise TypeError("`source` is not a RandomMatrixEnsemble.")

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
    seed: SeedLike = attrs.field(
        default=None,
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

    @cached_property
    def rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    @property
    def complex_dtype(self) -> np.dtype[np.complexfloating]:
        return np.dtype(self.dtype.char.upper())

    @property
    def real_dtype(self) -> np.dtype[np.floating]:
        return np.dtype(self.dtype.char.lower())

    @property
    def rng_state(self) -> dict[str, object]:
        return dict(self.rng.bit_generator.state)

    @property
    def latex_name(self) -> str:
        return f"\\text{{{type(self).initialism}}}"

    @property
    def token_name(self) -> str:
        return type(self).initialism

    @property
    def to_latex(self) -> str:
        return to_latex(self, latex_name=self.latex_name)

    @property
    def to_path(self) -> Path:
        return to_path(self, root=Path(self.token_name))
