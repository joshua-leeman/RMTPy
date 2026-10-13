import inspect
from abc import ABC
from functools import partial
from typing import ClassVar, override

import attrs

from ..conversion import to_key_of_registry
from ..polynomials import (
    FloatFunction,
    OrthonormalPolynomials,
    chebyshev_polynomial_2_weight,
    chebyshev_polynomials_2,
)
from .many_body_ensemble import ManyBodyEnsemble

INITIALISM: str = "WDE"

WIGNER_DYSON_ENSEMBLE_INITIALISMS_BY_NAME: dict[str, str] = {}
WIGNER_DYSON_ENSEMBLE_NAMES_BY_INITIALISM: dict[str, str] = {}


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WignerDysonEnsemble(ManyBodyEnsemble, ABC):
    initialism: ClassVar[str] = INITIALISM

    @classmethod
    @override
    def __attrs_init_subclass__(cls) -> None:
        super().__attrs_init_subclass__()

        if not inspect.isabstract(cls):
            initialism = to_key_of_registry(cls.initialism)

            WIGNER_DYSON_ENSEMBLE_NAMES_BY_INITIALISM[initialism] = cls.__name__.lower()
            WIGNER_DYSON_ENSEMBLE_INITIALISMS_BY_NAME[cls.__name__.lower()] = initialism

    @property
    @override
    def orthonormal_polynomials(self) -> OrthonormalPolynomials:
        return chebyshev_polynomials_2

    @property
    @override
    def polynomial_weight(self) -> FloatFunction:
        return partial(chebyshev_polynomial_2_weight, support_radius=self.spectral_radius)
