from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, cast, override

import attrs
import numpy as np

from ..compounds import CompoundEnsemble
from ..contacts import validate_multipliers
from ..ensembles import RandomMatrixEnsemble
from ..naming import build_hashed_id, number_token
from .base_data import Data
from .base_simulation import Simulation

DEFAULT_COUPLING_MULTIPLIERS: tuple[float, ...] = (0.1, 1.0, 10.0)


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


class CouplingResult(Protocol):
    @property
    def coupling_multiplier(self) -> float: ...
    def __iter__(self) -> Iterator[Data]: ...


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CouplingSweepSimulation[Result: CouplingResult](Simulation):
    compound: CompoundEnsemble = attrs.field(converter=CompoundEnsemble.create)
    coupling_multipliers: tuple[float, ...] = attrs.field(
        default=DEFAULT_COUPLING_MULTIPLIERS,
        converter=normalize_coupling_multipliers,
    )
    _results: tuple[Result, ...] = attrs.field(init=False, repr=False)

    @override
    def __attrs_post_init__(self) -> None:
        validate_multipliers(self.compound.contacts, self.coupling_multipliers)
        alphas = tuple(
            self.effective_compound(multiplier).coupling_alpha
            for multiplier in self.coupling_multipliers
        )
        if len(set(alphas)) != len(alphas):
            raise ValueError(
                "`coupling_multipliers` produce indistinguishable normalized alpha values."
            )

        labels = [number_token(alpha) for alpha in alphas]
        counts = Counter(labels)
        labels = [
            f"{label}_ID_{build_hashed_id(np.array([alpha], dtype=np.float64))}"
            if counts[label] > 1
            else label
            for alpha, label in zip(alphas, labels, strict=True)
        ]
        if len(set(labels)) != len(labels):
            raise ValueError("Effective alpha directory names collide.")

        directories = dict(zip(self.coupling_multipliers, labels, strict=True))
        for data in self:
            multiplier = cast(CouplingResult, cast(object, data)).coupling_multiplier
            object.__setattr__(
                data, "output_subdirectory", f"alpha_{directories[multiplier]}"
            )
        super().__attrs_post_init__()

    @property
    def results(self) -> Mapping[float, Result]:
        return MappingProxyType({r.coupling_multiplier: r for r in self._results})

    @property
    @override
    def _rmg(self) -> RandomMatrixEnsemble:
        return self.compound.ensemble

    @property
    @override
    def _root_for_outputs(self) -> Path:
        path = super()._root_for_outputs / self.compound.source_path
        couplings_equal_first = cast(
            np.ndarray[tuple[int], np.dtype[np.bool_]],
            self.compound.couplings == self.compound.couplings[0],
        )
        if not np.all(couplings_equal_first):
            path /= f"couplingsID_{build_hashed_id(self.compound.couplings)}"

        return path

    def effective_compound(self, multiplier: float) -> CompoundEnsemble:
        with np.errstate(over="ignore", invalid="ignore"):
            couplings = multiplier * self.compound.couplings
        if not np.all(np.isfinite(couplings)):
            raise ValueError("Effective coupling amplitudes must be finite.")
        couplings.flags.writeable = False
        return attrs.evolve(self.compound, couplings=couplings)
