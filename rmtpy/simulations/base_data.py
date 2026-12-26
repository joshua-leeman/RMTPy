from copy import deepcopy
from typing import ClassVar, cast

import attrs
import numpy as np

from ..conversion import AttrsFields
from .enums import UnfoldingTypes

DEFAULT_UNFOLDING_TYPE: str = UnfoldingTypes.RAW.value

DEFAULT_DATA_FILE_NAME: str = "data"
DATA_FILE_NAME_ALIAS: str = "file_name"


def _validate_polynomial_degree(data: Data, _: object, degree: int | None) -> None:
    if (data.unfolding == "variate") != (degree is not None):
        raise ValueError("Only variate unfolding requires a polynomial degree.")


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class Data:
    _statistics: ClassVar[tuple[str, ...]] = ()

    realizs: int = attrs.field(
        default=0,
        validator=(attrs.validators.instance_of(int), attrs.validators.ge(0)),
        repr=False,
    )

    unfolding: str = attrs.field(
        default=DEFAULT_UNFOLDING_TYPE,
        validator=attrs.validators.in_(UnfoldingTypes),
    )
    polynomial_degree: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            (
                attrs.validators.instance_of(int),
                attrs.validators.ge(1),
                _validate_polynomial_degree,
            ),
        ),
    )

    statistics_computed: bool = attrs.field(
        default=False,
        init=False,
        repr=False,
    )

    file_name: str = attrs.field(
        default=DEFAULT_DATA_FILE_NAME,
        converter=str,
        alias=DATA_FILE_NAME_ALIAS,
    )
    output_subdirectory: str = attrs.field(
        default="",
        validator=attrs.validators.matches_re(r"[A-Za-z0-9_]*\Z"),
    )

    def __deepcopy__(self, memo: dict[int, object]) -> Data:
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for field in cast(AttrsFields, attrs.fields(type(self))):
            value = cast(object, getattr(self, field.name))
            cloned = deepcopy(value, memo)
            if isinstance(value, np.ndarray):
                cast(np.ndarray, cloned).flags.writeable = value.flags.writeable
            object.__setattr__(copied, field.name, cloned)

        return copied

    def add_data_contribution(self, contribution: Data, /) -> None:
        object.__setattr__(self, "realizs", self.realizs + contribution.realizs)
        self._invalidate_statistics()

    def validate_contribution(self, contribution: Data, /) -> None:
        if type(contribution) is not type(self):
            raise TypeError(
                f"Cannot add `{type(contribution).__name__}` to "
                + f"`{type(self).__name__}`.",
            )
        if (
            contribution.unfolding != self.unfolding
            or contribution.polynomial_degree != self.polynomial_degree
        ):
            raise ValueError(
                f"Data contribution `{type(contribution).__name__}` is incompatible."
            )

    def reset_statistics(self) -> None:
        object.__setattr__(self, "statistics_computed", False)
        if hasattr(self, "theory_computed"):
            object.__setattr__(self, "theory_computed", False)

    def compute_statistics(self) -> None:
        object.__setattr__(self, "statistics_computed", True)

    def restore(self, saved_data: Data, /) -> None:
        self.validate_contribution(saved_data)
        attrs.validate(saved_data)
        for field in cast(AttrsFields, attrs.fields(type(self))):
            saved_value = cast(object, getattr(saved_data, field.name))
            if not isinstance(saved_value, np.ndarray):
                object.__setattr__(self, field.name, saved_value)
            else:
                copied_value = saved_value.copy()
                copied_value.flags.writeable = saved_value.flags.writeable
                object.__setattr__(self, field.name, copied_value)

    def _invalidate_statistics(self) -> None:
        if self.statistics_computed:
            self.reset_statistics()
