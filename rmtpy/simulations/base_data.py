import math
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import ClassVar, SupportsIndex, cast, get_args, get_type_hints, override

import attrs
import numpy as np

from ..conversion import AttrsFields
from ..serialization import import_rmtpy_object, numpy_savez_serializer
from .enums import UnfoldingTypes

MODULE_KEY: str = "__module__"

QUALNAME_KEY: str = "__qualname__"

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

    @classmethod
    def load[DataType: Data](cls: type[DataType], path: str | Path, /) -> DataType:
        path = Path(path)
        if path.is_dir():
            path /= f"{path.name}_data.npz"
        if path.suffix != ".npz" or not path.is_file():
            raise ValueError(f"Data archive `{path}` is malformed.")

        with cast(np.lib.npyio.NpzFile, np.load(path, allow_pickle=False)) as saved_data:
            if MODULE_KEY not in saved_data.files or QUALNAME_KEY not in saved_data.files:
                raise ValueError("Saved data class is missing.")

            module_name = cast(str, saved_data[MODULE_KEY].item())
            qualname = cast(str, saved_data[QUALNAME_KEY].item())
            loaded_data_cls = import_rmtpy_object(qualname, module_name=module_name)
            if (
                not isinstance(loaded_data_cls, type)
                or not issubclass(loaded_data_cls, Data)
                or cls not in loaded_data_cls.__mro__
            ):
                raise TypeError(f"`{cls.__name__}` cannot load `{qualname}`.")

            data_fields = cast(AttrsFields, attrs.fields(loaded_data_cls))
            data_field_names = {field.name for field in data_fields}
            archive_fields = set(saved_data.files)
            if archive_fields != data_field_names | {MODULE_KEY, QUALNAME_KEY}:
                raise ValueError(
                    "Saved data fields do not match the required structure; rerun the simulation: "
                    + f"missing={tuple(data_field_names - archive_fields)}, "
                    + f"unexpected={tuple(archive_fields - data_field_names - {MODULE_KEY, QUALNAME_KEY})}.",
                )

            data_annotations = get_type_hints(loaded_data_cls)
            loaded_data_field_values: dict[str, object] = {}
            for field in data_fields:
                array = saved_data[field.name]
                value = cast(object, array.item()) if array.ndim == 0 else array
                if (
                    isinstance(value, float)
                    and math.isnan(value)
                    and (type(None) in get_args(data_annotations[field.name]))
                ):
                    value = None
                loaded_data_field_values[field.name] = value

        data_factory = cast(Callable[..., Data], loaded_data_cls)
        data_arguments = {
            cast(str, field.alias): loaded_data_field_values[field.name]
            for field in data_fields
            if field.init
        }
        data = data_factory(**data_arguments)

        for field in data_fields:
            if field.init:
                continue

            loaded_field_value = loaded_data_field_values[field.name]

            default_field_value = cast(object, getattr(data, field.name))
            if isinstance(default_field_value, np.ndarray):
                if not isinstance(loaded_field_value, np.ndarray):
                    raise ValueError(f"Field '{field.name}' must be a NumPy array.")

                if loaded_field_value.shape != default_field_value.shape:
                    raise ValueError(f"Invalid shape for field '{field.name}'.")

                if loaded_field_value.dtype.kind != default_field_value.dtype.kind:
                    raise ValueError(f"Invalid dtype for field '{field.name}'.")

                if np.any(np.isinf(loaded_field_value)):
                    raise ValueError(f"Field '{field.name}' contains infinite values.")

                arrays_are_equal = np.array_equal(loaded_field_value, default_field_value)
                if field.name not in data._statistics and not arrays_are_equal:
                    raise ValueError(f"Saved ndnarray '{field.name}' is inconsistent.")

            object.__setattr__(data, field.name, loaded_field_value)

        attrs.validate(data)
        return cast(DataType, data)

    @property
    def to_path(self) -> Path:
        return (
            Path(self.output_subdirectory) / self.file_name / f"{self.file_name}_data.npz"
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

    @override
    def __reduce_ex__(
        self,
        _protocol: SupportsIndex,
    ) -> tuple[Callable[..., object], tuple[object, ...]]:
        state = {
            field.name: cast(object, getattr(self, field.name))
            for field in cast(AttrsFields, attrs.fields(type(self)))
        }
        read_only_arrays = tuple(
            name
            for name, value in state.items()
            if isinstance(value, np.ndarray) and not value.flags.writeable
        )

        pickling_metadata = (type(self), state, read_only_arrays)
        return restore_pickled_data, pickling_metadata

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

    def save(self, *, directory: str | Path | None = None) -> None:
        path = self.to_path if directory is None else Path(directory) / self.to_path
        self._save_archive(path)

    def _invalidate_statistics(self) -> None:
        if self.statistics_computed:
            self.reset_statistics()

    def _save_archive(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = cast(
            dict[str, np.ndarray],
            attrs.asdict(self, value_serializer=numpy_savez_serializer),
        )
        payload[MODULE_KEY] = np.array(type(self).__module__)
        payload[QUALNAME_KEY] = np.array(type(self).__qualname__)
        np.savez_compressed(path, allow_pickle=False, **payload)


def restore_pickled_data(
    data_type: type[Data],
    state: dict[str, object],
    read_only_arrays: tuple[str, ...],
) -> Data:
    data = data_type.__new__(data_type)
    for name, value in state.items():
        object.__setattr__(data, name, value)
    for name in read_only_arrays:
        cast(np.ndarray, getattr(data, name)).flags.writeable = False
    return data
