from enum import StrEnum


class FunctionalStringEnum(StrEnum):
    @classmethod
    def has_value(cls, value: object, /) -> bool:
        return value in cls._value2member_map_

    @classmethod
    def to_tuple(cls) -> tuple[str, ...]:
        return tuple(member.value for member in cls)


class UnfoldingTypes(FunctionalStringEnum):
    RAW = "raw"
    WEIGHT = "weight"
    VARIATE = "variate"


class ExecutionState(FunctionalStringEnum):
    NEW = "new"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
