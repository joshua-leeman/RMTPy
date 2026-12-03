from collections.abc import Iterator
from contextvars import ContextVar
from copy import deepcopy
from datetime import UTC, datetime
from time import perf_counter
from typing import Protocol, cast

import attrs
import numpy as np

from .base_data import Data

_FORCE_THEORY: ContextVar[bool] = ContextVar("rmtpy_force_theory", default=False)

TRANSMISSION_FIELDS: frozenset[str] = frozenset(
    {
        "theory_mean_s",
        "theory_mean_scattering_amplitude",
        "theory_mean_scattering_amplitudes",
        "theory_transmission_coefficients",
        "theory_transmission_diagnostics",
        "theory_total_transmission",
        "theory_weisskopf_estimate",
        "theory_diagnostics",
        "theory_model_identifier",
        "theory_backend",
        "theory_reference_energy",
    }
)


class _TheoryManifest(Protocol):
    @property
    def execution(self) -> dict[str, object]: ...


class TheoryRun(Protocol):
    @property
    def manifest(self) -> object: ...
    def __iter__(self) -> Iterator[Data]: ...
    def _theory_data(self) -> tuple[Data, ...]: ...
    def _transmission_theory_data(self) -> tuple[Data, ...]: ...


class _ComputingTheoryRun(TheoryRun, Protocol):
    @property
    def compute_theory(self) -> bool: ...
    def _compute_theory(self) -> None: ...


class _ComputingTransmissionRun(TheoryRun, Protocol):
    def _compute_transmission_theory(self) -> None: ...


def reuse_theory_allowed() -> bool:
    return not _FORCE_THEORY.get()


def _copy_theory_fields(target: Data, source: Data, fields: tuple[str, ...]) -> None:
    for name in fields:
        value = getattr(source, name)
        if isinstance(value, np.ndarray):
            getattr(target, name)[:] = value
        else:
            object.__setattr__(target, name, deepcopy(value))


def transmission_fields(data: Data) -> tuple[str, ...]:
    return tuple(
        field.name
        for field in attrs.fields(type(data))
        if field.name in TRANSMISSION_FIELDS
    )


def _transmission_flag(data: Data) -> str:
    return (
        "transmission_theory_computed"
        if hasattr(data, "transmission_theory_computed")
        else "theory_computed"
    )


def prepare_transmission_theory(
    simulation: TheoryRun, *, source: TheoryRun | None = None
) -> None:
    if not callable(getattr(simulation, "_compute_transmission_theory", None)):
        return
    execution = _execution(simulation)
    data_items = simulation._transmission_theory_data()
    if execution.get("transmission_theory_status") == "complete":
        return
    start = perf_counter()
    if source is None:
        cast(_ComputingTransmissionRun, simulation)._compute_transmission_theory()
    else:
        saved = {data.to_path: data for data in source._transmission_theory_data()}
        for data in data_items:
            reference = saved[data.to_path]
            if not getattr(reference, _transmission_flag(reference)):
                raise ValueError(
                    "A completed transmission reference is required for aggregation."
                )
            _copy_theory_fields(data, reference, transmission_fields(data))
    for data in data_items:
        object.__setattr__(data, _transmission_flag(data), True)
    execution.update(
        transmission_theory_status="complete",
        transmission_theory_completed_at=_execution(source).get(
            "transmission_theory_completed_at"
        )
        if source is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        transmission_theory_seconds=perf_counter() - start if source is None else 0.0,
        transmission_theory_reused=source is not None,
    )


def validate_transmission_contribution(target: TheoryRun, source: TheoryRun) -> None:
    if not callable(getattr(target, "_compute_transmission_theory", None)):
        return
    left = {data.to_path: data for data in target._transmission_theory_data()}
    for data in source._transmission_theory_data():
        reference = left[data.to_path]
        for name in transmission_fields(data):
            a, b = getattr(reference, name), getattr(data, name)
            equal = (
                np.array_equal(a, b, equal_nan=True)
                if isinstance(a, np.ndarray)
                else a == b
            )
            if not equal:
                raise ValueError(
                    "Cannot aggregate different transmission theory references."
                )


def _execution(simulation: TheoryRun) -> dict[str, object]:
    return cast(_TheoryManifest, simulation.manifest).execution


def supports_theory(simulation: TheoryRun) -> bool:
    return callable(getattr(simulation, "_compute_theory", None))


def theory_is_complete(simulation: TheoryRun) -> bool:
    return _execution(simulation).get("theory_status") == "complete" and all(
        getattr(data, "theory_computed", False) for data in simulation._theory_data()
    )


def validate_theory_state(simulation: TheoryRun) -> None:
    if not supports_theory(simulation):
        return
    status = _execution(simulation).get("theory_status")
    from .transmission_coefficients.transmission_prediction import MODEL_IDENTIFIER

    if callable(getattr(simulation, "_compute_transmission_theory", None)) and (
        _execution(simulation).get("transmission_theory_status") != "complete"
        or any(
            not getattr(data, _transmission_flag(data))
            or getattr(data, "theory_model_identifier", MODEL_IDENTIFIER)
            != MODEL_IDENTIFIER
            or any(
                not np.isfinite(getattr(data, name)).all()
                for name in transmission_fields(data)
                if isinstance(getattr(data, name), np.ndarray)
            )
            for data in simulation._transmission_theory_data()
        )
    ):
        raise ValueError(
            "Saved transmission references are incomplete or incompatible; rerun the simulation."
        )

    if any(
        getattr(data, "theory_model_identifier", "pending")
        not in ("pending", MODEL_IDENTIFIER)
        for data in simulation._theory_data()
    ):
        raise ValueError(
            "Saved transmission theory uses an older model; rerun the simulation."
        )
    if status not in ("pending", "complete") or any(
        getattr(data, "theory_computed", None) != (status == "complete")
        for data in simulation._theory_data()
    ):
        raise ValueError("Saved theory status does not match the data archives.")


def theory_fields(data: Data) -> tuple[str, ...]:
    return tuple(
        field.name
        for field in attrs.fields(type(data))
        if field.name.startswith(("theory_", "ericson_"))
        and field.name not in TRANSMISSION_FIELDS
        and field.name != "theory_computed"
        and (
            not field.init
            or field.name in data._statistics
            or field.name.endswith("messages")
            or field.name == "theory_inner_order"
        )
    )


def compute_theory_now(simulation: TheoryRun, *, force: bool = False) -> None:
    if not supports_theory(simulation):
        raise TypeError("This simulation does not support deferred theory.")
    prepare_transmission_theory(simulation)
    execution = _execution(simulation)
    execution.pop("theory_source_seconds", None)
    start = perf_counter()
    token = _FORCE_THEORY.set(force)
    try:
        cast(_ComputingTheoryRun, simulation)._compute_theory()
    finally:
        _FORCE_THEORY.reset(token)
    for data in simulation._theory_data():
        object.__setattr__(data, "theory_computed", True)
    execution.update(
        theory_status="complete",
        theory_completed_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        theory_seconds=perf_counter() - start,
        theory_reused=False,
    )


def finalize_theory(simulation: TheoryRun, *, source: TheoryRun | None = None) -> None:
    prepare_transmission_theory(simulation, source=source)
    execution = _execution(simulation)
    if source is not None and theory_is_complete(source):
        saved = {data.to_path: data for data in source._theory_data()}
        for data in simulation._theory_data():
            reference = saved[data.to_path]
            _copy_theory_fields(data, reference, theory_fields(data))
            object.__setattr__(data, "theory_computed", True)
        source_execution = _execution(source)
        execution.update(
            theory_status="complete",
            theory_completed_at=source_execution["theory_completed_at"],
            theory_seconds=0.0,
            theory_reused=True,
            theory_source_seconds=source_execution.get(
                "theory_source_seconds", source_execution.get("theory_seconds", 0.0)
            ),
        )
    elif cast(_ComputingTheoryRun, simulation).compute_theory:
        compute_theory_now(simulation)
    else:
        for data in simulation._theory_data():
            object.__setattr__(data, "theory_computed", False)
        execution.update(
            theory_status="pending",
            theory_completed_at=None,
            theory_seconds=0.0,
            theory_reused=False,
        )
