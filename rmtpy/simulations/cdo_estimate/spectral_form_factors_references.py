import logging
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Literal, cast

import attrs
import numpy as np

from ...conversion import SourceDict
from ...ensembles import ManyBodyEnsemble, PoissonEnsemble, SachdevYeKitaevEnsemble
from ...serialization import json_value, unwrap_json_value
from ...universal import wigner_dyson_sff
from ...validators import validate_array
from ..base_simulation import MANIFEST_FILE_NAME, SimulationManifest
from ..enums import ExecutionState
from ..form_factors import FormFactorsData
from ..spectral_statistics import SpectralStatisticsSimulation
from .cdo_estimate.cdo_estimate_data import CDOEstimateData, CDOFormFactor, RealSeries

type UnfoldingKey = tuple[str, int | None]

LOGGER = logging.getLogger(__name__)
ANALYTIC_REFERENCE_CLASSES: tuple[tuple[Literal["GOE", "GUE", "GSE"], int], ...] = (
    ("GOE", 1),
    ("GUE", 2),
    ("GSE", 4),
)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SpectralReference:
    label: str
    dyson_index: int
    directory: Path = attrs.field(converter=Path)
    configuration: dict[str, object] = attrs.field(converter=deepcopy, repr=False)
    unfoldings: tuple[UnfoldingKey, ...] = attrs.field(converter=tuple)
    form_factors: dict[UnfoldingKey, FormFactorsData] = attrs.field(
        factory=dict, init=False, repr=False
    )

    @classmethod
    def create(
        cls,
        source: SpectralReference | SourceDict | str | Path,
        /,
        *,
        ensemble: ManyBodyEnsemble | None = None,
    ) -> SpectralReference:
        if isinstance(source, str | Path):
            if ensemble is None:
                raise ValueError("Resolving a spectral directory requires an ensemble.")
            return load_spectral_reference(directory=source, ensemble=ensemble)
        if isinstance(source, dict):
            if source.get("type") != cls.__name__:
                raise ValueError("Invalid spectral-reference type.")
            parameters = cast(dict[str, object], source["parameters"])
            factory = cast(Callable[..., SpectralReference], cls)
            source = factory(**parameters)
        if not isinstance(source, cls):
            raise TypeError(
                "`spectral_reference` must be a directory or SpectralReference."
            )
        if (
            (
                ensemble is not None
                and (
                    source.configuration != _physical_configuration(ensemble)
                    or source.dyson_index != ensemble.dyson_index
                )
            )
            or len(set(source.unfoldings)) != len(source.unfoldings)
            or not {("raw", None), ("weight", None)} <= set(source.unfoldings)
        ):
            raise ValueError(
                "Spectral-reference configuration or unfolding layout is incompatible."
            )

        return source


def _physical_configuration(ensemble: ManyBodyEnsemble) -> dict[str, object]:
    configuration = cast(dict[str, object], json_value(ensemble))
    parameters = dict(cast(dict[str, object], configuration["parameters"]))
    for name in ("seed", "stream", "dtype", "max_spectral_polynomial_degree"):
        _ = parameters.pop(name, None)
    if isinstance(ensemble, PoissonEnsemble):
        _ = parameters.pop("eigvec_ensemble_flag", None)

    return {"type": configuration["type"], "parameters": parameters}


def prepare_cdo_form_factors(
    data: CDOEstimateData,
    reference: SpectralReference,
    /,
    *,
    spectral_radius: float,
) -> tuple[CDOFormFactor, ...]:
    label, dyson_index = reference.label, reference.dyson_index
    directory = str(reference.directory)
    available = reference.form_factors
    key = (data.unfolding, data.polynomial_degree)
    if key not in available:
        raise ValueError(f"Spectral variant {key!r} is missing in `{directory}`.")
    form_factors = available[key]
    if (
        not form_factors.statistics_computed
        or form_factors.gaussian_window_width is not None
        or form_factors.dimension != data.dimension
        or form_factors.degeneracy != data.degeneracy
    ):
        raise ValueError(f"Spectral reference `{directory}` is incompatible.")
    source_times, target_times = form_factors.times, data.times
    if data.unfolding == "raw":
        source_times = source_times / form_factors.scale
        target_times = target_times / data.scale
    if source_times.shape != target_times.shape or not np.allclose(
        source_times, target_times, rtol=1e-12, atol=0
    ):
        raise ValueError(f"Spectral time grid in `{directory}` does not match.")
    validate_array(form_factors.form_factor, shape=data.times.shape, dtype=np.floating)
    validate_array(
        form_factors.form_factor_standard_error,
        shape=data.times.shape,
        dtype=np.floating,
        allow_nan=True,
    )
    if np.any(form_factors.form_factor_standard_error < 0):
        raise ValueError("Spectral standard errors must be nonnegative.")

    return (
        CDOFormFactor(
            role="ensemble",
            label=label,
            dyson_index=dyson_index,
            form_factor=form_factors.degeneracy * form_factors.form_factor,
            standard_error=form_factors.degeneracy
            * form_factors.form_factor_standard_error,
        ),
        *prepare_analytic_form_factors(data, spectral_radius=spectral_radius),
    )


def prepare_analytic_form_factors(
    data: CDOEstimateData, *, spectral_radius: float
) -> tuple[CDOFormFactor, ...]:
    return tuple(
        CDOFormFactor(
            role=role,
            label=f"{role} (analytic)",
            dyson_index=beta,
            form_factor=cast(
                RealSeries,
                wigner_dyson_sff(
                    data.times,
                    dyson_index=beta,
                    dimension=data.dimension,
                    spectral_radius=spectral_radius if data.unfolding == "raw" else None,
                ),
            ),
            standard_error=np.zeros_like(data.times),
        )
        for role, beta in ANALYTIC_REFERENCE_CLASSES
    )


def load_spectral_reference(
    *, directory: str | Path, ensemble: ManyBodyEnsemble
) -> SpectralReference:
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(
            f"Spectral-statistics superdirectory `{directory}` is malformed."
        )

    candidates: list[tuple[int, str, str, Path]] = []
    expected_configuration = _physical_configuration(ensemble)
    for manifest_path in sorted(directory.rglob(MANIFEST_FILE_NAME)):
        try:
            manifest = SimulationManifest.create_manifest_from_path(manifest_path)
            if manifest.configuration["type"] != SpectralStatisticsSimulation.__name__:
                continue
            if manifest.execution.get("execution_state") != ExecutionState.COMPLETE:
                continue
            parameters = cast(dict[str, object], manifest.configuration["parameters"])
            source = ManyBodyEnsemble.create(
                cast(SourceDict, unwrap_json_value(parameters["ensemble"]))
            )
            if _physical_configuration(source) != expected_configuration:
                continue
            realizs = parameters["realizs"]
            completion_time = manifest.execution.get("execution_time")
            if (
                not isinstance(realizs, int)
                or isinstance(realizs, bool)
                or realizs < 1
                or not isinstance(completion_time, str)
                or not completion_time
            ):
                raise ValueError("Invalid realization count or completion time.")
            candidates.append(
                (
                    realizs,
                    completion_time,
                    str(manifest_path.parent),
                    manifest_path.parent,
                )
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(
                f"Malformed spectral manifest `{manifest_path}`: {exc}"
            ) from exc

    if not candidates:
        raise ValueError(
            f"No completed matching input-ensemble spectral reference in `{directory}`."
        )
    realizs, _, _, selected_directory = max(candidates)
    try:
        simulation = SpectralStatisticsSimulation.load(selected_directory)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(
            f"Malformed spectral reference `{selected_directory}`: {exc}"
        ) from exc
    LOGGER.info(
        "Selected input-ensemble spectral reference: %s (%d realizations)",
        selected_directory,
        realizs,
    )
    source_ensemble = simulation.ensemble
    label = type(source_ensemble).initialism
    if isinstance(source_ensemble, SachdevYeKitaevEnsemble):
        label = rf"$\mathrm{{{label}}}_{{q={source_ensemble.q}}}$"
    form_factors = {
        (item.unfolding, item.polynomial_degree): item
        for item in simulation
        if isinstance(item, FormFactorsData) and item.gaussian_window_width is None
    }
    reference = SpectralReference(
        label=label,
        dyson_index=source_ensemble.dyson_index,
        directory=selected_directory,
        configuration=_physical_configuration(source_ensemble),
        unfoldings=tuple(form_factors),
    )
    object.__setattr__(reference, "form_factors", form_factors)
    return SpectralReference.create(reference, ensemble=ensemble)
