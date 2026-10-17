import json
import math
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal, cast
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, SYK
from rmtpy.simulations import (
    PartialWidthsStatisticsSimulation,
    ResonanceStatisticsSimulation,
    SpectralStatisticsSimulation,
    TimeDelayStatisticsSimulation,
    TransmissionCoefficientsSimulation,
)

type ArchiveArray = np.ndarray[tuple[int, ...], np.dtype[np.generic]]
type FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]
type FloatVector = np.ndarray[tuple[int], np.dtype[np.floating]]


type RealCurve = np.ndarray[tuple[int], np.dtype[np.floating]]


type NumericArray = np.ndarray[
    tuple[int, ...], np.dtype[np.integer | np.floating | np.complexfloating]
]
type StatisticsSimulation = (
    SpectralStatisticsSimulation
    | ResonanceStatisticsSimulation
    | PartialWidthsStatisticsSimulation
    | TimeDelayStatisticsSimulation
    | TransmissionCoefficientsSimulation
)
type SimulationFamily = Literal[
    "spectral", "resonance", "widths", "delays", "transmission"
]

FAMILIES: tuple[SimulationFamily, ...] = (
    "spectral",
    "resonance",
    "widths",
    "delays",
    "transmission",
)


def as_energy_argument(value: object) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    return cast(np.ndarray[tuple[int], np.dtype[np.floating]], value)


def build_ensemble(*, max_degree: int = 0, seed: int = 123) -> GOE:
    return GOE(num_majoranas=4, max_spectral_polynomial_degree=max_degree, seed=seed)


def build_compound(*, max_degree: int = 0, seed: int = 123) -> CompoundEnsemble:
    return CompoundEnsemble(
        ensemble=build_ensemble(max_degree=max_degree, seed=seed),
        couplings=np.array([0.75, 1.25]),
    )


def build_simulation(
    family: SimulationFamily,
    *,
    source: Literal["GOE", "SYK"] = "GOE",
    seed: int = 123,
    realizs: int = 3,
    max_degree: int = 2,
    dtype: str = "complex128",
) -> StatisticsSimulation:
    ensemble = (
        SYK(
            num_majoranas=8,
            q=4,
            seed=seed,
            dtype=dtype,
            max_spectral_polynomial_degree=max_degree,
        )
        if source == "SYK"
        else GOE(
            num_majoranas=8,
            seed=seed,
            dtype=dtype,
            max_spectral_polynomial_degree=max_degree,
        )
    )
    if family == "spectral":
        return SpectralStatisticsSimulation(ensemble=ensemble, realizs=realizs)

    compound = (
        SYKCompoundEnsemble(ensemble=ensemble, num_free_complex_fermions=2)
        if isinstance(ensemble, SYK)
        else CompoundEnsemble(ensemble=ensemble)
    )
    if family == "resonance":
        return ResonanceStatisticsSimulation(compound=compound, realizs=realizs)
    if family == "widths":
        return PartialWidthsStatisticsSimulation(
            compound=compound, width_indices=((0, 0), (0,)), realizs=realizs
        )
    if family == "delays":
        return TimeDelayStatisticsSimulation(
            compound=compound, energies=np.array([-0.25, 0.25]), realizs=realizs
        )

    return TransmissionCoefficientsSimulation(
        compound=compound, channel_indices=(1, 0), realizs=realizs
    )


def simulation_ensemble(simulation: StatisticsSimulation) -> GOE | SYK:
    ensemble = (
        simulation.ensemble
        if isinstance(simulation, SpectralStatisticsSimulation)
        else simulation.compound.ensemble
    )
    return cast(GOE | SYK, ensemble)


@contextmanager
def no_sampling() -> Iterator[None]:
    with ExitStack() as stack:
        for cls in (GOE, SYK):
            for method in (
                "generate_matrix",
                "matrix_stream",
                "eigvals_stream",
                "eigsys_stream",
            ):
                _ = stack.enter_context(
                    patch.object(
                        cls, method, side_effect=AssertionError("Unexpected sampling.")
                    )
                )
        yield


def bounded_test_matrix(
    matrix: FloatArray | ComplexArray,
    real_dtype: type[np.floating],
    std_dev: float,
    rng: np.random.Generator,
) -> None:
    del real_dtype
    radius = 2 * std_dev * math.sqrt(len(matrix))
    matrix.fill(0.0)
    diagonal = radius * rng.uniform(-0.005, 0.005)
    off_diagonal = radius * rng.uniform(0.49, 0.51)
    indices = np.arange(len(matrix))
    matrix[indices, indices] = diagonal
    matrix[indices[:-1], indices[1:]] = off_diagonal
    matrix[indices[1:], indices[:-1]] = off_diagonal


def archive_fields(path: Path, /) -> dict[str, ArchiveArray]:
    with cast(np.lib.npyio.NpzFile, np.load(path, allow_pickle=False)) as archive:
        return {name: cast(ArchiveArray, archive[name]) for name in archive.files}


def json_mapping(text: str, /) -> dict[str, object]:
    value = cast(object, json.loads(text))
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object.")

    return cast(dict[str, object], value)


def manifest_section(
    mapping: Mapping[str, object],
    *keys: str,
) -> dict[str, object]:
    for key in keys:
        value = mapping[key]
        if not isinstance(value, dict):
            raise TypeError(f"Expected a mapping at `{key}`.")

        mapping = cast(dict[str, object], value)

    return cast(dict[str, object], mapping)


def histogram_counts(
    samples: tuple[np.ndarray[tuple[int], np.dtype[np.floating]], ...],
    *,
    bins: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    counts = np.zeros(len(bins) - 1, dtype=np.int64)
    for sample in samples:
        indices = np.searchsorted(bins, sample, side="right") - 1
        valid = (indices >= 0) & (indices < len(counts))
        np.add.at(counts, indices[valid], 1)

    return counts
