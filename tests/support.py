import json
import math
import unittest
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal, TypedDict, Unpack, cast
from unittest.mock import patch

import attrs
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D

from rmtpy.compounds import CompoundEnsemble, SYKCompoundEnsemble
from rmtpy.conversion import AttrsFields
from rmtpy.ensembles import GOE, SYK, ManyBodyEnsemble
from rmtpy.simulations import (
    CDOEstimateSimulation,
    PartialWidthsStatisticsSimulation,
    ResonanceStatisticsSimulation,
    ScatteringCorrelationsSimulation,
    SpectralStatisticsSimulation,
    TimeDelayStatisticsSimulation,
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.base_data import Data
from tests.cdo_support import reference_for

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
    | CDOEstimateSimulation
    | ScatteringCorrelationsSimulation
)
type SimulationFamily = Literal[
    "spectral", "resonance", "widths", "delays", "transmission", "cdo", "correlations"
]

FAMILIES: tuple[SimulationFamily, ...] = (
    "spectral",
    "resonance",
    "widths",
    "delays",
    "transmission",
    "cdo",
    "correlations",
)


class ResonanceSettings(TypedDict, total=False):
    compute_theory: bool
    center_energy: float | None
    epsilon_over_d: FloatVector
    theory_epsilon_over_d: FloatVector | None
    theory_inner_order: int


def assert_errorbar(value: object) -> ErrorbarContainer:
    if not isinstance(value, ErrorbarContainer):
        raise AssertionError(f"Expected error bars, got {type(value).__name__}.")
    return value


def assert_line(value: object) -> Line2D:
    if not isinstance(value, Line2D):
        raise AssertionError(f"Expected a plotted line, got {type(value).__name__}.")
    return value


def as_energy_argument(value: object) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    return cast(np.ndarray[tuple[int], np.dtype[np.floating]], value)


def build_ensemble(*, max_degree: int = 0, seed: int = 123) -> GOE:
    return GOE(num_majoranas=4, max_spectral_polynomial_degree=max_degree, seed=seed)


def build_compound(*, max_degree: int = 0, seed: int = 123) -> CompoundEnsemble:
    return CompoundEnsemble(
        num_free_complex_fermions=1,
        ensemble=build_ensemble(max_degree=max_degree, seed=seed),
        couplings=np.array([0.75, 1.25]),
    )


def build_resonance_simulation(
    *, compound: CompoundEnsemble, realizs: int, **options: Unpack[ResonanceSettings]
) -> ResonanceStatisticsSimulation:
    settings: ResonanceSettings = {
        "compute_theory": False,
        "epsilon_over_d": np.array([-0.4, 0.0, 0.4]),
        "theory_epsilon_over_d": np.array([-0.4, 0.0, 0.4]),
        "theory_inner_order": 16,
    }
    settings.update(options)
    return ResonanceStatisticsSimulation(
        compound=compound,
        realizs=realizs,
        **settings,
    )


def build_simulation(
    family: SimulationFamily,
    *,
    source: Literal["GOE", "SYK"] = "GOE",
    seed: int = 123,
    realizs: int = 3,
    max_degree: int = 2,
    dtype: str = "complex128",
    coupling_multipliers: tuple[float, ...] = (1.0,),
) -> StatisticsSimulation:
    ensemble = (
        SYK(
            num_majoranas=8,
            q=4,
            seed=seed,
            dtype=dtype,
            is_even_parity=family not in ("correlations", "transmission"),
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
    if family == "cdo":
        return CDOEstimateSimulation(
            ensemble=ensemble,
            realizs=realizs,
            spectral_reference=reference_for(ensemble),
            initial_state_index=1,
            coherence_indices=((0, 1), (1, 0), (0, 1)),
        )

    compound = (
        SYKCompoundEnsemble(
            ensemble=ensemble,
            num_free_complex_fermions=1
            if family in ("correlations", "transmission")
            else 2,
        )
        if isinstance(ensemble, SYK)
        else CompoundEnsemble(num_free_complex_fermions=1, ensemble=ensemble)
    )
    if family == "resonance":
        simulation = build_resonance_simulation(compound=compound, realizs=realizs)
        simulation.use_weisskopf_reference(resonance_reference_for(compound))
        return simulation
    if family == "widths":
        return PartialWidthsStatisticsSimulation(
            compound=compound, width_indices=((0, 0), (0,)), realizs=realizs
        )
    if family == "delays":
        return TimeDelayStatisticsSimulation(
            coupling_multipliers=coupling_multipliers,
            compound=compound,
            energies=np.array([-0.25, 0.25]),
            realizs=realizs,
        )
    if family == "correlations":
        return ScatteringCorrelationsSimulation(
            compound=compound,
            realizs=realizs,
            coupling_multipliers=coupling_multipliers,
            correlation_indices=((0, 0, 0, 0), (0, 1, 0, 1)),
            epsilon_over_gamma_w=np.array([0.0, 0.5, 1.0]),
            theory_epsilon_over_gamma_w=np.linspace(0, 1, 5),
            theory_inner_order=8,
            absorption=0.2,
            jackknife_blocks=3,
        )

    return TransmissionCoefficientsSimulation(
        correlation_indices=((0, 0, 0, 0),),
        coupling_multipliers=coupling_multipliers,
        compound=compound,
        channel_indices=(1, 0),
        realizs=realizs,
    )


def simulation_ensemble(simulation: StatisticsSimulation) -> GOE | SYK:
    return cast(GOE | SYK, simulation._rmg)


def assert_data_equal(test: unittest.TestCase, original: Data, restored: Data) -> None:
    test.assertIs(type(restored), type(original))
    for field in cast(AttrsFields, attrs.fields(type(original))):
        np.testing.assert_array_equal(
            cast(object, getattr(restored, field.name)),
            cast(object, getattr(original, field.name)),
            err_msg=field.name,
        )


class PlotTestCase(unittest.TestCase):
    def setUp(self) -> None:
        backend = matplotlib.get_backend()
        plt.switch_backend("Agg")
        self.addCleanup(plt.switch_backend, backend)
        self.enterContext(
            matplotlib.rc_context({"text.usetex": False, "font.family": "DejaVu Sans"})
        )
        self.enterContext(patch("rmtpy.simulations.base_plot._configure_matplotlib"))
        self.addCleanup(plt.close, "all")


@contextmanager
def no_references() -> Iterator[None]:
    """Forbid deferrable integrations; transmission references remain mandatory."""
    from rmtpy.scattering import VWZ, EricsonCorrelation, GUECorrelation

    with ExitStack() as stack:
        for cls in (VWZ, GUECorrelation, EricsonCorrelation):
            for method in ("correlation", "correlations", "wigner_delay_correlations"):
                stack.enter_context(
                    patch.object(
                        cls, method, side_effect=AssertionError("Unexpected integration.")
                    )
                )
        for name in ("cdo_estimate.cdo_estimate_simulation.load_spectral_reference",):
            stack.enter_context(
                patch(
                    "rmtpy.simulations." + name,
                    side_effect=AssertionError("Unexpected reference calculation."),
                )
            )
        yield


@contextmanager
def no_sampling() -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(
            patch("rmtpy.draws.draw", side_effect=AssertionError("Unexpected draw."))
        )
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


def assert_observed_draws(test, simulation, observed):
    (sequence,) = simulation.manifest.rng["sequences"]
    test.assertEqual(simulation.manifest.rng["failures"], [])
    test.assertEqual(
        [
            (row["index"], tuple(row["key"]), row["fingerprint"])
            for row in sequence["draws"]
        ],
        [(draw.index, draw.key, draw.fingerprint) for draw in observed],
    )


def inject_stream(owner, method, *, return_value):
    original = getattr(owner, method)

    def substitute(source, *args, **kwargs):
        samples = original(source, *args, **kwargs)
        for _, replacement in zip(samples, return_value, strict=True):
            yield replacement

    return patch.object(owner, method, autospec=True, side_effect=substitute)


@contextmanager
def fake_scattering_stream(*, return_value):
    from rmtpy.compounds._scattering import ReactionMatrixWorkspace, ScatteringWorkspace

    current = []

    original = ManyBodyEnsemble.eigsys_stream

    def eigensystems(ensemble, *args, **kwargs):
        draws = original(ensemble, *args, **kwargs)
        for eigensystem, (matrices, _) in zip(draws, return_value, strict=True):
            current[:] = [matrices]
            yield eigensystem

    with (
        patch.object(
            ManyBodyEnsemble, "eigsys_stream", autospec=True, side_effect=eigensystems
        ) as stream,
        patch.object(
            ReactionMatrixWorkspace, "evaluate", side_effect=lambda *_: current[0]
        ),
        patch.object(
            ScatteringWorkspace,
            "scattering",
            side_effect=lambda reaction, *_: reaction,
        ),
    ):
        yield stream


@contextmanager
def fake_delay_stream(*, return_value):
    from rmtpy.compounds._scattering import ScatteringWorkspace

    pairs = ((delays, np.empty(0), eigenvalues) for delays, eigenvalues in return_value)
    with (
        patch.object(
            CompoundEnsemble, "reaction_matrix_pair_stream", return_value=pairs
        ) as stream,
        patch.object(
            ScatteringWorkspace,
            "delays",
            side_effect=lambda reaction, *_: reaction,
        ),
    ):
        yield stream


def assert_coefficient_histograms(test, histograms, coefficients) -> None:
    for degree, histogram in enumerate(histograms, start=1):
        samples = np.asarray([values[degree] for values in coefficients])
        test.assertEqual(histogram.realizs, len(samples))
        np.testing.assert_array_equal(
            histogram.counts, histogram_counts((samples,), bins=histogram.bins)
        )
        test.assertEqual(
            histogram.underflow, np.count_nonzero(samples < histogram.bins[0])
        )
        test.assertEqual(
            histogram.overflow, np.count_nonzero(samples >= histogram.bins[-1])
        )
        test.assertEqual(
            histogram.counts.sum() + histogram.underflow + histogram.overflow,
            len(samples),
        )
        test.assertAlmostEqual(
            np.sum(histogram.histogram * np.diff(histogram.bins)),
            float(bool(histogram.counts.sum())),
        )


def resonance_reference_for(compound):
    """Cheap deterministic prerequisite for tests of sampling and persistence.

    Dedicated Weisskopf tests exercise the real solver and adaptive refinement.
    """
    from rmtpy.simulations.raw_transmission_theory import RawTransmissionTheory
    from rmtpy.simulations.resonance_statistics.weisskopf_reference import (
        WeisskopfReference,
    )
    from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
        DIAGNOSTIC_COLUMNS,
        TransmissionPrediction,
    )

    def predict(*, compound, energies):
        channels, points = compound.num_open_channels, len(energies)
        values = np.full((channels, points), 0.6)
        return TransmissionPrediction(
            transmission_coefficients=values,
            mean_scattering_amplitudes=np.sqrt(1 - values).astype(complex),
            diagnostics=np.zeros((points, len(DIAGNOSTIC_COLUMNS))),
            backend="test-fixture",
        )

    return WeisskopfReference.compute(
        compound,
        initial_energies=RawTransmissionTheory.create(compound).theory_energies,
        solver=predict,
    )
