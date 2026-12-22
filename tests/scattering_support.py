from collections.abc import Generator, Iterable
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.compounds._scattering import ReactionMatrixWorkspace, ScatteringWorkspace
from rmtpy.compounds.base_compound import MatrixFloatFunction
from rmtpy.ensembles import GOE
from rmtpy.scattering import (
    VWZ,
    AccuracyStatus,
    ChannelIndices,
    ComplexSeries,
    CorrelationResult,
    GUECorrelation,
    RealSeries,
)
from rmtpy.simulations import ScatteringCorrelationsSimulation
from rmtpy.simulations.scattering_correlations import ScatteringCorrelationsData
from tests.support import inject_stream


def build_scattering_simulation(
    *,
    realizs: int = 7,
    seed: int = 123,
    indices: tuple[ChannelIndices, ...] = ((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1)),
    theory_grid: RealSeries | None = None,
) -> ScatteringCorrelationsSimulation:
    return ScatteringCorrelationsSimulation(
        coupling_multipliers=(1.0,),
        compound=CompoundEnsemble(
            num_free_complex_fermions=1,
            ensemble=GOE(num_majoranas=8, seed=seed),
            couplings=np.array([0.7, 1.2, 0.9, 1.5]),
        ),
        realizs=realizs,
        correlation_indices=indices,
        epsilon_over_gamma_w=np.array([0.0, 0.5, 1.0]),
        theory_epsilon_over_gamma_w=np.linspace(0, 1, 5)
        if theory_grid is None
        else theory_grid,
        theory_inner_order=8,
    )


def diagnostic_reference(
    model: VWZ | GUECorrelation,
    epsilon: float,
    *_indices: int,
    **_options: object,
) -> CorrelationResult:
    value = complex(
        np.sum(model.transmissions) / (model.dyson_index + 1j * epsilon)
        + np.sum(model.mean_s) ** 2
    )
    return CorrelationResult(
        value=value,
        outer_error=1e-8,
        inner_order=model.inner_order,
        messages=(f"diagnostic beta={model.dyson_index}",),
        inner_error_estimate=0.0,
        accuracy_status=AccuracyStatus.CONVERGED,
    )


@contextmanager
def mock_references() -> Generator[None]:
    with (
        patch.object(VWZ, "correlation", autospec=True, side_effect=diagnostic_reference),
        patch.object(
            GUECorrelation, "correlation", autospec=True, side_effect=diagnostic_reference
        ),
    ):
        yield


@contextmanager
def fake_scattering_samples(simulation: ScatteringCorrelationsSimulation, samples):
    """Inject amplitudes at the shared eigensystem/evaluation boundary."""
    simulation._prepare_sampling()
    ensemble = simulation.compound.ensemble
    levels = np.linspace(
        -ensemble.spectral_radius / 2, ensemble.spectral_radius / 2, ensemble.dimension
    )
    with (
        inject_stream(
            type(ensemble),
            "eigsys_stream",
            return_value=iter(
                (levels.copy(), np.eye(ensemble.dimension)) for _ in samples
            ),
        ) as stream,
        patch.object(
            ReactionMatrixWorkspace,
            "evaluate",
            side_effect=(
                sample
                for sample in samples
                for _ in simulation.results[simulation.coupling_multipliers[0]]
            ),
        ),
        patch.object(
            ScatteringWorkspace, "scattering", side_effect=lambda reaction, *_: reaction
        ),
    ):
        yield stream


def add_pair_sample(
    data: ScatteringCorrelationsData, first: ComplexSeries, second: ComplexSeries
) -> None:
    matrices = np.zeros((7, 2, 2), dtype=np.complex128)
    matrices[:3, 0, 0] = first
    matrices[3:6, 1, 1] = second
    data.accumulate_scattering(
        matrices,
        first_indices=np.arange(3),
        second_indices=np.arange(3, 6),
        center_index=6,
        num_energies=7,
    )


def sample_data(
    samples: Iterable[MatrixFloatFunction], *, blocks: int = 4
) -> ScatteringCorrelationsData:
    data = ScatteringCorrelationsData(
        num_open_channels=2,
        correlation_indices=((0, 1, 0, 1), (0, 0, 1, 1)),
        epsilon_over_gamma_w=np.linspace(0, 2, 5),
        theory_epsilon_over_gamma_w=np.linspace(0, 2, 9),
        center_energy=0,
        mean_level_spacing=0.1,
        jackknife_blocks=blocks,
    )
    for sample in samples:
        data.accumulate_scattering(
            sample,
            first_indices=np.arange(4, -1, -1),
            second_indices=np.arange(5),
            center_index=2,
            num_energies=5,
        )
    data.compute_statistics()
    return data
