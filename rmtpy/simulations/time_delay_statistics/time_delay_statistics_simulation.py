from collections.abc import Iterator
from functools import cached_property
from pathlib import Path
from typing import override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...ensembles import RandomMatrixEnsemble
from ..base_data import Data
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from ..unfolding import (
    TruncatedPolynomialCDFFactory,
    truncated_polynomial_degree_range,
)
from .spectral_form_factors_overlay import SpectralFormFactorsOverlay
from .time_delay_histogram import (
    TimeDelayHistogram,
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from .time_delay_statistics_buffers import TimeDelayStatisticsBuffers

ENERGIES_METADATA: dict[str, str] = {"latex_name": "E"}


def load_time_delay_statistics_simulation(
    *,
    directory: str | Path,
) -> TimeDelayStatisticsSimulation:
    return TimeDelayStatisticsSimulation.load(directory)


def plot_time_delay_statistics_simulation(
    *,
    directory: str | Path,
    spectral_statistics_directory: str | Path | None = None,
    show_uncertainty: bool = True,
) -> None:
    simulation = load_time_delay_statistics_simulation(directory=directory)
    simulation.plot(
        directory,
        spectral_statistics_directory=spectral_statistics_directory,
        show_uncertainty=show_uncertainty,
    )


def run_time_delay_statistics_simulation(
    *,
    compound: CompoundEnsemble,
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    realizs: int,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    spectral_statistics_directory: str | Path | None = None,
    show_uncertainty: bool = True,
) -> TimeDelayStatisticsSimulation:
    simulation = TimeDelayStatisticsSimulation(
        compound=compound,
        energies=energies,
        realizs=realizs,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(
            destination_directory,
            spectral_statistics_directory=spectral_statistics_directory,
            show_uncertainty=show_uncertainty,
        )

    return simulation


def _normalize_energies(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    energies_array = np.array(energies, dtype=np.float64, copy=True, order="C")
    if energies_array.ndim == 0:
        energies_array = energies_array.reshape(1)
    if energies_array.ndim != 1:
        raise ValueError("`energies` must be a one-dimensional array-like.")
    if energies_array.size < 1:
        raise ValueError("`energies` must contain at least one value.")
    if not np.all(np.isfinite(energies_array)):
        raise ValueError("`energies` must contain finite values.")

    energies_array[energies_array == 0.0] = 0.0
    if np.unique(energies_array).size != energies_array.size:
        raise ValueError("`energies` must contain unique values.")

    energies_array.flags.writeable = False

    return energies_array


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayStatisticsSimulation(Simulation):
    compound: CompoundEnsemble = attrs.field(converter=CompoundEnsemble.create)

    energies: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        converter=_normalize_energies,
        metadata=ENERGIES_METADATA,
    )

    raw_buffers: TimeDelayStatisticsBuffers = attrs.field(
        init=False,
        repr=False,
    )

    wgt_unfolded_buffers: TimeDelayStatisticsBuffers = attrs.field(
        init=False,
        repr=False,
    )

    var_unfolded_buffers: tuple[TimeDelayStatisticsBuffers, ...] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        object.__setattr__(
            self, "raw_buffers", TimeDelayStatisticsBuffers.create_raw(simulation=self)
        )
        object.__setattr__(
            self,
            "wgt_unfolded_buffers",
            TimeDelayStatisticsBuffers.create_unfolded(
                simulation=self, unfolding="weight"
            ),
        )
        variate_buffers = tuple(
            TimeDelayStatisticsBuffers.create_unfolded(
                simulation=self, unfolding="variate", polynomial_degree=degree
            )
            for degree in truncated_polynomial_degree_range(
                max_degree=self.compound.ensemble.max_spectral_polynomial_degree
            )
        )
        object.__setattr__(self, "var_unfolded_buffers", variate_buffers)
        super().__attrs_post_init__()

    @cached_property
    def _cdf_factory(self) -> TruncatedPolynomialCDFFactory:
        return TruncatedPolynomialCDFFactory(
            density=self.compound.ensemble.spectral_density,
            degrees=tuple(
                truncated_polynomial_degree_range(
                    max_degree=self.compound.ensemble.max_spectral_polynomial_degree,
                ),
            ),
        )

    @property
    @override
    def _rmg(self) -> RandomMatrixEnsemble:
        return self.compound.ensemble

    @property
    @override
    def _root_for_outputs(self) -> Path:
        return super()._root_for_outputs / self.compound.to_path

    @override
    def plot(
        self,
        directory: str | Path,
        /,
        *,
        spectral_statistics_directory: str | Path | None = None,
        show_uncertainty: bool = True,
    ) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")

        directory = Path(directory)
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")

        spectral_form_factors = None

        if spectral_statistics_directory is not None:
            spectral_form_factors = SpectralFormFactorsOverlay.from_directory(
                directory=spectral_statistics_directory,
                ensemble=self.compound.ensemble,
            )
            for data in self:
                if not isinstance(data, TimeDelayHistogram):
                    raise TypeError(f"Data `{type(data).__name__}` has no plot class.")
                _ = spectral_form_factors.validate(data)

        for data in self:
            unfolded = data.unfolding != "raw"
            if isinstance(data, TimeDelayHistogram):
                if unfolded:
                    plot_cls = UnfoldedTimeDelayHistogramPlot
                else:
                    plot_cls = TimeDelayHistogramPlot

                plot = plot_cls(
                    data=data,
                    context=self.manifest,
                    spectral_form_factors=spectral_form_factors,
                    show_uncertainty=show_uncertainty,
                )
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")
            plot.plot(directory / data.to_path.parent)

    @override
    def _execute(self) -> None:
        ensemble = self.compound.ensemble
        spectral_density = ensemble.spectral_density
        cdf_factory = self._cdf_factory

        for time_delays, closed_eigenvalues in self.compound.time_delays_stream(
            energies=self.energies,
            realizs=self.realizs,
        ):
            time_delays = np.asarray(time_delays)
            expected_shape = (len(self.energies), self.compound.num_open_channels)
            if time_delays.shape != expected_shape:
                raise ValueError(
                    f"Time delays must have shape {expected_shape}, got "
                    + f"{time_delays.shape}.",
                )

            self.raw_buffers.accumulate_raw_time_delays(time_delays)

            self.wgt_unfolded_buffers.accumulate_unfolded_time_delays(
                time_delays,
                energies=self.energies,
                cdf=spectral_density.weight_cdf,
                dimension=ensemble.dimension,
            )

            variate_coefficients = spectral_density.compute_variate_coeffs(
                closed_eigenvalues,
            )

            variate_cdfs = cdf_factory.build_interpolators_from_coeffs(
                variate_coefficients,
            )

            for cdf, buffers in zip(variate_cdfs, self.var_unfolded_buffers, strict=True):
                buffers.accumulate_unfolded_time_delays(
                    time_delays,
                    energies=self.energies,
                    cdf=cdf,
                    dimension=ensemble.dimension,
                )

        self._finalize()

    @override
    def __iter__(self) -> Iterator[Data]:
        yield from self.raw_buffers
        yield from self.wgt_unfolded_buffers
        for variate_unfolded_buffers in self.var_unfolded_buffers:
            yield from variate_unfolded_buffers
