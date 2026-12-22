from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path
from typing import cast, override

import attrs

from ...ensembles import ManyBodyEnsemble, RandomMatrixEnsemble
from ...naming import number_token
from ...validators import is_finite_number
from ..base_data import Data
from ..base_plot import Plot
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from ..form_factors import FormFactorsData
from ..unfolding import (
    TruncatedPolynomialCDFFactory,
    truncated_polynomial_degree_range,
    unfold_values,
)
from .nn_spacings_histogram import (
    SpacingsHistogram,
    SpacingsHistogramPlot,
    UnfoldedSpacingsHistogramPlot,
)
from .spectral_coefficients_histogram import (
    SpectralCoefficientsHistogram,
    SpectralCoefficientsHistogramPlot,
)
from .spectral_form_factors import (
    SpectralFormFactorsPlot,
    UnfoldedSpectralFormFactorsPlot,
)
from .spectral_histogram import (
    SpectralHistogram,
    SpectralHistogramPlot,
    UnfoldedSpectralHistogramPlot,
)
from .spectral_statistics_buffers import (
    SpectralStatisticsBuffers,
    SpectralStatisticsContext,
    UnfoldedSpectralStatisticsBuffers,
)


def load_spectral_statistics_simulation(
    *,
    directory: str | Path,
) -> SpectralStatisticsSimulation:
    return SpectralStatisticsSimulation.load(directory)


def plot_spectral_statistics_simulation(
    *,
    directory: str | Path,
    show_uncertainty: bool = True,
) -> None:
    simulation = load_spectral_statistics_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty)


def run_spectral_statistics_simulation(
    *,
    ensemble: ManyBodyEnsemble,
    realizs: int,
    indices: tuple[int, ...] | None = None,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    gaussian_window_width_fraction: float = 0.2,
    show_uncertainty: bool = True,
) -> SpectralStatisticsSimulation:
    simulation = SpectralStatisticsSimulation(
        ensemble=ensemble,
        realizs=realizs,
        indices=indices,
        gaussian_window_width_fraction=gaussian_window_width_fraction,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(destination_directory, show_uncertainty=show_uncertainty)

    return simulation


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SpectralStatisticsSimulation(Simulation):
    ensemble: ManyBodyEnsemble = attrs.field(
        converter=ManyBodyEnsemble.create,
    )
    gaussian_window_width_fraction: float = attrs.field(
        default=0.2,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )

    coefficient_buffers: tuple[SpectralCoefficientsHistogram, ...] = attrs.field(
        init=False,
        repr=False,
    )

    raw_buffers: SpectralStatisticsBuffers = attrs.field(
        init=False,
        repr=False,
    )

    wgt_unfolded_buffers: UnfoldedSpectralStatisticsBuffers = attrs.field(
        init=False,
        repr=False,
    )

    var_unfolded_buffers: tuple[UnfoldedSpectralStatisticsBuffers, ...] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        context = cast(SpectralStatisticsContext, cast(object, self))
        coefficient_buffers = tuple(
            SpectralCoefficientsHistogram.create(
                degree=degree, dimension=self.ensemble.dimension
            )
            for degree in range(1, self.ensemble.max_spectral_polynomial_degree + 1)
        )
        object.__setattr__(self, "coefficient_buffers", coefficient_buffers)
        object.__setattr__(
            self, "raw_buffers", SpectralStatisticsBuffers.create_raw(simulation=context)
        )
        object.__setattr__(
            self,
            "wgt_unfolded_buffers",
            SpectralStatisticsBuffers.create_unfolded(
                simulation=context, unfolding="weight"
            ),
        )
        variate_buffers = tuple(
            SpectralStatisticsBuffers.create_unfolded(
                simulation=context, unfolding="variate", polynomial_degree=degree
            )
            for degree in truncated_polynomial_degree_range(
                max_degree=self.ensemble.max_spectral_polynomial_degree
            )
        )
        object.__setattr__(self, "var_unfolded_buffers", variate_buffers)
        super().__attrs_post_init__()

    @cached_property
    def _cdf_factory(self) -> TruncatedPolynomialCDFFactory:
        return TruncatedPolynomialCDFFactory(
            density=self.ensemble.spectral_density,
            degrees=tuple(
                truncated_polynomial_degree_range(
                    max_degree=self.ensemble.max_spectral_polynomial_degree,
                ),
            ),
        )

    @property
    def gaussian_window_width(self) -> float:
        return self.ensemble.dimension * self.gaussian_window_width_fraction

    @property
    @override
    def to_path(self) -> Path:
        return (
            super().to_path
            / f"gaussian_width_fraction_{number_token(self.gaussian_window_width_fraction)}"
        )

    @property
    @override
    def _rmg(self) -> RandomMatrixEnsemble:
        return self.ensemble

    @property
    @override
    def _root_for_outputs(self) -> Path:
        return super()._root_for_outputs / self.ensemble.to_path

    @override
    def __iter__(self) -> Iterator[Data]:
        yield from self.coefficient_buffers
        yield from self.raw_buffers
        yield from self.wgt_unfolded_buffers
        for variate_unfolded_buffers in self.var_unfolded_buffers:
            yield from variate_unfolded_buffers

    @override
    def plot(self, directory: str | Path, /, *, show_uncertainty: bool = True) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")

        directory = Path(directory)
        data_items = tuple(self)
        for data in data_items:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")

        plots: list[Plot] = []
        for data in data_items:
            unfolded = data.unfolding != "raw"
            plot_cls: type[object]
            if isinstance(data, SpectralCoefficientsHistogram):
                plot_cls = SpectralCoefficientsHistogramPlot
            elif isinstance(data, SpectralHistogram):
                plot_cls = (
                    UnfoldedSpectralHistogramPlot if unfolded else SpectralHistogramPlot
                )
            elif isinstance(data, SpacingsHistogram):
                plot_cls = (
                    UnfoldedSpacingsHistogramPlot if unfolded else SpacingsHistogramPlot
                )
            elif isinstance(data, FormFactorsData):
                plot_cls = (
                    UnfoldedSpectralFormFactorsPlot
                    if unfolded
                    else SpectralFormFactorsPlot
                )
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")

            if isinstance(data, SpectralHistogram) and (not unfolded):
                plot = cast(
                    Plot,
                    SpectralHistogramPlot(
                        data=data,
                        context=self.manifest,
                        show_uncertainty=show_uncertainty,
                        coefficient_histograms=tuple(self.coefficient_buffers),
                    ),
                )
            else:
                plot_factory = cast(Callable[..., Plot], plot_cls)
                plot = plot_factory(
                    data=data,
                    context=self.manifest,
                    show_uncertainty=show_uncertainty,
                )

            plots.append(plot)

        coefficient_plots = tuple(
            plot for plot in plots if isinstance(plot, SpectralCoefficientsHistogramPlot)
        )
        for plot in coefficient_plots:
            plot.set_derived_attributes()

        if coefficient_plots:
            widest_plot = max(
                coefficient_plots,
                key=lambda plot: plot.xlim[1] - plot.xlim[0],
            )
            for plot in coefficient_plots:
                plot.xlim = widest_plot.xlim
                plot.axes.xticks = widest_plot.axes.xticks
                plot.axes.xticks_minor = widest_plot.axes.xticks_minor
                plot.axes.xtick_labels = widest_plot.axes.xtick_labels

        for data, plot in zip(data_items, plots, strict=True):
            plot.plot(directory / data.to_path.parent)

    @override
    def _execute(self) -> None:
        degeneracy = self.ensemble.eigval_degeneracy
        dimension = self.ensemble.dimension
        density = self.ensemble.spectral_density
        cdf_factory = self._cdf_factory

        for eigenvalues in self.ensemble.eigvals_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            self.raw_buffers.accumulate_eigenvalues(eigenvalues, degeneracy=degeneracy)

            variate_coefficients = density.compute_variate_coeffs(eigenvalues)

            for coefficient_index, histogram in enumerate(
                self.coefficient_buffers, start=1
            ):
                histogram.add_histogram_contribution(
                    variate_coefficients[coefficient_index : coefficient_index + 1],
                )

            weight_unfolded_levels = unfold_values(
                eigenvalues,
                cdf=density.weight_cdf,
                dimension=dimension,
            )

            self.wgt_unfolded_buffers.accumulate_eigenvalues(
                weight_unfolded_levels,
                degeneracy=degeneracy,
            )

            variate_cdfs = cdf_factory.build_interpolators_from_coeffs(
                variate_coefficients
            )

            for cdf, buffers in zip(variate_cdfs, self.var_unfolded_buffers, strict=True):
                variate_levels = unfold_values(eigenvalues, cdf=cdf, dimension=dimension)
                buffers.accumulate_eigenvalues(variate_levels, degeneracy=degeneracy)

        self._finalize()
