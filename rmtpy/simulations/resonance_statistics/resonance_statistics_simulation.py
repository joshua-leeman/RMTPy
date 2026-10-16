from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path
from typing import cast, override

import attrs

from ...compounds import CompoundEnsemble
from ...ensembles import RandomMatrixEnsemble
from ...validators import is_finite_number
from ..base_data import Data
from ..base_plot import Plot
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from ..form_factors import FormFactorsData
from ..unfolding import (
    TruncatedPolynomialCDFFactory,
    truncated_polynomial_degree_range,
)
from .complex_energy_histogram import (
    ComplexEnergyHistogram,
    ComplexEnergyHistogramPlot,
    UnfoldedComplexEnergyHistogramPlot,
)
from .resonance_coefficients_histogram import (
    ResonanceCoefficientsHistogram,
    ResonanceCoefficientsHistogramPlot,
)
from .resonance_form_factors import (
    ResonanceFormFactorsPlot,
    UnfoldedResonanceFormFactorsPlot,
)
from .resonance_histogram import (
    ResonanceHistogram,
    ResonanceHistogramPlot,
    UnfoldedResonanceHistogramPlot,
)
from .resonance_spacing_histogram import (
    ResonanceSpacingHistogram,
    ResonanceSpacingHistogramPlot,
    UnfoldedResonanceSpacingHistogramPlot,
)
from .resonance_statistics_buffers import (
    ResonanceStatisticsBuffers,
    UnfoldedResonanceStatisticsBuffers,
)
from .width_histogram import (
    UnfoldedWidthHistogramPlot,
    WidthHistogram,
    WidthHistogramPlot,
)


def load_resonance_statistics_simulation(
    *,
    directory: str | Path,
) -> ResonanceStatisticsSimulation:
    return ResonanceStatisticsSimulation.load(directory)


def plot_resonance_statistics_simulation(
    *,
    directory: str | Path,
    show_uncertainty: bool = True,
) -> None:
    simulation = load_resonance_statistics_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty)


def run_resonance_statistics_simulation(
    *,
    compound: CompoundEnsemble,
    realizs: int,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    gaussian_window_width_fraction: float = 0.2,
    show_uncertainty: bool = True,
) -> ResonanceStatisticsSimulation:
    simulation = ResonanceStatisticsSimulation(
        compound=compound,
        realizs=realizs,
        gaussian_window_width_fraction=gaussian_window_width_fraction,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(destination_directory, show_uncertainty=show_uncertainty)

    return simulation


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ResonanceStatisticsSimulation(Simulation):
    compound: CompoundEnsemble = attrs.field(converter=CompoundEnsemble.create)
    gaussian_window_width_fraction: float = attrs.field(
        default=0.2,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )

    coefficient_buffers: tuple[ResonanceCoefficientsHistogram, ...] = attrs.field(
        init=False,
        repr=False,
    )

    raw_buffers: ResonanceStatisticsBuffers = attrs.field(
        init=False,
        repr=False,
    )

    wgt_unfolded_buffers: UnfoldedResonanceStatisticsBuffers = attrs.field(
        init=False,
        repr=False,
    )

    var_unfolded_buffers: tuple[UnfoldedResonanceStatisticsBuffers, ...] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        ensemble = self.compound.ensemble
        coefficient_buffers = tuple(
            ResonanceCoefficientsHistogram.create(
                degree=degree, dimension=ensemble.dimension
            )
            for degree in range(1, ensemble.max_spectral_polynomial_degree + 1)
        )
        object.__setattr__(self, "coefficient_buffers", coefficient_buffers)
        object.__setattr__(
            self, "raw_buffers", ResonanceStatisticsBuffers.create_raw(simulation=self)
        )
        object.__setattr__(
            self,
            "wgt_unfolded_buffers",
            ResonanceStatisticsBuffers.create_unfolded(
                simulation=self, unfolding="weight"
            ),
        )
        variate_buffers = tuple(
            ResonanceStatisticsBuffers.create_unfolded(
                simulation=self, unfolding="variate", polynomial_degree=degree
            )
            for degree in truncated_polynomial_degree_range(
                max_degree=ensemble.max_spectral_polynomial_degree
            )
        )
        object.__setattr__(self, "var_unfolded_buffers", variate_buffers)
        super().__attrs_post_init__()

    @cached_property
    def _cdf_factory(self) -> TruncatedPolynomialCDFFactory:
        return TruncatedPolynomialCDFFactory(
            density=self.compound.resonance_density,
            degrees=tuple(
                truncated_polynomial_degree_range(
                    max_degree=self.compound.ensemble.max_spectral_polynomial_degree,
                ),
            ),
        )

    @property
    def gaussian_window_width(self) -> float:
        return self.compound.ensemble.dimension * self.gaussian_window_width_fraction

    @property
    @override
    def to_path(self) -> Path:
        return (
            super().to_path
            / f"gaussian_width_fraction_{self.gaussian_window_width_fraction}"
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
            if isinstance(data, ResonanceCoefficientsHistogram):
                plot_cls = ResonanceCoefficientsHistogramPlot
            elif isinstance(data, ResonanceHistogram):
                plot_cls = (
                    UnfoldedResonanceHistogramPlot if unfolded else ResonanceHistogramPlot
                )
            elif isinstance(data, WidthHistogram):
                plot_cls = UnfoldedWidthHistogramPlot if unfolded else WidthHistogramPlot
            elif isinstance(data, ResonanceSpacingHistogram):
                plot_cls = (
                    UnfoldedResonanceSpacingHistogramPlot
                    if unfolded
                    else ResonanceSpacingHistogramPlot
                )
            elif isinstance(data, ComplexEnergyHistogram):
                plot_cls = (
                    UnfoldedComplexEnergyHistogramPlot
                    if unfolded
                    else ComplexEnergyHistogramPlot
                )
            elif isinstance(data, FormFactorsData):
                plot_cls = (
                    UnfoldedResonanceFormFactorsPlot
                    if unfolded
                    else ResonanceFormFactorsPlot
                )
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")

            if isinstance(data, ResonanceHistogram) and (not unfolded):
                plot = cast(
                    Plot,
                    ResonanceHistogramPlot(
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
            plot for plot in plots if isinstance(plot, ResonanceCoefficientsHistogramPlot)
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
        ensemble = self.compound.ensemble
        resonance_density = self.compound.resonance_density
        coefficient_buffers = tuple(self.coefficient_buffers)
        cdf_factory = self._cdf_factory

        for complex_energies in self.compound.resonances_stream(realizs=self.realizs):
            resonance_centers = complex_energies.real
            resonance_widths = -2 * complex_energies.imag

            self.raw_buffers.accumulate_raw_resonances(
                resonance_centers,
                resonance_widths,
                ensemble=ensemble,
            )

            variate_coefficients = resonance_density.compute_variate_coeffs(
                resonance_centers,
            )

            for histogram, coefficient_index in zip(
                coefficient_buffers,
                range(1, len(coefficient_buffers) + 1),
                strict=True,
            ):
                histogram.add_histogram_contribution(
                    variate_coefficients[coefficient_index : coefficient_index + 1],
                )

            self.wgt_unfolded_buffers.accumulate_unfolded_resonances(
                resonance_centers,
                resonance_widths,
                cdf=resonance_density.weight_cdf,
                ensemble=ensemble,
            )

            variate_cdfs = cdf_factory.build_interpolators_from_coeffs(
                variate_coefficients,
            )

            for cdf, buffers in zip(variate_cdfs, self.var_unfolded_buffers, strict=True):
                buffers.accumulate_unfolded_resonances(
                    resonance_centers,
                    resonance_widths,
                    cdf=cdf,
                    ensemble=ensemble,
                )

        self._finalize()

    @override
    def __iter__(self) -> Iterator[Data]:
        yield from self.coefficient_buffers
        yield from self.raw_buffers
        yield from self.wgt_unfolded_buffers
        for variate_unfolded_buffers in self.var_unfolded_buffers:
            yield from variate_unfolded_buffers
