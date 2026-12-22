from collections.abc import Callable, Iterator
from copy import deepcopy
from functools import cached_property, partial
from pathlib import Path
from time import perf_counter
from typing import cast, override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...ensembles import RandomMatrixEnsemble
from ...grids import Support, is_support, to_increasing_energy_grid, to_support_pair
from ...naming import number_token
from ...scattering import VWZ, EricsonCorrelation, GUECorrelation, RealSeries
from ...validators import is_finite_number
from ..base_data import Data
from ..base_plot import Plot
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from ..form_factors import FormFactorsData
from ..scattering_correlations.fluctuation_statistics import to_jackknife_blocks
from ..scattering_diagnostics import (
    accuracy_options,
    copy_accuracy,
    validate_accuracy_options,
)
from ..scattering_theory import predict_scattering_inputs, stored_scattering_inputs
from ..theory_lifecycle import finalize_theory
from ..unfolding import (
    TruncatedPolynomialCDFFactory,
    truncated_polynomial_degree_range,
)
from .complex_energy_histogram import (
    ComplexEnergyHistogram,
    ComplexEnergyHistogramPlot,
)
from .pole_widths import nonnegative_widths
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
    ResonanceStatisticsContext,
    UnfoldedResonanceStatisticsBuffers,
)
from .weisskopf_reference import WeisskopfReference
from .width_histogram import (
    WidthHistogram,
    WidthHistogramPlot,
)
from .wigner_time_delay import WignerTimeDelayData, WignerTimeDelayPlot
from .wigner_time_delay_correlations import (
    WignerTimeDelayCorrelationsData,
    WignerTimeDelayCorrelationsPlot,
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
    overwrite: bool = False,
) -> None:
    simulation = load_resonance_statistics_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty, overwrite=overwrite)


def run_resonance_statistics_simulation(
    *,
    compound: CompoundEnsemble,
    realizs: int,
    indices: tuple[int, ...] | None = None,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    gaussian_window_width_fraction: float = 0.2,
    width_histogram_support: tuple[float, float] = (0.0, 10.0),
    width_histogram_num_bins: int = 200,
    show_uncertainty: bool = True,
    center_energy: float | None = None,
    epsilon_over_d: RealSeries | None = None,
    theory_epsilon_over_d: RealSeries | None = None,
    jackknife_blocks: int = 16,
    compute_theory: bool = True,
    theory_inner_order: int = 64,
    theory_inner_mode: str = "auto",
    theory_max_inner_order: int | None = None,
    theory_on_nonconvergence: str = "warn",
    theory_atol: float = 1e-7,
    theory_rtol: float = 1e-6,
) -> ResonanceStatisticsSimulation:
    simulation = ResonanceStatisticsSimulation(
        compound=compound,
        realizs=realizs,
        indices=indices,
        gaussian_window_width_fraction=gaussian_window_width_fraction,
        width_histogram_support=width_histogram_support,
        width_histogram_num_bins=width_histogram_num_bins,
        center_energy=center_energy,
        epsilon_over_d=np.linspace(-10.0, 10.0, 41)
        if epsilon_over_d is None
        else epsilon_over_d,
        theory_epsilon_over_d=theory_epsilon_over_d,
        jackknife_blocks=jackknife_blocks,
        compute_theory=compute_theory,
        theory_inner_order=theory_inner_order,
        theory_inner_mode=theory_inner_mode,
        theory_max_inner_order=theory_max_inner_order,
        theory_on_nonconvergence=theory_on_nonconvergence,
        theory_atol=theory_atol,
        theory_rtol=theory_rtol,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(destination_directory, show_uncertainty=show_uncertainty)

    return simulation


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ResonanceStatisticsSimulation(Simulation):
    compound: CompoundEnsemble = attrs.field(converter=CompoundEnsemble.create)
    raw_transmission_theory: WeisskopfReference = attrs.field(init=False, repr=False)
    width_histogram_support: Support = attrs.field(
        default=(0.0, 10.0),
        converter=to_support_pair,
        validator=is_support,
    )
    width_histogram_num_bins: int = attrs.field(
        default=200,
        validator=(attrs.validators.instance_of(int), attrs.validators.gt(0)),
    )

    compute_theory: bool = attrs.field(
        default=True, validator=attrs.validators.instance_of(bool)
    )
    center_energy: float | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(float),
        validator=attrs.validators.optional(is_finite_number),
    )
    epsilon_over_d: RealSeries = attrs.field(
        factory=lambda: np.linspace(-10.0, 10.0, 41),
        converter=to_increasing_energy_grid,
        repr=False,
    )
    theory_epsilon_over_d: RealSeries | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(to_increasing_energy_grid),
        repr=False,
    )
    mean_level_spacing: float = attrs.field(init=False)
    jackknife_blocks: int = attrs.field(default=16, converter=to_jackknife_blocks)
    theory_inner_order: int = attrs.field(
        default=64, validator=(attrs.validators.instance_of(int), attrs.validators.ge(8))
    )
    theory_inner_mode: str = attrs.field(
        default="auto", validator=attrs.validators.in_(("auto", "fixed"))
    )
    theory_max_inner_order: int | None = attrs.field(default=None)
    theory_on_nonconvergence: str = attrs.field(
        default="warn", validator=attrs.validators.in_(("warn", "raise"))
    )
    theory_atol: float = attrs.field(
        default=1e-7,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0)),
    )
    theory_rtol: float = attrs.field(
        default=1e-6,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0)),
    )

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
        validate_accuracy_options(self)
        context = cast(ResonanceStatisticsContext, cast(object, self))
        ensemble = self.compound.ensemble
        center = self.center_energy
        if center is None:
            center = sum(ensemble.spectral_support) / 2
        density = float(ensemble.spectral_density.weight_pdf(np.array([center]))[0])
        if not np.isfinite(density) or density <= 0:
            raise ValueError("The midpoint spectral density must be positive and finite.")
        spacing = 1 / (ensemble.dimension * density)
        endpoints = np.r_[
            center - spacing * self.epsilon_over_d / 2,
            center + spacing * self.epsilon_over_d / 2,
            center,
        ]
        lower, upper = ensemble.spectral_support
        if (
            not np.all(np.isfinite(endpoints))
            or endpoints.min() <= lower
            or endpoints.max() >= upper
        ):
            raise ValueError(
                "All delay correlation measurement energies must lie inside the spectral support."
            )
        theory_grid = self.theory_epsilon_over_d
        if theory_grid is None:
            theory_grid = to_increasing_energy_grid(
                np.linspace(self.epsilon_over_d[0], self.epsilon_over_d[-1], 401)
            )
        object.__setattr__(self, "center_energy", center)
        object.__setattr__(self, "mean_level_spacing", spacing)
        object.__setattr__(self, "theory_epsilon_over_d", theory_grid)
        object.__setattr__(
            self, "raw_transmission_theory", WeisskopfReference.create(self.compound)
        )
        coefficient_buffers = tuple(
            ResonanceCoefficientsHistogram.create(
                degree=degree, dimension=ensemble.dimension
            )
            for degree in range(1, ensemble.max_spectral_polynomial_degree + 1)
        )
        object.__setattr__(self, "coefficient_buffers", coefficient_buffers)
        object.__setattr__(
            self, "raw_buffers", ResonanceStatisticsBuffers.create_raw(simulation=context)
        )
        object.__setattr__(
            self,
            "wgt_unfolded_buffers",
            ResonanceStatisticsBuffers.create_unfolded(
                simulation=context, unfolding="weight"
            ),
        )
        variate_buffers = tuple(
            ResonanceStatisticsBuffers.create_unfolded(
                simulation=context, unfolding="variate", polynomial_degree=degree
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
            / f"gaussian_width_fraction_{number_token(self.gaussian_window_width_fraction)}"
            / f"center_energy_{number_token(cast(float, self.center_energy))}"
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
    def __iter__(self) -> Iterator[Data]:
        yield from self.coefficient_buffers
        yield from self.raw_buffers
        yield from self.wgt_unfolded_buffers
        for variate_unfolded_buffers in self.var_unfolded_buffers:
            yield from variate_unfolded_buffers

    @override
    def plot(
        self,
        directory: str | Path,
        /,
        *,
        show_uncertainty: bool = True,
        overwrite: bool = False,
    ) -> None:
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
                plot_cls = WidthHistogramPlot
            elif isinstance(data, ResonanceSpacingHistogram):
                plot_cls = (
                    UnfoldedResonanceSpacingHistogramPlot
                    if unfolded
                    else ResonanceSpacingHistogramPlot
                )
            elif isinstance(data, ComplexEnergyHistogram):
                plot_cls = ComplexEnergyHistogramPlot
            elif isinstance(data, FormFactorsData):
                plot_cls = (
                    UnfoldedResonanceFormFactorsPlot
                    if unfolded
                    else ResonanceFormFactorsPlot
                )
            elif isinstance(data, WignerTimeDelayData):
                plot_cls = WignerTimeDelayPlot
            elif isinstance(data, WignerTimeDelayCorrelationsData):
                plot_cls = WignerTimeDelayCorrelationsPlot
            else:
                raise TypeError(f"Data `{type(data).__name__}` has no plot class.")

            if isinstance(data, ResonanceHistogram) and (not unfolded):
                plot = cast(
                    Plot,
                    ResonanceHistogramPlot(
                        data=data,
                        context=self.manifest,
                        show_uncertainty=show_uncertainty,
                        overwrite=overwrite,
                        coefficient_histograms=tuple(self.coefficient_buffers),
                    ),
                )
            else:
                plot_factory = cast(Callable[..., Plot], plot_cls)
                plot = plot_factory(
                    data=data,
                    context=self.manifest,
                    show_uncertainty=show_uncertainty,
                    overwrite=overwrite,
                    **(
                        {"raw_theory": self.raw_transmission_theory}
                        if isinstance(data, ComplexEnergyHistogram) and not unfolded
                        else {}
                    ),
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
            if isinstance(data, WignerTimeDelayCorrelationsData):
                WignerTimeDelayCorrelationsPlot(
                    data=data,
                    context=self.manifest,
                    comparison="ericson",
                    show_uncertainty=show_uncertainty,
                    overwrite=overwrite,
                ).plot(directory / data.to_path.parent)

    def use_weisskopf_reference(self, reference: WeisskopfReference) -> None:
        if any(data.realizs for data in self):
            raise ValueError("Cannot replace the normalization reference after sampling.")
        reference.validate_for(self.compound)
        object.__setattr__(self, "raw_transmission_theory", deepcopy(reference))

    def plot_raw_complex_energies(
        self, directory: Path, *, show_uncertainty: bool = True, overwrite: bool = False
    ) -> None:
        data = self.raw_buffers.complex_energies
        ComplexEnergyHistogramPlot(
            data=data,
            context=self.manifest,
            raw_theory=self.raw_transmission_theory,
            show_uncertainty=show_uncertainty,
            overwrite=overwrite,
        ).plot(directory / data.to_path.parent)

    @override
    def _auxiliary_data(self) -> tuple[Data, ...]:
        return (self.raw_transmission_theory,)

    @override
    def _theory_data(self) -> tuple[Data, ...]:
        return (self.raw_buffers.wigner_time_delay_correlations,)

    @override
    def _finalize(self) -> None:
        start = perf_counter()
        super()._finalize()
        self.manifest.execution["statistics_seconds"] = perf_counter() - start
        if not self.raw_transmission_theory.theory_computed:
            raise RuntimeError(
                "Weisskopf normalization must be prepared before sampling."
            )
        finalize_theory(self)

    @override
    def _transmission_theory_data(self) -> tuple[Data, ...]:
        return (self.raw_buffers.wigner_time_delay_correlations,)

    def _compute_transmission_theory(self) -> None:
        data = self.raw_buffers.wigner_time_delay_correlations
        inputs = predict_scattering_inputs(
            compound=self.compound, center_energy=data.center_energy
        )
        data.theory_mean_s[:] = inputs.mean_s
        data.theory_transmission_coefficients[:] = inputs.transmissions
        data.theory_transmission_diagnostics[:] = inputs.prediction.diagnostics[0]
        object.__setattr__(data, "theory_backend", inputs.prediction.backend)
        object.__setattr__(
            data, "theory_model_identifier", inputs.prediction.model_identifier
        )
        object.__setattr__(data, "theory_reference_energy", inputs.energy)

    def _compute_theory(self) -> None:
        data = self.raw_buffers.wigner_time_delay_correlations
        inputs = stored_scattering_inputs(data)
        object.__setattr__(data, "theory_inner_order", self.theory_inner_order)
        theory_messages, ericson_messages = [], []
        for index, model_cls in enumerate((VWZ, GUECorrelation)):
            model = model_cls(
                transmissions=inputs.transmissions,
                inner_order=self.theory_inner_order,
                **accuracy_options(self),
            )
            result = model.wigner_delay_correlations(
                data.theory_epsilon_over_d, atol=self.theory_atol, rtol=self.theory_rtol
            )
            data.theory_correlation[index] = result.value[0].real
            data.theory_outer_error[index] = result.outer_error[0]
            copy_accuracy(
                data,
                result,
                index=(index,),
                selection=(0, slice(None)),
                work_index=(index,),
            )
            theory_messages.append(
                tuple("\n".join(messages) for messages in result.messages[0])
            )
            ericson = EricsonCorrelation(
                transmissions=inputs.transmissions, dyson_index=model.dyson_index
            )
            reference = ericson.wigner_delay_correlations(
                data.theory_epsilon_over_d, atol=self.theory_atol, rtol=self.theory_rtol
            )
            data.ericson_correlation[index] = reference.value[0].real
            data.ericson_outer_error[index] = reference.outer_error[0]
            ericson_messages.append(
                tuple("\n".join(messages) for messages in reference.messages[0])
            )
        object.__setattr__(data, "theory_messages", tuple(theory_messages))
        object.__setattr__(data, "ericson_messages", tuple(ericson_messages))

    @override
    def _load_auxiliary(self, directory: Path) -> None:
        reference = WeisskopfReference.load(
            directory / self.raw_transmission_theory.to_path
        )
        reference.validate_for(self.compound)
        if (
            self.raw_buffers.resonance_widths.normalization_reference_digest
            != reference.normalization_digest
        ):
            raise ValueError(
                "Saved widths do not match their Weisskopf normalization; rerun the simulation."
            )
        object.__setattr__(self, "raw_transmission_theory", reference)

    @override
    def _merge_auxiliary(self, source: Simulation) -> None:
        if not isinstance(source, ResonanceStatisticsSimulation):
            raise TypeError("Expected a resonance simulation contribution.")
        reference = source.raw_transmission_theory
        reference.validate_for(self.compound)
        if not self.raw_transmission_theory.theory_computed:
            object.__setattr__(self, "raw_transmission_theory", deepcopy(reference))
        else:
            self.raw_transmission_theory.validate_contribution(reference)
            for name in reference._statistics:
                if not np.array_equal(
                    getattr(self.raw_transmission_theory, name),
                    getattr(reference, name),
                    equal_nan=True,
                ):
                    raise ValueError(
                        "Cannot merge measurements with different Weisskopf normalization references."
                    )

    @override
    def _execute(self) -> None:
        ensemble = self.compound.ensemble
        resonance_density = self.compound.resonance_density
        coefficient_buffers = tuple(self.coefficient_buffers)
        cdf_factory = self._cdf_factory
        if self.raw_transmission_theory.theory_computed:
            self.raw_transmission_theory.validate_for(self.compound)
        else:
            object.__setattr__(
                self, "raw_transmission_theory", WeisskopfReference.compute(self.compound)
            )
        weisskopf = partial(self.raw_transmission_theory.evaluate, compound=self.compound)
        object.__setattr__(
            self.raw_buffers.resonance_widths,
            "normalization_reference_digest",
            self.raw_transmission_theory.normalization_digest,
        )

        for complex_energies in self.compound.resonances_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            resonance_centers = complex_energies.real
            resonance_widths = nonnegative_widths(
                -2 * complex_energies.imag, scale=ensemble.spectral_radius
            )

            self.raw_buffers.accumulate_raw_resonances(
                resonance_centers,
                resonance_widths,
                ensemble=ensemble,
                weisskopf=weisskopf,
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
