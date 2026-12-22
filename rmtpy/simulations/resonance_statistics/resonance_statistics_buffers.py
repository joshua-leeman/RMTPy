from collections.abc import Iterator
from typing import Protocol, cast

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...ensembles import ManyBodyEnsemble
from ...polynomials import FloatFunction
from ...scattering import RealSeries
from ..base_data import Data
from ..statistics import nearest_neighbor_spacings
from ..unfolding import unfold_values
from ._form_factors import FormFactorsData
from .complex_energy_histogram import ComplexEnergyHistogram
from .pole_widths import nonnegative_widths
from .resonance_histogram import ResonanceHistogram
from .resonance_spacing_histogram import ResonanceSpacingHistogram
from .width_histogram import WidthHistogram
from .wigner_time_delay import WignerTimeDelayData
from .wigner_time_delay_correlations import WignerTimeDelayCorrelationsData


class ResonanceStatisticsContext(Protocol):
    @property
    def compound(self) -> CompoundEnsemble: ...

    @property
    def width_histogram_support(self) -> tuple[float, float]: ...

    @property
    def width_histogram_num_bins(self) -> int: ...

    @property
    def center_energy(self) -> float | None: ...

    @property
    def mean_level_spacing(self) -> float: ...

    @property
    def epsilon_over_d(self) -> RealSeries: ...

    @property
    def theory_epsilon_over_d(self) -> RealSeries | None: ...

    @property
    def jackknife_blocks(self) -> int: ...

    @property
    def gaussian_window_width(self) -> float: ...


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ResonanceStatisticsBuffers:
    polynomial_degree: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            (attrs.validators.instance_of(int), attrs.validators.ge(1)),
        ),
    )
    resonance_centers: ResonanceHistogram = attrs.field(
        validator=attrs.validators.instance_of(ResonanceHistogram),
        repr=False,
    )
    resonance_widths: WidthHistogram = attrs.field(
        validator=attrs.validators.instance_of(WidthHistogram),
        repr=False,
    )
    nn_spacings: ResonanceSpacingHistogram = attrs.field(
        validator=attrs.validators.instance_of(ResonanceSpacingHistogram),
        repr=False,
    )
    complex_energies: ComplexEnergyHistogram = attrs.field(
        validator=attrs.validators.instance_of(ComplexEnergyHistogram),
        repr=False,
    )
    form_factors: FormFactorsData = attrs.field(
        validator=attrs.validators.instance_of(FormFactorsData),
        repr=False,
    )
    wigner_time_delay: WignerTimeDelayData = attrs.field(repr=False)
    wigner_time_delay_correlations: WignerTimeDelayCorrelationsData = attrs.field(
        repr=False
    )

    @classmethod
    def create_raw(
        cls,
        *,
        simulation: ResonanceStatisticsContext,
    ) -> ResonanceStatisticsBuffers:
        return ResonanceStatisticsBuffers(
            resonance_centers=ResonanceHistogram.create_raw(
                resonance_density=simulation.compound.resonance_density,
            ),
            resonance_widths=WidthHistogram.create_raw(
                support=simulation.width_histogram_support,
                num_bins=simulation.width_histogram_num_bins,
            ),
            nn_spacings=ResonanceSpacingHistogram.create_raw(
                ensemble=simulation.compound.ensemble,
            ),
            complex_energies=ComplexEnergyHistogram.create_raw(
                center=sum(simulation.compound.ensemble.spectral_support)
                / 2
                / simulation.compound.ensemble.spectral_radius,
            ),
            form_factors=FormFactorsData.create_raw(
                ensemble=simulation.compound.ensemble,
                file_name="resonance_form_factors",
                degeneracy=simulation.compound.ensemble.eigval_degeneracy,
            ),
            wigner_time_delay=WignerTimeDelayData.create_raw(
                ensemble=simulation.compound.ensemble,
                num_open_channels=simulation.compound.num_open_channels,
            ),
            wigner_time_delay_correlations=WignerTimeDelayCorrelationsData(
                file_name="wigner_time_delay_correlations",
                num_open_channels=simulation.compound.num_open_channels,
                center_energy=cast(float, simulation.center_energy),
                mean_level_spacing=simulation.mean_level_spacing,
                epsilon_over_d=simulation.epsilon_over_d,
                theory_epsilon_over_d=cast(RealSeries, simulation.theory_epsilon_over_d),
                jackknife_blocks=simulation.jackknife_blocks,
            ),
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        simulation: ResonanceStatisticsContext,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> UnfoldedResonanceStatisticsBuffers:
        suffix = f"_degree_{polynomial_degree}" if polynomial_degree is not None else ""
        return UnfoldedResonanceStatisticsBuffers(
            polynomial_degree=polynomial_degree,
            resonance_centers=ResonanceHistogram.create_unfolded(
                file_name=f"resonance_histogram_{unfolding}_unfolded{suffix}",
                dimension=simulation.compound.ensemble.dimension,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            nn_spacings=ResonanceSpacingHistogram.create_unfolded(
                file_name=f"resonance_spacing_histogram_{unfolding}_unfolded{suffix}",
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            form_factors=FormFactorsData.create_unfolded(
                file_name=f"resonance_form_factors_{unfolding}_unfolded{suffix}",
                dimension=simulation.compound.ensemble.dimension,
                degeneracy=simulation.compound.ensemble.eigval_degeneracy,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            gaussian_windowed_form_factors=FormFactorsData.create_unfolded(
                file_name=f"resonance_form_factors_gaussian_windowed_{unfolding}_unfolded{suffix}",
                dimension=simulation.compound.ensemble.dimension,
                degeneracy=simulation.compound.ensemble.eigval_degeneracy,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
                gaussian_window_width=simulation.gaussian_window_width,
            ),
        )

    def __iter__(self) -> Iterator[Data]:
        yield self.resonance_centers
        yield self.resonance_widths
        yield self.nn_spacings
        yield self.complex_energies
        yield self.form_factors
        yield self.wigner_time_delay
        yield self.wigner_time_delay_correlations

    def accumulate_raw_resonances(
        self,
        resonance_centers: np.ndarray[tuple[int], np.dtype[np.floating]],
        resonance_widths: np.ndarray[tuple[int], np.dtype[np.floating]],
        *,
        ensemble: ManyBodyEnsemble,
        weisskopf: FloatFunction,
    ) -> None:
        resonance_widths = nonnegative_widths(
            resonance_widths, scale=ensemble.spectral_radius
        )
        self.resonance_centers.add_histogram_contribution(resonance_centers)
        self.wigner_time_delay.add_resonance_contribution(
            resonance_centers, resonance_widths
        )
        self.wigner_time_delay_correlations.add_resonance_contribution(
            resonance_centers, resonance_widths
        )
        local_density = ensemble.spectral_density.weight_pdf(resonance_centers)
        scale = weisskopf(resonance_centers)
        eligible = (
            np.isfinite(scale)
            & (scale > 0)
            & np.isfinite(local_density)
            & (local_density > 0)
        )
        normalized = (
            resonance_widths[eligible]
            * ensemble.dimension
            * local_density[eligible]
            / scale[eligible]
        )
        if not np.all(np.isfinite(normalized)):
            raise ValueError("Normalized pole widths exceed floating-point range.")
        self.resonance_widths.add_histogram_contribution(
            normalized,
            excluded_count=int(np.count_nonzero(~eligible)),
        )
        nn_spacings = nearest_neighbor_spacings(
            resonance_centers,
            degeneracy=ensemble.eigval_degeneracy,
        )
        self.nn_spacings.add_histogram_contribution(nn_spacings)
        self.complex_energies.add_histogram_contribution(
            x_data=resonance_centers / ensemble.spectral_radius,
            y_data=(
                resonance_widths
                * ensemble.dimension
                * ensemble.spectral_density.weight_pdf(resonance_centers)
            ),
        )
        self.form_factors.compute_moment_contributions(resonance_centers)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceStatisticsBuffers:
    polynomial_degree: int | None = attrs.field(default=None)
    resonance_centers: ResonanceHistogram = attrs.field(repr=False)
    nn_spacings: ResonanceSpacingHistogram = attrs.field(repr=False)
    form_factors: FormFactorsData = attrs.field(repr=False)
    gaussian_windowed_form_factors: FormFactorsData = attrs.field(repr=False)

    def __iter__(self) -> Iterator[Data]:
        yield self.resonance_centers
        yield self.nn_spacings
        yield self.form_factors
        yield self.gaussian_windowed_form_factors

    def accumulate_unfolded_resonances(
        self,
        resonance_centers: np.ndarray[tuple[int], np.dtype[np.floating]],
        resonance_widths: np.ndarray[tuple[int], np.dtype[np.floating]],
        *,
        cdf: FloatFunction,
        ensemble: ManyBodyEnsemble,
    ) -> None:
        unfolded_resonance_centers = unfold_values(
            resonance_centers,
            cdf=cdf,
            dimension=ensemble.dimension,
        )
        self.resonance_centers.add_histogram_contribution(unfolded_resonance_centers)
        nn_spacings = nearest_neighbor_spacings(
            unfolded_resonance_centers,
            degeneracy=ensemble.eigval_degeneracy,
        )
        self.nn_spacings.add_histogram_contribution(nn_spacings)
        self.form_factors.compute_moment_contributions(unfolded_resonance_centers)
        self.gaussian_windowed_form_factors.compute_moment_contributions(
            unfolded_resonance_centers
        )
