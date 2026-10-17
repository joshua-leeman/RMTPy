from collections.abc import Iterator
from typing import TYPE_CHECKING, override

import attrs
import numpy as np

from ...ensembles import ManyBodyEnsemble
from ...polynomials import FloatFunction
from ..base_data import Data
from ..form_factors import FormFactorsData
from ..statistics import nearest_neighbor_spacings
from ..unfolding import unfold_values, unfold_widths
from .complex_energy_histogram import ComplexEnergyHistogram
from .resonance_histogram import ResonanceHistogram
from .resonance_spacing_histogram import ResonanceSpacingHistogram
from .width_histogram import WidthHistogram

if TYPE_CHECKING:
    from . import resonance_statistics_simulation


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

    @classmethod
    def create_raw(
        cls,
        *,
        simulation: resonance_statistics_simulation.ResonanceStatisticsSimulation,
    ) -> ResonanceStatisticsBuffers:
        return ResonanceStatisticsBuffers(
            resonance_centers=ResonanceHistogram.create_raw(
                resonance_density=simulation.compound.resonance_density,
            ),
            resonance_widths=WidthHistogram.create_raw(),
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
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        simulation: resonance_statistics_simulation.ResonanceStatisticsSimulation,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> UnfoldedResonanceStatisticsBuffers:
        suffix = f"_degree_{polynomial_degree}" if polynomial_degree is not None else ""
        buffers = UnfoldedResonanceStatisticsBuffers(
            polynomial_degree=polynomial_degree,
            resonance_centers=ResonanceHistogram.create_unfolded(
                file_name=f"resonance_histogram_{unfolding}_unfolded{suffix}",
                dimension=simulation.compound.ensemble.dimension,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            resonance_widths=WidthHistogram.create_unfolded(
                file_name=f"width_histogram_{unfolding}_unfolded{suffix}",
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            nn_spacings=ResonanceSpacingHistogram.create_unfolded(
                file_name=f"resonance_spacing_histogram_{unfolding}_unfolded{suffix}",
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            complex_energies=ComplexEnergyHistogram.create_unfolded(
                file_name=f"complex_energy_histogram_{unfolding}_unfolded{suffix}",
                center=sum(simulation.compound.ensemble.spectral_support)
                / 2
                / simulation.compound.ensemble.spectral_radius,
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

        return buffers

    def accumulate_raw_resonances(
        self,
        resonance_centers: np.ndarray[tuple[int], np.dtype[np.floating]],
        resonance_widths: np.ndarray[tuple[int], np.dtype[np.floating]],
        *,
        ensemble: ManyBodyEnsemble,
    ) -> None:
        self.resonance_centers.add_histogram_contribution(resonance_centers)
        self.resonance_widths.add_histogram_contribution(
            resonance_widths / ensemble.spectral_radius,
        )
        nn_spacings = nearest_neighbor_spacings(
            resonance_centers,
            degeneracy=ensemble.eigval_degeneracy,
        )
        self.nn_spacings.add_histogram_contribution(nn_spacings)
        self.complex_energies.add_histogram_contribution(
            x_data=resonance_centers / ensemble.spectral_radius,
            y_data=resonance_widths / ensemble.spectral_radius,
        )
        self.form_factors.compute_moment_contributions(resonance_centers)

    def __iter__(self) -> Iterator[Data]:
        yield self.resonance_centers
        yield self.resonance_widths
        yield self.nn_spacings
        yield self.complex_energies
        yield self.form_factors


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedResonanceStatisticsBuffers(ResonanceStatisticsBuffers):
    gaussian_windowed_form_factors: FormFactorsData = attrs.field(
        validator=attrs.validators.instance_of(FormFactorsData),
        repr=False,
    )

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
        unfolded_resonance_widths = unfold_widths(
            resonance_widths,
            centers=resonance_centers,
            cdf=cdf,
            dimension=ensemble.dimension,
        )
        self.resonance_centers.add_histogram_contribution(unfolded_resonance_centers)
        self.resonance_widths.add_histogram_contribution(unfolded_resonance_widths)
        nn_spacings = nearest_neighbor_spacings(
            unfolded_resonance_centers,
            degeneracy=ensemble.eigval_degeneracy,
        )
        self.nn_spacings.add_histogram_contribution(nn_spacings)
        self.complex_energies.add_histogram_contribution(
            x_data=resonance_centers / ensemble.spectral_radius,
            y_data=unfolded_resonance_widths,
        )
        self.form_factors.compute_moment_contributions(unfolded_resonance_centers)
        self.gaussian_windowed_form_factors.compute_moment_contributions(
            unfolded_resonance_centers,
        )

    @override
    def __iter__(self) -> Iterator[Data]:
        yield from super().__iter__()
        yield self.gaussian_windowed_form_factors
