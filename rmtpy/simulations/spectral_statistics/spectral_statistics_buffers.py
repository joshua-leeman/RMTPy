from collections.abc import Iterator
from typing import Protocol, override

import attrs

from ...ensembles.many_body_ensemble import ManyBodyEnsemble, RealEigenvalues
from ..base_data import Data
from ..form_factors import FormFactorsData
from ..statistics import nearest_neighbor_spacings
from .nn_spacings_histogram import SpacingsHistogram
from .spectral_histogram import SpectralHistogram


class SpectralStatisticsContext(Protocol):
    @property
    def ensemble(self) -> ManyBodyEnsemble: ...

    @property
    def gaussian_window_width(self) -> float: ...


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SpectralStatisticsBuffers:
    polynomial_degree: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            (attrs.validators.instance_of(int), attrs.validators.ge(1)),
        ),
    )
    levels: SpectralHistogram = attrs.field(
        validator=attrs.validators.instance_of(SpectralHistogram),
        repr=False,
    )
    nn_spacings: SpacingsHistogram = attrs.field(
        validator=attrs.validators.instance_of(SpacingsHistogram),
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
        simulation: SpectralStatisticsContext,
    ) -> SpectralStatisticsBuffers:
        return SpectralStatisticsBuffers(
            levels=SpectralHistogram.create_raw(
                spectral_density=simulation.ensemble.spectral_density,
            ),
            nn_spacings=SpacingsHistogram.create_raw(ensemble=simulation.ensemble),
            form_factors=FormFactorsData.create_raw(
                ensemble=simulation.ensemble,
                file_name="spectral_form_factors",
                degeneracy=simulation.ensemble.eigval_degeneracy,
            ),
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        simulation: SpectralStatisticsContext,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> UnfoldedSpectralStatisticsBuffers:
        suffix = f"_degree_{polynomial_degree}" if polynomial_degree is not None else ""
        return UnfoldedSpectralStatisticsBuffers(
            polynomial_degree=polynomial_degree,
            levels=SpectralHistogram.create_unfolded(
                file_name=f"spectral_histogram_{unfolding}_unfolded{suffix}",
                dimension=simulation.ensemble.dimension,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            nn_spacings=SpacingsHistogram.create_unfolded(
                file_name=f"spacings_histogram_{unfolding}_unfolded{suffix}",
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            form_factors=FormFactorsData.create_unfolded(
                file_name=f"spectral_form_factors_{unfolding}_unfolded{suffix}",
                dimension=simulation.ensemble.dimension,
                degeneracy=simulation.ensemble.eigval_degeneracy,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            ),
            gaussian_windowed_form_factors=FormFactorsData.create_unfolded(
                file_name=f"spectral_form_factors_gaussian_windowed_{unfolding}_unfolded{suffix}",
                dimension=simulation.ensemble.dimension,
                degeneracy=simulation.ensemble.eigval_degeneracy,
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
                gaussian_window_width=simulation.gaussian_window_width,
            ),
        )

    def __iter__(self) -> Iterator[Data]:
        yield self.levels
        yield self.nn_spacings
        yield self.form_factors

    def accumulate_eigenvalues(
        self,
        eigvals: RealEigenvalues,
        *,
        degeneracy: int = 1,
    ) -> None:
        self.levels.add_histogram_contribution(eigvals)
        nn_spacings = nearest_neighbor_spacings(eigvals, degeneracy=degeneracy)
        self.nn_spacings.add_histogram_contribution(nn_spacings)
        self.form_factors.compute_moment_contributions(eigvals)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class UnfoldedSpectralStatisticsBuffers(SpectralStatisticsBuffers):
    gaussian_windowed_form_factors: FormFactorsData = attrs.field(
        validator=attrs.validators.instance_of(FormFactorsData),
        repr=False,
    )

    @override
    def __iter__(self) -> Iterator[Data]:
        yield from super().__iter__()
        yield self.gaussian_windowed_form_factors

    @override
    def accumulate_eigenvalues(
        self,
        eigvals: RealEigenvalues,
        *,
        degeneracy: int = 1,
    ) -> None:
        super().accumulate_eigenvalues(eigvals, degeneracy=degeneracy)
        self.gaussian_windowed_form_factors.compute_moment_contributions(eigvals)
