import logging
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from pathlib import Path
from typing import cast, override

import attrs
import numpy as np
from numpy.typing import DTypeLike

from ...conversion import SourceDict
from ...ensembles import ManyBodyEnsemble, RandomMatrixEnsemble
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from ..unfolding import (
    TruncatedPolynomialCDFFactory,
    truncated_polynomial_degree_range,
    unfold_values,
)
from .batch_uncertainty import LossBatchAccumulator
from .cdo_estimate.cdo_estimate_data import (
    CDOEstimateData,
    CoherenceIndices,
    EvolutionWorkspace,
    to_basis_index,
    to_coherence_indices,
    to_evolution_dtype,
)
from .cdo_estimate.cdo_estimate_plot import CDO_LABELS, CDOEstimatePlot
from .mean_state_plots import (
    MeanStateTraceDistancePlot,
    PurityPlot,
    VonNeumannEntropyPlot,
)
from .spectral_form_factors_references import (
    SpectralReference,
    load_spectral_reference,
    prepare_analytic_form_factors,
    prepare_cdo_form_factors,
)
from .survival_probability import SurvivalProbabilityPlot

LOGGER = logging.getLogger(__name__)


def load_cdo_estimate_simulation(*, directory: str | Path) -> CDOEstimateSimulation:
    return CDOEstimateSimulation.load(directory)


def plot_cdo_estimate_simulation(
    *,
    directory: str | Path,
    show_uncertainty: bool = True,
) -> None:
    simulation = load_cdo_estimate_simulation(directory=directory)
    simulation.plot(
        directory,
        show_uncertainty=show_uncertainty,
    )


def run_cdo_estimate_simulation(
    *,
    ensemble: ManyBodyEnsemble,
    realizs: int,
    indices: tuple[int, ...] | None = None,
    spectral_reference: SpectralReference | str | Path,
    initial_state_index: int = 0,
    coherence_indices: Sequence[tuple[int, int]] = (),
    evolution_dtype: DTypeLike = "complex64",
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    show_uncertainty: bool = True,
) -> CDOEstimateSimulation:
    simulation = CDOEstimateSimulation(
        ensemble=ensemble,
        realizs=realizs,
        indices=indices,
        spectral_reference=spectral_reference,
        initial_state_index=initial_state_index,
        coherence_indices=coherence_indices,
        evolution_dtype=evolution_dtype,
    )
    simulation.execute()
    destination_directory = simulation.save(directory)
    if plot:
        simulation.plot(
            destination_directory,
            show_uncertainty=show_uncertainty,
        )
    return simulation


def _resolve_spectral_reference(
    source: SpectralReference | SourceDict | str | Path,
    simulation: object,
) -> SpectralReference:
    return SpectralReference.create(
        source, ensemble=cast(CDOEstimateSimulation, simulation).ensemble
    )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CDOEstimateSimulation(Simulation):
    ensemble: ManyBodyEnsemble = attrs.field(
        converter=ManyBodyEnsemble.create,
    )

    initial_state_index: int = attrs.field(
        default=0,
        converter=to_basis_index,
    )
    coherence_indices: CoherenceIndices = attrs.field(
        default=(),
        converter=to_coherence_indices,
    )
    evolution_dtype: np.dtype[np.complexfloating] = attrs.field(
        default=np.dtype("complex64"),
        converter=to_evolution_dtype,
    )

    spectral_reference: SpectralReference = attrs.field(
        converter=cast(
            Callable[
                [SpectralReference | SourceDict | str | Path],
                SpectralReference,
            ],
            attrs.Converter(_resolve_spectral_reference, takes_self=True),
        ),
        repr=False,
    )

    raw_data: CDOEstimateData = attrs.field(
        init=False,
        repr=False,
    )
    wgt_unfolded_data: CDOEstimateData = attrs.field(
        init=False,
        repr=False,
    )
    var_unfolded_data: tuple[CDOEstimateData, ...] = attrs.field(
        init=False,
        repr=False,
    )

    @override
    def __attrs_post_init__(self) -> None:
        if not 0 <= self.initial_state_index < self.ensemble.dimension:
            raise ValueError("`initial_state_index` is outside the Hilbert space.")

        object.__setattr__(
            self,
            "raw_data",
            self._prepare_data(
                CDOEstimateData.create_raw(
                    ensemble=self.ensemble,
                    initial_state_index=self.initial_state_index,
                    coherence_indices=self.coherence_indices,
                )
            ),
        )
        object.__setattr__(
            self,
            "wgt_unfolded_data",
            self._prepare_data(
                CDOEstimateData.create_unfolded(
                    ensemble=self.ensemble,
                    initial_state_index=self.initial_state_index,
                    coherence_indices=self.coherence_indices,
                    unfolding="weight",
                )
            ),
        )
        object.__setattr__(
            self,
            "var_unfolded_data",
            tuple(
                self._prepare_data(
                    CDOEstimateData.create_unfolded(
                        ensemble=self.ensemble,
                        initial_state_index=self.initial_state_index,
                        coherence_indices=self.coherence_indices,
                        unfolding="variate",
                        polynomial_degree=degree,
                    )
                )
                for degree in truncated_polynomial_degree_range(
                    max_degree=self.ensemble.max_spectral_polynomial_degree
                )
                if ("variate", degree) in self.spectral_reference.unfoldings
            ),
        )
        available = {data.polynomial_degree for data in self.var_unfolded_data}
        omitted = (
            set(range(1, self.ensemble.max_spectral_polynomial_degree + 1)) - available
        )
        if omitted:
            LOGGER.info("Omitting unavailable variate degrees: %s", sorted(omitted))
        super().__attrs_post_init__()

    @cached_property
    def _cdf_factory(self) -> TruncatedPolynomialCDFFactory:
        return TruncatedPolynomialCDFFactory(
            density=self.ensemble.spectral_density,
            degrees=tuple(
                cast(int, data.polynomial_degree) for data in self.var_unfolded_data
            ),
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
    def __iter__(self) -> Iterator[CDOEstimateData]:
        yield self.raw_data
        yield self.wgt_unfolded_data
        yield from self.var_unfolded_data

    @override
    def plot(
        self,
        directory: str | Path,
        /,
        *,
        show_uncertainty: bool = True,
    ) -> None:
        if self.execution_state is not ExecutionState.COMPLETE:
            raise RuntimeError("A simulation may be plotted only after execution.")
        directory = Path(directory)
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")
        if self.ensemble.dyson_index in (0, 4):
            LOGGER.warning(
                "CDO formulas for beta=%d remain experimental and unvalidated by the GOE/GUE derivations.",
                self.ensemble.dyson_index,
            )
        for data in self:
            SurvivalProbabilityPlot(
                data=data, context=self.manifest, show_uncertainty=show_uncertainty
            ).plot(directory / data.to_path.parent)
            for observable_plot in (
                PurityPlot,
                VonNeumannEntropyPlot,
                MeanStateTraceDistancePlot,
            ):
                observable_plot(
                    data=data, context=self.manifest, show_uncertainty=show_uncertainty
                ).plot(directory / data.to_path.parent)
            for quantity in CDO_LABELS:
                CDOEstimatePlot(
                    data=data,
                    context=self.manifest,
                    form_factors=data.prepared_form_factors,
                    quantity=quantity,
                    show_uncertainty=show_uncertainty,
                ).plot(directory / data.to_path.parent)

    @override
    def _execute(self) -> None:
        if not self.raw_data.reference_bound:
            reference = load_spectral_reference(
                directory=self.spectral_reference.directory, ensemble=self.ensemble
            )
            if reference.unfoldings != self.spectral_reference.unfoldings:
                raise ValueError("The selected spectral-reference layout has changed.")
            for data in self:
                data.bind_form_factors(
                    prepare_cdo_form_factors(
                        data,
                        reference,
                        spectral_radius=self.ensemble.spectral_radius,
                    )
                )
        dimension = self.ensemble.dimension
        density = self.ensemble.spectral_density
        workspace = None
        batches = self._create_batch_accumulators()
        for eigenvalues, eigenvectors in self.ensemble.eigsys_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            evolution_vectors = self._prepare_evolution_vectors(eigenvectors)
            if workspace is None:
                workspace = EvolutionWorkspace(
                    dimension,
                    evolution_vectors.dtype,
                    min(min(data.time_chunk_size, data.num_times) for data in self),
                )
            self.raw_data.accumulate_eigensystem(
                eigenvalues,
                evolution_vectors,
                workspace=workspace,
                population_observer=batches[0].add,
            )
            weight_levels = unfold_values(
                eigenvalues, cdf=density.weight_cdf, dimension=dimension
            )
            self.wgt_unfolded_data.accumulate_eigensystem(
                weight_levels,
                evolution_vectors,
                workspace=workspace,
                population_observer=batches[1].add,
            )
            coefficients = density.compute_variate_coeffs(eigenvalues)
            variate_cdfs = self._cdf_factory.build_interpolators_from_coeffs(coefficients)
            for cdf, data, batch in zip(
                variate_cdfs, self.var_unfolded_data, batches[2:], strict=True
            ):
                levels = unfold_values(eigenvalues, cdf=cdf, dimension=dimension)
                data.accumulate_eigensystem(
                    levels,
                    evolution_vectors,
                    workspace=workspace,
                    population_observer=batch.add,
                )

        for batch in batches:
            batch.finish()
        self._finalize()

    def _prepare_evolution_vectors(self, eigenvectors: np.ndarray) -> np.ndarray:
        dtype = (
            self.evolution_dtype
            if np.iscomplexobj(eigenvectors)
            else np.dtype(self.evolution_dtype.char.lower())
        )
        return np.asarray(eigenvectors, dtype=dtype, order="F")

    def _create_batch_accumulators(self) -> tuple[LossBatchAccumulator, ...]:
        return tuple(
            LossBatchAccumulator(
                data,
                self.realizs,
                prepare_analytic_form_factors(
                    data, spectral_radius=self.ensemble.spectral_radius
                ),
            )
            for data in self
        )

    def _prepare_data(self, data: CDOEstimateData) -> CDOEstimateData:
        reference = self.spectral_reference
        object.__setattr__(data, "reference_directory", str(reference.directory))
        object.__setattr__(
            data,
            "reference_labels",
            (reference.label, "GOE (analytic)", "GUE (analytic)", "GSE (analytic)"),
        )
        object.__setattr__(
            data, "reference_dyson_indices", (reference.dyson_index, 1, 2, 4)
        )
        if reference.form_factors:
            data.bind_form_factors(
                prepare_cdo_form_factors(
                    data, reference, spectral_radius=self.ensemble.spectral_radius
                )
            )
        return data
