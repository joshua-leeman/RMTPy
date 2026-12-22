from collections.abc import Iterable, Iterator
from functools import cached_property
from pathlib import Path
from time import perf_counter
from typing import Literal, cast, override

import attrs
import numpy as np
from scipy.sparse import diags_array

from ...compounds import CompoundEnsemble, SYKCompoundEnsemble
from ...compounds._scattering import ReactionMatrixWorkspace, ScatteringWorkspace
from ...compounds.fermionic_compound import FermionicCompoundEnsemble
from ...ensembles import RandomMatrixEnsemble
from ...naming import build_hashed_id, grid_label, indices_label
from ..base_data import Data
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..enums import ExecutionState
from ..scattering_diagnostics import (
    accuracy_options,
    validate_accuracy_options,
)
from ..scattering_theory import predict_scattering_inputs, stored_scattering_inputs
from ..theory_lifecycle import finalize_theory
from .couplings import (
    DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS,
    ChannelPairs,
    normalize_compound_profile,
    theory_coupling_grid,
    to_channel_pairs,
    to_coupling_alphas,
    to_coupling_multipliers,
    to_inner_order,
)
from .elastic_enhancement_factor_data import (
    ElasticEnhancementFactorData,
    _SimulationContext,
    to_jackknife_blocks,
)
from .elastic_enhancement_factor_plot import ElasticEnhancementFactorPlot
from .elastic_enhancement_factor_theory import (
    RealSeries,
    correlation_enhancement_reference,
    elastic_enhancement_reference,
    positive_tolerance,
    to_ericson_t,
)
from .plot_references import (
    PLOT_REFERENCE_PATH,
    EnhancementPlotReferences,
    compute_plot_references,
)


def _validate_compound(_: object, _attribute: object, compound: CompoundEnsemble) -> None:
    if not 2 <= compound.num_open_channels <= compound.ensemble.dimension:
        raise ValueError(
            "The channel count must be between two and the Hilbert-space dimension."
        )
    if not isinstance(compound, FermionicCompoundEnsemble):
        return
    if isinstance(compound, SYKCompoundEnsemble):
        compound.validate_channels()
        return
    coupling = compound.conjugated_coupling_matrix
    values = np.asarray(coupling.data, dtype=np.complex128)
    tolerance = 128 * np.finfo(compound.ensemble.real_dtype).eps
    scale = float(np.max(np.abs(values), initial=0.0))
    if np.any(np.abs(values.imag) > tolerance * scale):
        raise ValueError(
            "Enhancement comparisons require real channel couplings in the comparison basis."
        )
    gram = coupling @ coupling.conj().T
    off_diagonal = gram - diags_array(gram.diagonal())
    scale = float(np.max(np.abs(gram.diagonal()), initial=0.0))
    if np.any(np.abs(off_diagonal.data) > tolerance * scale):
        raise ValueError(
            "Enhancement comparisons require orthogonal channels and a diagonal mean S."
        )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ElasticEnhancementFactorSimulation(Simulation):
    compute_theory: bool = attrs.field(
        default=True, validator=attrs.validators.instance_of(bool)
    )
    compound: CompoundEnsemble = attrs.field(
        converter=normalize_compound_profile, validator=_validate_compound
    )
    coupling_multipliers: RealSeries = attrs.field(
        factory=lambda: to_coupling_multipliers(
            DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS
        ),
        converter=to_coupling_multipliers,
    )
    channel_pairs: ChannelPairs = attrs.field(
        default=((0, 1),), converter=to_channel_pairs
    )
    jackknife_blocks: int = attrs.field(default=16, converter=to_jackknife_blocks)
    ericson_t: RealSeries | None = attrs.field(default=None)
    theory_coupling_multipliers: RealSeries | None = attrs.field(default=None)
    theory_inner_order: int = attrs.field(
        default=64, converter=to_inner_order, validator=attrs.validators.ge(8)
    )
    theory_inner_mode: str = attrs.field(
        default="auto", validator=attrs.validators.in_(("auto", "fixed"))
    )
    theory_max_inner_order: int | None = attrs.field(default=None)
    theory_on_nonconvergence: str = attrs.field(
        default="warn", validator=attrs.validators.in_(("warn", "raise"))
    )
    theory_atol: float = attrs.field(default=1e-9, converter=positive_tolerance)
    theory_rtol: float = attrs.field(default=1e-8, converter=positive_tolerance)

    data: ElasticEnhancementFactorData = attrs.field(init=False, repr=False)
    plot_references: EnhancementPlotReferences | None = attrs.field(
        default=None, init=False, repr=False
    )

    @override
    def __attrs_post_init__(self) -> None:
        validate_accuracy_options(self)
        if any(
            i >= self.compound.num_open_channels
            for pair in self.channel_pairs
            for i in pair
        ):
            raise ValueError("Channel pair contains a channel outside the compound.")

        _ = self.mean_level_spacing
        grid = (
            np.linspace(0, self.compound.num_open_channels, 401)
            if self.ericson_t is None
            else self.ericson_t
        )
        object.__setattr__(self, "ericson_t", to_ericson_t(grid))
        object.__setattr__(
            self,
            "theory_coupling_multipliers",
            theory_coupling_grid(
                self.theory_coupling_multipliers,
                sampled=self.coupling_multipliers,
                baseline_alpha=self.compound.coupling_alpha,
            ),
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scale_squared = self.coupling_multipliers**2
            couplings = (
                cast(RealSeries, self.theory_coupling_multipliers)[:, None]
                * self.compound.couplings
            )
        if not np.all(np.isfinite(scale_squared) & (scale_squared > 0)) or not np.all(
            np.isfinite(couplings)
        ):
            raise ValueError(
                "Effective couplings and their squares must be finite and representable."
            )

        context = cast(_SimulationContext, cast(object, self))
        object.__setattr__(
            self, "data", ElasticEnhancementFactorData.create(simulation=context)
        )
        super().__attrs_post_init__()

    @cached_property
    def coupling_alphas(self) -> RealSeries:
        alphas = to_coupling_alphas(
            self.compound.coupling_alpha + 2 * np.log10(self.coupling_multipliers)
        )
        alphas.flags.writeable = False
        return alphas

    @cached_property
    def mean_level_spacing(self) -> float:
        ensemble = self.compound.ensemble
        lower, upper = ensemble.spectral_support
        density = float(ensemble.spectral_density.weight_pdf(np.array([0.0]))[0])
        if not lower < 0 < upper or not np.isfinite(density) or density <= 0:
            raise ValueError(
                "E=0 must be inside the support with positive finite spectral density."
            )
        return 1 / (ensemble.dimension * density)

    @property
    @override
    def _rmg(self) -> RandomMatrixEnsemble:
        return self.compound.ensemble

    @property
    @override
    def _root_for_outputs(self) -> Path:
        root = super()._root_for_outputs / self.compound.source_path
        if not np.all(self.compound.couplings == self.compound.couplings[0]):
            root /= f"couplingsID_{build_hashed_id(self.compound.couplings)}"
        return root

    @property
    @override
    def to_path(self) -> Path:
        return (
            super().to_path
            / f"coupling_multipliersID_{build_hashed_id(self.coupling_multipliers)}"
            / indices_label(np.array(self.channel_pairs), name="channel_pairs")
            / f"jackknife_blocks_{self.jackknife_blocks}"
            / grid_label(cast(RealSeries, self.ericson_t), name="ericson_t")
            / f"theory_couplingsID_{build_hashed_id(cast(RealSeries, self.theory_coupling_multipliers))}"
            / f"theoryID_{build_hashed_id(np.array([self.theory_inner_order, self.theory_atol, self.theory_rtol]))}"
        )

    @override
    def __iter__(self) -> Iterator[ElasticEnhancementFactorData]:
        yield self.data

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
        for data in self:
            if not (directory / data.to_path).is_file():
                raise ValueError(f"Saved data `{data.file_name}` is missing.")
        for data in self:
            for pair_index, (a, b) in enumerate(self.channel_pairs):
                destination = directory / data.to_path.parent / f"indices_{a}_{b}"
                for coordinate, comparison in (
                    ("coupling", "correlation"),
                    ("transmission", "correlation"),
                    ("transmission", "ericson"),
                ):
                    ElasticEnhancementFactorPlot(
                        data=data,
                        context=self.manifest,
                        pair_index=pair_index,
                        coordinate=cast(Literal["coupling", "transmission"], coordinate),
                        comparison=cast(Literal["correlation", "ericson"], comparison),
                        show_uncertainty=show_uncertainty,
                        overwrite=overwrite,
                        plot_references=self.plot_references,
                    ).plot(destination)

    @override
    def _execute(self) -> None:
        start = perf_counter()
        ensemble = self.compound.ensemble
        energies = np.array([0.0])
        shape = (1, self.compound.num_open_channels, self.compound.num_open_channels)
        reaction_workspace = ReactionMatrixWorkspace(
            shape, ensemble.dimension, ensemble.complex_dtype, complex_energies=False
        )
        scattering_workspace = ScatteringWorkspace(shape, ensemble.complex_dtype)
        for eigenvalues, eigenvectors in ensemble.eigsys_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            coupling, conjugated_coupling = (
                self.compound._rotate_coupling_matrix_by_eigvecs(eigenvectors)
            )
            reaction = reaction_workspace.evaluate(
                energies, eigenvalues, coupling, conjugated_coupling
            )
            self.data.accumulate_realization(
                scattering_workspace.scattering(reaction, float(multiplier**2))[0]
                for multiplier in self.coupling_multipliers
            )
        self.manifest.execution["monte_carlo_seconds"] = perf_counter() - start
        self._finalize()

    @override
    def _finalize(self) -> None:
        start = perf_counter()
        super()._finalize()
        self.manifest.execution["statistics_seconds"] = perf_counter() - start
        finalize_theory(self)

    @override
    def _transmission_theory_data(self) -> tuple[Data, ...]:
        return (self.data,)

    @override
    def _save_auxiliary(self, directory: Path) -> tuple[Path, ...]:
        if not self.data.theory_computed:
            return ()
        # Aggregation can reuse the primary theory, but its new measurements
        # have different horizontal errors and therefore different plot limits.
        if self.plot_references is None:
            if "aggregation" not in self.manifest.execution:
                # A legacy run may legitimately have no auxiliary references.
                return ()
            self._prepare_plot_references()
        self.plot_references.save(directory=directory)
        return (self.plot_references.to_path,)

    @override
    def _load_auxiliary(self, directory: Path) -> None:
        path = directory / PLOT_REFERENCE_PATH
        if path.is_file():
            references = EnhancementPlotReferences.load(path)
            if (
                references.realizs != self.data.realizs
                or references.channel_pairs != self.data.channel_pairs
                or references.num_open_channels != self.data.num_open_channels
            ):
                raise ValueError(
                    "Saved plot references do not match the enhancement data."
                )
            object.__setattr__(self, "plot_references", references)

    def _prepare_plot_references(self) -> None:
        start = perf_counter()
        object.__setattr__(self, "plot_references", compute_plot_references(self))
        self.manifest.execution["plot_theory_seconds"] = perf_counter() - start

    def _compute_transmission_theory(self) -> None:
        data = self.data
        predictions = [
            predict_scattering_inputs(
                compound=self.compound, coupling_multiplier=float(multiplier)
            )
            for multiplier in data.theory_coupling_multipliers
        ]
        data.theory_mean_s[:] = np.array([item.mean_s for item in predictions])
        data.theory_transmission_coefficients[:] = np.array(
            [item.transmissions for item in predictions]
        )
        data.theory_transmission_diagnostics[:] = np.array(
            [item.prediction.diagnostics[0] for item in predictions]
        )
        data.theory_total_transmission[:] = np.sum(
            data.theory_transmission_coefficients, axis=-1
        )
        source = predictions[0].prediction
        object.__setattr__(data, "theory_model_identifier", source.model_identifier)
        object.__setattr__(data, "theory_backend", source.backend)

    def _compute_theory(self) -> None:
        start = perf_counter()
        references = [
            elastic_enhancement_reference(
                cast(RealSeries, self.ericson_t),
                dyson_index=beta,
                atol=self.theory_atol,
                rtol=self.theory_rtol,
            )
            for beta in self.data.ericson_dyson_indices
        ]
        for data in self:
            data.ericson_enhancement[:] = np.array([item.value for item in references])
            data.ericson_absolute_error[:] = np.array(
                [item.absolute_error for item in references]
            )
            object.__setattr__(
                data, "ericson_messages", tuple(item.messages for item in references)
            )
        prediction = correlation_enhancement_reference(
            compound=self.compound,
            coupling_multipliers=cast(RealSeries, self.theory_coupling_multipliers),
            channel_pairs=self.channel_pairs,
            inner_order=self.theory_inner_order,
            **accuracy_options(self),
            atol=self.theory_atol,
            rtol=self.theory_rtol,
            prepared_inputs=tuple(
                stored_scattering_inputs(self.data, index)
                for index in range(len(self.data.theory_coupling_multipliers))
            ),
        )
        data = self.data
        for name in (
            "elastic_variance",
            "inelastic_variance",
            "enhancement",
            "elastic_outer_error",
            "inelastic_outer_error",
            "elastic_inner_error_estimate",
            "inelastic_inner_error_estimate",
            "elastic_accuracy_status",
            "inelastic_accuracy_status",
            "elastic_inner_order_used",
            "inelastic_inner_order_used",
            "inner_evaluations",
        ):
            getattr(data, "theory_" + name)[:] = getattr(prediction, name)
        for name in ("elastic_messages", "inelastic_messages"):
            object.__setattr__(data, "theory_" + name, getattr(prediction, name))
        self._prepare_plot_references()
        self.manifest.execution["theory_seconds"] = perf_counter() - start


def load_elastic_enhancement_factor_simulation(
    *, directory: str | Path
) -> ElasticEnhancementFactorSimulation:
    return ElasticEnhancementFactorSimulation.load(directory)


def plot_elastic_enhancement_factor_simulation(
    *, directory: str | Path, show_uncertainty: bool = True, overwrite: bool = False
) -> None:
    simulation = load_elastic_enhancement_factor_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty, overwrite=overwrite)


def run_elastic_enhancement_factor_simulation(
    *,
    compound: CompoundEnsemble,
    realizs: int,
    indices: tuple[int, ...] | None = None,
    channel_pairs: Iterable[tuple[int, int]] = ((0, 1),),
    coupling_multipliers: object = DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS,
    jackknife_blocks: int = 16,
    ericson_t: RealSeries | None = None,
    theory_coupling_multipliers: RealSeries | None = None,
    theory_inner_order: int = 64,
    theory_inner_mode: str = "auto",
    theory_max_inner_order: int | None = None,
    theory_on_nonconvergence: str = "warn",
    theory_atol: float = 1e-9,
    theory_rtol: float = 1e-8,
    compute_theory: bool = True,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    show_uncertainty: bool = True,
) -> ElasticEnhancementFactorSimulation:
    simulation = ElasticEnhancementFactorSimulation(
        compute_theory=compute_theory,
        compound=compound,
        realizs=realizs,
        indices=indices,
        channel_pairs=channel_pairs,
        coupling_multipliers=coupling_multipliers,
        jackknife_blocks=jackknife_blocks,
        ericson_t=ericson_t,
        theory_coupling_multipliers=theory_coupling_multipliers,
        theory_inner_order=theory_inner_order,
        theory_inner_mode=theory_inner_mode,
        theory_max_inner_order=theory_max_inner_order,
        theory_on_nonconvergence=theory_on_nonconvergence,
        theory_atol=theory_atol,
        theory_rtol=theory_rtol,
    )
    simulation.execute()
    destination = simulation.save(directory)
    if plot:
        simulation.plot(destination, show_uncertainty=show_uncertainty)
    return simulation
