from collections.abc import Iterable, Iterator
from pathlib import Path
from time import perf_counter
from typing import Literal, cast, override

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...compounds._scattering import ReactionMatrixWorkspace, ScatteringWorkspace
from ...compounds.base_compound import MatrixFloatFunction
from ...grids import refine_energy_grid_near_zero
from ...naming import indices_label, number_token
from ...scattering import (
    ChannelIndices,
    ComplexSeries,
    RealSeries,
    to_absorption,
)
from ...validators import is_finite_number
from ..base_data import Data
from ..base_simulation import DEFAULT_OUTPUT_ROOT, Simulation
from ..correlation_statistics import validate_correlation_compound
from ..coupling_sweep import (
    DEFAULT_COUPLING_MULTIPLIERS,
    CouplingSweepSimulation,
)
from ..enums import ExecutionState
from ..scattering_diagnostics import (
    accuracy_options,
    copy_accuracy,
    validate_accuracy_options,
)
from ..scattering_theory import (
    evaluate_scattering_correlations,
    predict_scattering_inputs,
    stored_scattering_inputs,
)
from ..theory_lifecycle import finalize_theory, prepare_transmission_theory
from .coordinates import to_weisskopf_grid
from .fluctuation_statistics import (
    to_inelastic_indices,
    to_jackknife_blocks,
)
from .scattering_correlations import (
    ScatteringCorrelationsPlot,
)
from .scattering_correlations.scattering_correlations_data import (
    ScatteringCorrelationsData,
    to_correlation_indices,
)
from .scattering_fluctuations import ScatteringFluctuationsPlot

NUM_THEORY_POINTS: int = 101  # Base grid; central refinement adds 50 points.


def load_scattering_correlations_simulation(
    *,
    directory: str | Path,
) -> ScatteringCorrelationsSimulation:
    return ScatteringCorrelationsSimulation.load(directory)


def plot_scattering_correlations_simulation(
    *,
    directory: str | Path,
    show_uncertainty: bool = True,
    overwrite: bool = False,
) -> None:
    simulation = load_scattering_correlations_simulation(directory=directory)
    simulation.plot(directory, show_uncertainty=show_uncertainty, overwrite=overwrite)


def run_scattering_correlations_simulation(
    *,
    compound: CompoundEnsemble,
    correlation_indices: Iterable[ChannelIndices],
    epsilon_over_gamma_w: RealSeries,
    realizs: int,
    indices: tuple[int, ...] | None = None,
    coupling_multipliers: object = DEFAULT_COUPLING_MULTIPLIERS,
    center_energy: float | None = None,
    absorption: float | None = 0.0,
    inelastic_indices: Iterable[tuple[int, int]] | None = None,
    jackknife_blocks: int = 16,
    theory_epsilon_over_gamma_w: RealSeries | None = None,
    theory_inner_order: int = 64,
    theory_inner_mode: str = "auto",
    theory_max_inner_order: int | None = None,
    theory_on_nonconvergence: str = "warn",
    theory_atol: float = 1e-7,
    theory_rtol: float = 1e-6,
    compute_theory: bool = True,
    directory: str | Path = DEFAULT_OUTPUT_ROOT,
    plot: bool = False,
    show_uncertainty: bool = True,
) -> ScatteringCorrelationsSimulation:
    simulation = ScatteringCorrelationsSimulation(
        compute_theory=compute_theory,
        compound=compound,
        correlation_indices=correlation_indices,
        epsilon_over_gamma_w=epsilon_over_gamma_w,
        realizs=realizs,
        indices=indices,
        coupling_multipliers=coupling_multipliers,
        center_energy=center_energy,
        absorption=absorption,
        inelastic_indices=inelastic_indices,
        jackknife_blocks=jackknife_blocks,
        theory_epsilon_over_gamma_w=theory_epsilon_over_gamma_w,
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


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ScatteringCorrelationsResult:
    coupling_multiplier: float
    data: ScatteringCorrelationsData

    def __iter__(self) -> Iterator[ScatteringCorrelationsData]:
        yield self.data


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ScatteringCorrelationsSimulation(
    CouplingSweepSimulation[ScatteringCorrelationsResult]
):
    compute_theory: bool = attrs.field(
        default=True, validator=attrs.validators.instance_of(bool)
    )
    compound: CompoundEnsemble = attrs.field(
        converter=CompoundEnsemble.create, validator=validate_correlation_compound
    )
    correlation_indices: tuple[ChannelIndices, ...] = attrs.field(
        converter=to_correlation_indices
    )
    epsilon_over_gamma_w: RealSeries = attrs.field(
        converter=to_weisskopf_grid, repr=False
    )
    theory_epsilon_over_gamma_w: RealSeries | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(to_weisskopf_grid),
        repr=False,
    )
    center_energy: float | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(float),
        validator=attrs.validators.optional(is_finite_number),
    )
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

    absorption: float = attrs.field(default=0.0, converter=to_absorption)
    inelastic_indices: tuple[tuple[int, int], ...] | None = attrs.field(
        default=None, converter=attrs.converters.optional(to_inelastic_indices)
    )
    jackknife_blocks: int = attrs.field(default=16, converter=to_jackknife_blocks)

    mean_level_spacing: float = attrs.field(init=False)
    energies: RealSeries | ComplexSeries = attrs.field(init=False, repr=False)
    energy_routes: tuple[np.ndarray, ...] = attrs.field(init=False, repr=False)

    @override
    def __attrs_post_init__(self) -> None:
        validate_accuracy_options(self)
        ensemble = self.compound.ensemble
        if any(
            not 0 <= index < self.compound.num_open_channels
            for indices in self.correlation_indices
            for index in indices
        ):
            raise ValueError(
                "`correlation_indices` contains a channel outside the compound."
            )

        center = self.center_energy
        if center is None:
            center = sum(ensemble.spectral_support) / 2

        density_values = ensemble.spectral_density.weight_pdf(np.array([center]))
        density = float(cast(np.floating, density_values[0]))
        if not np.isfinite(density) or density <= 0:
            raise ValueError("The midpoint spectral density must be positive and finite.")

        theory_grid = self.theory_epsilon_over_gamma_w
        if theory_grid is None:
            theory_grid = np.linspace(
                float(cast(np.floating, self.epsilon_over_gamma_w[0])),
                float(cast(np.floating, self.epsilon_over_gamma_w[-1])),
                NUM_THEORY_POINTS,
            )
            # The symmetric helper adds 50 positive interior nodes; its endpoints
            # at zero and the tenth base interval already belong to the base grid.
            theory_grid = refine_energy_grid_near_zero(
                theory_grid,
                half_width=float(theory_grid[10]),
                scale=float(theory_grid[10]) / 100,
                num_points=103,
            )
        spacing = 1 / (ensemble.dimension * density)
        object.__setattr__(self, "center_energy", center)
        object.__setattr__(self, "mean_level_spacing", spacing)
        object.__setattr__(self, "energies", np.empty(0))
        object.__setattr__(self, "energy_routes", ())

        results = []
        for multiplier in self.coupling_multipliers:
            data = ScatteringCorrelationsData(
                center_energy=center,
                num_open_channels=self.compound.num_open_channels,
                epsilon_over_gamma_w=self.epsilon_over_gamma_w,
                theory_epsilon_over_gamma_w=theory_grid,
                correlation_indices=self.correlation_indices,
                mean_level_spacing=spacing,
                absorption=self.absorption,
                inelastic_indices=self.inelastic_indices,
                jackknife_blocks=self.jackknife_blocks,
                file_name="scattering_correlations",
                coupling_multiplier=multiplier,
            )
            results.append(
                ScatteringCorrelationsResult(coupling_multiplier=multiplier, data=data)
            )
        object.__setattr__(self, "_results", tuple(results))
        object.__setattr__(
            self,
            "theory_epsilon_over_gamma_w",
            results[0].data.theory_epsilon_over_gamma_w,
        )
        super().__attrs_post_init__()

    @property
    @override
    def to_path(self) -> Path:
        inelastic = np.asarray(self._results[0].data.inelastic_indices, dtype=np.int64)
        return (
            super().to_path
            / f"absorption_{number_token(self.absorption)}"
            / indices_label(inelastic, name="inelastic_indices")
            / f"center_energy_{number_token(cast(float, self.center_energy))}"
        )

    @override
    def __iter__(self) -> Iterator[ScatteringCorrelationsData]:
        for result in self._results:
            yield from result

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
            destination = directory / data.to_path.parent
            for component in range(len(self.correlation_indices)):
                a, b, c, d = self.correlation_indices[component]
                component_destination = destination / f"indices_{a}_{b}_{c}_{d}"
                for part in ("real", "imag"):
                    ScatteringCorrelationsPlot(
                        data=data,
                        component_index=component,
                        context=self.manifest,
                        part=part,
                        show_uncertainty=show_uncertainty,
                        overwrite=overwrite,
                    ).plot(component_destination)
            for pair in range(len(data.inelastic_indices)):
                a, b = data.inelastic_indices[pair]
                for observable in ("cross_section", "non_gaussian"):
                    ScatteringFluctuationsPlot(
                        data=data,
                        component_index=pair,
                        observable=cast(
                            Literal["cross_section", "non_gaussian"],
                            observable,
                        ),
                        context=self.manifest,
                        show_uncertainty=show_uncertainty,
                        overwrite=overwrite,
                    ).plot(destination / f"indices_{a}_{b}_{a}_{b}")

    def _prepare_sampling(self) -> None:
        prepare_transmission_theory(self)
        self._rebuild_energy_routes()

    def _rebuild_energy_routes(self) -> None:
        local_energies = []
        lower, upper = self.compound.ensemble.spectral_support
        for data in self:
            width = data.weisskopf_width
            if not np.isfinite(width) or width <= 0:
                raise ValueError(
                    "The theoretical Weisskopf width must be positive and finite."
                )
            expected = data.epsilon_over_gamma_w * width
            expected_theory = data.theory_epsilon_over_gamma_w * width
            if (
                not np.array_equal(expected, data.physical_separations)
                or not np.array_equal(expected_theory, data.theory_physical_separations)
                or data.theory_weisskopf_estimate
                != float(np.sum(data.theory_transmission_coefficients) / (2 * np.pi))
            ):
                raise ValueError(
                    "Saved Weisskopf scale and physical probes do not agree."
                )
            extent = max(float(expected[-1]), float(expected_theory[-1])) / 2
            if (
                data.center_energy - extent <= lower
                or data.center_energy + extent >= upper
            ):
                raise ValueError(
                    "All scattering energies must lie inside the spectral support."
                )
            energies = np.unique(
                np.r_[
                    data.center_energy - expected / 2, data.center_energy + expected / 2
                ]
            )
            if len(energies) != 2 * len(expected) - 1:
                raise ValueError(
                    "Physical scattering probes must be distinct and representable."
                )
            local_energies.append(energies)
        union = np.unique(np.concatenate(local_energies))
        routes = tuple(np.searchsorted(union, energies) for energies in local_energies)
        if self.absorption:
            shift = self.absorption * self.mean_level_spacing / (4 * np.pi)
            if not np.isfinite(shift) or shift <= 0:
                raise ValueError(
                    "The absorption energy shift must be positive and representable."
                )
            union = union.astype(np.complex128) + 1j * shift
        for array in (union, *routes):
            array.flags.writeable = False
        object.__setattr__(self, "energies", union)
        object.__setattr__(self, "energy_routes", routes)

    @override
    def _merge_auxiliary(self, source: Simulation) -> None:
        if not self.energy_routes:
            self._rebuild_energy_routes()

    @override
    def _load_auxiliary(self, directory: Path) -> None:
        self._rebuild_energy_routes()

    @override
    def _execute(self) -> None:
        self._prepare_sampling()
        start = perf_counter()
        ensemble = self.compound.ensemble
        shape = (
            len(self.energies),
            self.compound.num_open_channels,
            self.compound.num_open_channels,
        )
        reaction_workspace = ReactionMatrixWorkspace(
            shape,
            ensemble.dimension,
            ensemble.complex_dtype,
            complex_energies=bool(self.absorption),
        )
        local_shape = (2 * len(self.epsilon_over_gamma_w) - 1, *shape[1:])
        scattering_workspace = ScatteringWorkspace(local_shape, ensemble.complex_dtype)
        accumulation_seconds = 0.0
        for eigenvalues, eigenvectors in ensemble.eigsys_stream(
            indices=self.indices, observe=self._observe_draw
        ):
            coupling, conjugated = self.compound._rotate_coupling_matrix_by_eigvecs(
                eigenvectors
            )
            reaction = reaction_workspace.evaluate(
                self.energies, eigenvalues, coupling, conjugated
            )
            for result, route in zip(self._results, self.energy_routes, strict=True):
                matrices = scattering_workspace.scattering(
                    reaction[route], result.coupling_multiplier**2
                )
                accumulate_start = perf_counter()
                self._accumulate_scattering(matrices, result.data)
                accumulation_seconds += perf_counter() - accumulate_start
        self.manifest.execution["monte_carlo_seconds"] = (
            perf_counter() - start - accumulation_seconds
        )
        self.manifest.execution["accumulation_seconds"] = accumulation_seconds
        self._finalize()

    def _accumulate_scattering(
        self, matrices: MatrixFloatFunction, data: ScatteringCorrelationsData
    ) -> None:
        data.accumulate_scattering(
            matrices,
            first_indices=data.first_indices,
            second_indices=data.second_indices,
            center_index=data.center_index,
            num_energies=2 * len(data.epsilon_over_gamma_w) - 1,
        )

    @override
    def _finalize(self) -> None:
        statistics_start = perf_counter()
        super()._finalize()
        self.manifest.execution["statistics_seconds"] = perf_counter() - statistics_start
        finalize_theory(self)

    def _compute_theory(self) -> None:
        timings = {}
        for result in self._results:
            start = perf_counter()
            self._finalize_result(result.data)
            timings[str(result.coupling_multiplier)] = perf_counter() - start
        self.manifest.execution["theory_seconds_by_multiplier"] = timings

    @override
    def _transmission_theory_data(self) -> tuple[Data, ...]:
        return tuple(self)

    def _compute_transmission_theory(self) -> None:
        for result in self._results:
            data = result.data
            inputs = predict_scattering_inputs(
                compound=self.compound,
                coupling_multiplier=data.coupling_multiplier,
                center_energy=data.center_energy,
            )
            data.theory_mean_s[:] = inputs.mean_s
            data.theory_transmission_coefficients[:] = inputs.transmissions
            data.theory_transmission_diagnostics[:] = inputs.prediction.diagnostics[0]
            estimate = float(np.sum(inputs.transmissions) / (2 * np.pi))
            if not np.isfinite(estimate) or estimate <= 0:
                raise ValueError(
                    "The theoretical Weisskopf width must be positive and finite."
                )
            object.__setattr__(data, "theory_weisskopf_estimate", estimate)
            width = data.mean_level_spacing * estimate
            data.physical_separations[:] = data.epsilon_over_gamma_w * width
            data.theory_physical_separations[:] = data.theory_epsilon_over_gamma_w * width
            object.__setattr__(
                data, "theory_model_identifier", inputs.prediction.model_identifier
            )
            object.__setattr__(data, "theory_backend", inputs.prediction.backend)
            object.__setattr__(data, "theory_reference_energy", inputs.energy)

    def _finalize_result(self, data: ScatteringCorrelationsData) -> None:
        inputs = stored_scattering_inputs(data)
        inelastic_components = tuple((a, b, a, b) for a, b in data.inelastic_indices)
        components = tuple(
            dict.fromkeys((*data.correlation_indices, *inelastic_components))
        )
        requested = len(data.correlation_indices)
        inelastic_rows = np.array(
            [components.index(row) for row in inelastic_components], dtype=np.intp
        )
        all_messages, inelastic_messages = [], []
        references = evaluate_scattering_correlations(
            inputs=inputs,
            epsilon_over_d=data.theory_epsilon_over_gamma_w
            * data.theory_weisskopf_estimate,
            correlation_indices=components,
            absorption=self.absorption,
            inner_order=self.theory_inner_order,
            **accuracy_options(self),
            atol=self.theory_atol,
            rtol=self.theory_rtol,
        )
        for theory, grid in enumerate(references):
            data.theory_correlation[theory] = grid.value[:requested]
            data.theory_outer_error[theory] = grid.outer_error[:requested]
            copy_accuracy(
                data,
                grid,
                index=(theory,),
                selection=(slice(None, requested), slice(None)),
                work_index=(theory,),
            )
            copy_accuracy(
                data,
                grid,
                prefix="theory_inelastic",
                index=(theory,),
                selection=(inelastic_rows, slice(None)),
            )
            data.theory_inelastic_correlation[theory] = grid.value[inelastic_rows]
            data.theory_cross_section_correlation[theory] = (
                np.abs(data.theory_inelastic_correlation[theory]) ** 2
            )
            data.theory_inelastic_outer_error[theory] = grid.outer_error[inelastic_rows]
            object.__setattr__(data, "theory_inner_order", grid.inner_order)
            all_messages.append(
                tuple(
                    tuple("\n".join(notes) for notes in row)
                    for row in grid.messages[:requested]
                )
            )
            inelastic_messages.append(
                tuple(
                    tuple("\n".join(notes) for notes in grid.messages[row])
                    for row in inelastic_rows
                )
            )
        object.__setattr__(data, "theory_messages", tuple(all_messages))
        object.__setattr__(data, "theory_inelastic_messages", tuple(inelastic_messages))
