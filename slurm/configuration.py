import ast
import json
import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import cast

import attrs
import numpy as np

from rmtpy import api, sampling
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.compounds.base_compound import COMPOUND_REGISTRY
from rmtpy.conversion import AttrsFields, SourceDict, canonicalize_source_dict
from rmtpy.draws import draw_index, unsigned
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, ManyBodyEnsemble, Poisson
from rmtpy.ensembles.base_ensemble import ENSEMBLE_REGISTRY
from rmtpy.plans import validate_capacity
from rmtpy.power import window_spec
from rmtpy.records import Plan, Run
from rmtpy.sampling import ordered_indices, partition
from rmtpy.serialization import json_value, unwrap_json_value
from rmtpy.simulations import (
    ElasticEnhancementFactorSimulation,
    ScatteringCorrelationsSimulation,
    Simulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.base_simulation import SimulationManifest
from rmtpy.simulations.enums import ExecutionState

from .validation import reject_unknown_keys, validate_mapping, validate_positive_integer

ENSEMBLE_TYPES: dict[str, type[ManyBodyEnsemble]] = {
    "goe": GOE,
    "gaussianorthogonalensemble": GOE,
    "gue": GUE,
    "gaussianunitaryensemble": GUE,
    "gse": GSE,
    "gaussiansymplecticensemble": GSE,
    "bdgc": BdGC,
    "bogoliubovdegennescensemble": BdGC,
    "bdgd": BdGD,
    "bogoliubovdegennesdensemble": BdGD,
    "poisson": Poisson,
    "poissonensemble": Poisson,
    "syk": SYK,
    "sachdevyekitaev": SYK,
    "sachdevyekitaevensemble": SYK,
}

COMPOUND_TYPES: dict[str, type[CompoundEnsemble]] = {
    "compound": CompoundEnsemble,
    "compoundensemble": CompoundEnsemble,
    "poissoncompound": PoissonCompoundEnsemble,
    "poissoncompoundensemble": PoissonCompoundEnsemble,
    "sykcompound": SYKCompoundEnsemble,
    "sykcompoundensemble": SYKCompoundEnsemble,
}

SIMULATION_TYPES: dict[str, type[Simulation]] = {
    "elasticenhancementfactor": ElasticEnhancementFactorSimulation,
    "timedelaystatistics": TimeDelayStatisticsSimulation,
    "scatteringcorrelations": ScatteringCorrelationsSimulation,
}

SIMULATION_ARGUMENTS: dict[str, tuple[set[str], set[str]]] = {
    "elasticenhancementfactor": (
        {
            "compute_theory",
            "channel_pairs",
            "coupling_multipliers",
            "jackknife_blocks",
            "ericson_t",
            "theory_coupling_multipliers",
            "theory_inner_order",
            "theory_inner_mode",
            "theory_max_inner_order",
            "theory_on_nonconvergence",
            "theory_atol",
            "theory_rtol",
        },
        set(),
    ),
    "spectra": (
        {"coordinate", "window", "degree", "times"},
        set(),
    ),
    "states": (
        {"fields", "coordinate", "initial", "times", "tile", "evolution"},
        {"fields", "coordinate", "initial", "times"},
    ),
    "resonances": (
        {"fields", "coordinate", "contacts", "multipliers", "power"},
        {"fields", "coordinate", "contacts", "multipliers"},
    ),
    "widths": (
        {
            "fields",
            "coordinate",
            "contacts",
            "states",
            "channels",
            "multipliers",
            "totals",
            "histogram",
        },
        {
            "fields",
            "coordinate",
            "contacts",
            "states",
            "channels",
            "multipliers",
            "totals",
        },
    ),
    "timedelaystatistics": (
        {
            "energies",
            "spectral_overlay",
            "coupling_multipliers",
            "raw_log_delay_range",
            "unfolded_log_delay_range",
            "delay_num_bins",
        },
        {"energies"},
    ),
    "transmission": (
        {
            "fields",
            "coordinate",
            "contacts",
            "multipliers",
            "energies",
            "pairs",
            "columns",
            "tile",
        },
        {"fields", "coordinate", "contacts", "multipliers", "energies"},
    ),
    "scatteringcorrelations": (
        {
            "compute_theory",
            "correlation_indices",
            "epsilon_over_gamma_w",
            "coupling_multipliers",
            "center_energy",
            "theory_epsilon_over_gamma_w",
            "theory_inner_order",
            "theory_inner_mode",
            "theory_max_inner_order",
            "theory_on_nonconvergence",
            "theory_atol",
            "theory_rtol",
            "absorption",
            "inelastic_indices",
            "jackknife_blocks",
        },
        {"correlation_indices", "epsilon_over_gamma_w"},
    ),
}


def normalize_name(value: str, /) -> str:
    if not isinstance(cast(object, value), str):
        raise TypeError("Names must be strings.")
    return re.sub(r"[\s_-]+", "", value).lower()


def parse_mapping(value: str | None, /, *, label: str) -> dict[str, object]:
    if value is None:
        return {}

    try:
        decoded = cast(object, json.loads(value))
    except json.JSONDecodeError:
        try:
            decoded = cast(object, ast.literal_eval(value))
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                f"{label} must be a JSON or Python-literal mapping."
            ) from exc

    return validate_mapping(decoded, label=label)


def _pop_name(mapping: dict[str, object], /, *, label: str) -> str | None:
    names = [key for key in ("name", "type") if key in mapping]
    if len(names) > 1:
        raise ValueError(f"{label} may contain only one of `name` or `type`.")
    if not names:
        return None

    value = mapping.pop(names[0])
    if not isinstance(value, str) or value.strip() == "":
        raise TypeError(f"{label} name must be a nonempty string.")

    return value


def _rename_aliases(
    mapping: dict[str, object],
    aliases: Mapping[str, str],
    /,
) -> None:
    for alias, canonical_name in aliases.items():
        if alias not in mapping:
            continue
        if canonical_name in mapping:
            raise ValueError(
                f"Use only one of `{alias}` and `{canonical_name}` in a mapping."
            )
        mapping[canonical_name] = mapping.pop(alias)


def _build_ensemble(
    mapping: Mapping[str, object],
    /,
) -> ManyBodyEnsemble:
    arguments = dict(mapping)
    ensemble_name = _pop_name(arguments, label="Ensemble")
    if ensemble_name is None:
        raise ValueError("Ensemble input requires a `name`.")

    _rename_aliases(
        arguments,
        {
            "N": "num_majoranas",
            "J": "interaction_strength",
            "max_degree": "max_spectral_polynomial_degree",
            "parity": "is_even_parity",
        },
    )
    if arguments.get("seed") is None:
        raise ValueError("Distributed sampling requires an explicit seed.")
    try:
        ensemble_cls = ENSEMBLE_TYPES[normalize_name(ensemble_name)]
    except KeyError as exc:
        choices = ", ".join(("GOE", "GUE", "GSE", "BdGC", "BdGD", "Poisson", "SYK"))
        raise ValueError(
            f"Unknown ensemble {ensemble_name!r}; choose one of {choices}."
        ) from exc

    try:
        ensemble_factory = cast(Callable[..., ManyBodyEnsemble], ensemble_cls)
        ensemble = ensemble_factory(**arguments)
    except TypeError as exc:
        raise TypeError(f"Invalid parameters for {ensemble_cls.__name__}: {exc}") from exc

    return ensemble


def _build_compound(
    mapping: Mapping[str, object],
    /,
    *,
    ensemble: ManyBodyEnsemble,
) -> CompoundEnsemble:
    arguments = dict(mapping)
    compound_name = _pop_name(arguments, label="Compound")
    _rename_aliases(
        arguments,
        {
            "Nf": "num_free_complex_fermions",
            "v": "couplings",
        },
    )
    if "ensemble" in arguments:
        raise ValueError("Pass the ensemble through `--ensemble`, not `--compound`.")

    if compound_name is None:
        if isinstance(ensemble, SYK):
            compound_cls = SYKCompoundEnsemble
        elif isinstance(ensemble, Poisson):
            compound_cls = PoissonCompoundEnsemble
        else:
            compound_cls = CompoundEnsemble
    else:
        try:
            compound_cls = COMPOUND_TYPES[normalize_name(compound_name)]
        except KeyError as exc:
            choices = ", ".join(("Compound", "PoissonCompound", "SYKCompound"))
            raise ValueError(
                f"Unknown compound {compound_name!r}; choose one of {choices}."
            ) from exc

    try:
        compound_factory = cast(Callable[..., CompoundEnsemble], compound_cls)
        compound = compound_factory(ensemble=ensemble, **arguments)
    except TypeError as exc:
        raise TypeError(f"Invalid parameters for {compound_cls.__name__}: {exc}") from exc

    if (
        isinstance(compound, SYKCompoundEnsemble)
        and compound.num_free_complex_fermions is not None
        and (
            compound.ensemble.is_even_parity
            != (compound.num_free_complex_fermions % 2 == 0)
        )
    ):
        raise ValueError(
            "SYK parity and `num_free_complex_fermions` must agree: "
            + "use an even `Nf` for even parity or an odd `Nf` for odd parity."
        )

    return compound


def infer_job_name(ensemble: Mapping[str, object], /) -> str:
    name = str(ensemble.get("name", ensemble.get("type", "rmtpy")))
    normalized = normalize_name(name)
    num_majoranas = ensemble.get("N", ensemble.get("num_majoranas"))
    if normalized in {"syk", "sachdevyekitaev", "sachdevyekitaevensemble"}:
        q = ensemble.get("q")
        if q is not None and num_majoranas is not None:
            return f"syk{q}_{num_majoranas}"
    if num_majoranas is not None:
        return f"{normalized}_{num_majoranas}"
    return normalized or "rmtpy"


@attrs.frozen(kw_only=True, weakref_slot=False)
class SpectralRequest:
    ensemble: dict
    indices: tuple[int, ...] = attrs.field(converter=tuple)
    realizs: int
    plan_id: str

    def plan(self) -> Plan:
        ensemble = _build_ensemble(self.ensemble)
        plan = api.plan(
            ensemble,
            "spectra",
            sequence=ensemble.sequence,
            measurements={"coordinate": "raw", "fields": ("energies",)},
        )
        if plan.id != self.plan_id:
            raise ValueError("Spectral plan does not match its generation law.")
        return plan


def _state_plan(ensemble: ManyBodyEnsemble, measurements: dict) -> Plan:
    measurements = validate_mapping(measurements, label="State measurements")
    times = np.asarray(measurements.get("times"), dtype=object)
    if times.ndim != 1 or any(
        isinstance(time, bool)
        or not isinstance(time, int | float | np.integer | np.floating)
        or time != float(time)
        for time in times
    ):
        raise ValueError("Provide physical times representable in binary64.")
    return api.plan(
        ensemble, "states", sequence=ensemble.sequence, measurements=measurements
    )


def _check_histogram(plan, request):
    if set(request) != {"strength", "state", "channel", "scale", "edges"}:
        raise ValueError("Specify the histogram series, scale and edges")
    strength, state, channel, scale = (
        request[k] for k in ("strength", "state", "channel", "scale")
    )
    edges = np.asarray(request["edges"])
    if (
        type(strength) is not int
        or not 0 <= strength < len(plan.multipliers)
        or type(state) is not int
        or state not in plan.states
        or not (
            (type(channel) is int and channel in plan.channels)
            or (channel == "total" and plan.totals)
        )
        or not (
            scale in ("mean", "raw")
            or (type(scale) in (int, float) and np.isfinite(scale) and scale > 0)
        )
        or edges.ndim != 1
        or edges.size < 2
        or edges.dtype.kind not in "fiu"
        or edges[0] < 0
        or not np.isfinite(edges).all()
        or not np.all(np.diff(edges.astype(float)) > 0)
    ):
        raise ValueError("Invalid width histogram")


def _tail(store, prefix: str, plan: Plan, count: int) -> range:
    if not isinstance(prefix, str) or not re.fullmatch("[a-f0-9]{64}", prefix):
        raise ValueError("Name the saved prefix by its run ID.")
    run = api.load(prefix, store=store)
    if not isinstance(run, Run) or run.plan.measurement_id != plan.measurement_id:
        raise ValueError("The saved prefix requires the same measurement.")
    return sampling.continuation_indices(run, sequence=plan.sequence, count=count)


@attrs.frozen(kw_only=True, weakref_slot=False)
class ContactRequest(SpectralRequest):
    experiment: str
    measurements: dict
    prefix: str | None

    def plan(self):
        if self.experiment not in ("resonances", "widths", "transmission"):
            raise ValueError("Expected a physical contact measurement")
        ensemble = _build_ensemble(self.ensemble)
        plan = api.plan(
            ensemble,
            self.experiment,
            sequence=ensemble.sequence,
            measurements=self.measurements,
        )
        if plan.id != self.plan_id:
            raise ValueError("Physical preparation or selection changed")
        return plan

    def validate_prefix(self, store):
        if self.prefix is not None and self.indices != tuple(
            _tail(store, self.prefix, self.plan(), self.realizs)
        ):
            raise ValueError("Continuation indices must follow the named prefix.")


@attrs.frozen(kw_only=True, weakref_slot=False)
class StateRequest(SpectralRequest):
    measurements: dict
    basis: str
    time_unit: str
    precision: str
    prefix: str | None

    def plan(self) -> Plan:
        plan = _state_plan(_build_ensemble(self.ensemble), self.measurements)
        if (
            self.plan_id != plan.id
            or self.basis != plan.generation.basis
            or self.time_unit != f"1/{plan.generation.energy_unit}"
            or self.precision != plan.generation.precision
            or "tile" not in self.measurements
            or "evolution" not in self.measurements
        ):
            raise ValueError("State request differs from its bound plan.")
        return plan

    def validate_prefix(self, store) -> None:
        if self.prefix is not None and self.indices != tuple(
            _tail(store, self.prefix, self.plan(), self.realizs)
        ):
            raise ValueError("Continuation indices must follow the named prefix.")


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class ScientificSpec:
    manifest: SimulationManifest | SpectralRequest = attrs.field(
        converter=deepcopy,
        validator=attrs.validators.instance_of((SimulationManifest, SpectralRequest)),
        repr=False,
    )
    tasks: int
    directory: str = attrs.field(
        default="outputs",
        validator=(attrs.validators.instance_of(str), attrs.validators.min_len(1)),
    )
    plot: bool = attrs.field(default=True, validator=attrs.validators.instance_of(bool))
    plot_arguments: dict[str, object] = attrs.field(factory=dict, converter=deepcopy)

    def __attrs_post_init__(self) -> None:
        validate_positive_integer(self.tasks, label="tasks")
        unsigned(self.tasks, bits=32, name="tasks")
        if any(character in self.directory for character in ("\n", "\r", "\0")):
            raise ValueError("Output paths may not contain newlines or NUL characters.")
        if isinstance(self.manifest, SpectralRequest):
            validate_positive_integer(self.manifest.realizs, label="realizs")
            if (
                self.indices != ordered_indices(self.indices)
                or self.total_realizs != self.manifest.realizs
            ):
                raise ValueError(
                    "Assignment requires sorted distinct indices and matching count."
                )
            validate_capacity(self.manifest.plan(), workers=1, count=self.total_realizs)
            if (
                isinstance(self.manifest, ContactRequest)
                and self.manifest.experiment == "widths"
            ):
                histogram = validate_mapping(self.plot_arguments, label="Histogram")
                if self.plot or histogram:
                    _check_histogram(self.manifest.plan(), histogram)
                return
            if isinstance(self.manifest, StateRequest) or (
                isinstance(self.manifest, ContactRequest)
                and self.manifest.experiment == "transmission"
            ):
                if validate_mapping(self.plot_arguments, label="Plot arguments"):
                    raise ValueError("These figures use the measured physical grid.")
                return
            arguments = validate_mapping(self.plot_arguments, label="Power")
            reject_unknown_keys(
                arguments, SIMULATION_ARGUMENTS["spectra"][0], label="power"
            )
            if self.plot and not arguments:
                raise ValueError("Provide a power grid to plot scheduled spectra.")
            if arguments:
                if "times" not in arguments:
                    raise ValueError("Specify the power grid.")
                coordinate = arguments.get("coordinate", "raw")
                degree = arguments.get("degree")
                if coordinate not in ("raw", "ensemble", "fit") or (
                    coordinate == "fit"
                ) != ("degree" in arguments):
                    raise ValueError(
                        "Select a spectral coordinate and a degree for fits only."
                    )
                if coordinate == "fit":
                    validate_positive_integer(degree, label="degree")
                if isinstance(self.manifest, ContactRequest) and coordinate != "raw":
                    raise ValueError("Scheduled pole powers require physical times")
                window_spec(arguments.get("window"))
                times = np.asarray(arguments["times"])
                if (
                    times.ndim != 1
                    or not times.size
                    or times.dtype.kind not in "iuf"
                    or not np.all(np.isfinite(times))
                    or isinstance(self.manifest, ContactRequest)
                    and np.any(times < 0)
                ):
                    raise ValueError("Expected finite power times.")
            return
        if set(self.manifest.configuration) != {"module", "type", "parameters"}:
            raise ValueError(
                "Simulation configuration fields do not match the required structure."
            )
        if self.manifest.execution != {"execution_state": ExecutionState.NEW}:
            raise ValueError("The scientific specification requires a fresh manifest.")

        simulation_type = self.manifest.simulation_class
        if simulation_type not in SIMULATION_TYPES.values():
            raise ValueError(
                "The scientific specification uses an unsupported simulation."
            )
        parameters = cast(dict[str, object], self.manifest.configuration["parameters"])
        allowed = {
            field.name
            for field in cast(AttrsFields, attrs.fields(simulation_type))
            if field.init
        }
        reject_unknown_keys(parameters, allowed, label="simulation parameter")
        if set(parameters) != allowed:
            raise ValueError(
                "The scientific specification is missing simulation parameters."
            )
        validate_positive_integer(parameters["realizs"], label="realizs")
        if parameters["realizs"] != self.total_realizs:
            raise ValueError("Manifest realization count must match the index set.")
        if self.indices != ordered_indices(self.indices):
            raise ValueError("Manifest indices must be in increasing order.")

        self._validate_ensemble_configuration(parameters)

        arguments = validate_mapping(self.plot_arguments, label="Plot arguments")
        allowed_plot: set[str] = (
            {"spectral_overlay"}
            if simulation_type is TimeDelayStatisticsSimulation
            else set()
        )
        reject_unknown_keys(arguments, allowed_plot, label="plot argument")
        if "spectral_overlay" in arguments:
            overlay = validate_mapping(
                arguments["spectral_overlay"], label="Spectral overlay"
            )
            if (
                set(overlay) != {"store", "estimates"}
                or not isinstance(overlay["store"], str)
                or not overlay["store"]
                or not isinstance(overlay["estimates"], list)
                or not overlay["estimates"]
                or not all(
                    isinstance(identifier, str)
                    and re.fullmatch("[a-f0-9]{64}", identifier)
                    for identifier in overlay["estimates"]
                )
            ):
                raise ValueError("Provide a spectral store and saved estimate IDs.")

    def _validate_ensemble_configuration(self, parameters: dict[str, object]) -> None:
        compound = cast(
            SourceDict, validate_mapping(parameters["compound"], label="Compound")
        )
        compound = canonicalize_source_dict(compound, registry=COMPOUND_REGISTRY)
        compound_parameters = validate_mapping(
            compound["parameters"], label="Compound parameters"
        )
        ensemble = validate_mapping(compound_parameters["ensemble"], label="Ensemble")
        ensemble = canonicalize_source_dict(
            cast(SourceDict, ensemble), registry=ENSEMBLE_REGISTRY
        )
        ensemble_parameters = validate_mapping(
            ensemble["parameters"], label="Ensemble parameters"
        )
        sequences = self.manifest.rng.get("sequences")
        if not isinstance(sequences, list) or len(sequences) != 1:
            raise ValueError("A job requires a single indexed sequence.")
        sequence = validate_mapping(sequences[0], label="Sequence")
        for name in ("seed", "stream"):
            value = unsigned(ensemble_parameters[name], bits=128, name=name)
            if unsigned(sequence[name], bits=128, name=name) != value:
                raise ValueError(f"Ensemble and manifest {name} must match.")
        expected_keys = {"measurement", "sequences", "failures", "contacts"}
        if set(self.manifest.rng) != expected_keys or set(sequence) != {
            "seed",
            "stream",
            "generation",
            "environment",
            "draws",
        }:
            raise ValueError("Unexpected simulation identity fields.")
        if sequence["draws"] != [] or self.manifest.rng["failures"] != []:
            raise ValueError("A job requires an unused sequence.")
        dtype = unwrap_json_value(ensemble_parameters["dtype"])
        if not isinstance(dtype, np.dtype):
            raise TypeError("Ensemble dtype must be an encoded NumPy dtype.")
        expected_dtype = {
            "real": np.dtype(dtype.char.lower()).name,
            "complex": np.dtype(dtype.char.upper()).name,
        }
        if self.manifest.dtype != expected_dtype:
            raise ValueError("Ensemble and manifest dtypes must match.")

    @classmethod
    def create(
        cls,
        *,
        simulation: str,
        ensemble: Mapping[str, object],
        compound: Mapping[str, object] | None = None,
        simulation_arguments: Mapping[str, object],
        realizs: int | None = None,
        indices: Sequence[int] | None = None,
        prefix: str | None = None,
        tasks: int,
        directory: str | Path = "outputs",
        plot: bool = True,
    ) -> ScientificSpec:
        simulation_name = normalize_name(simulation)
        try:
            allowed, required = SIMULATION_ARGUMENTS[simulation_name]
        except KeyError as exc:
            raise ValueError(f"Unknown simulation {simulation!r}.") from exc

        arguments = dict(simulation_arguments)
        reject_unknown_keys(arguments, allowed, label="simulation argument")
        missing = required - set(arguments)
        if missing:
            raise ValueError(f"Missing simulation arguments: `{tuple(sorted(missing))}`.")
        if (realizs is None) == (indices is None):
            raise ValueError("Specify either the total realizs or explicit indices.")
        if prefix is not None and (
            simulation_name not in ("states", "widths", "resonances", "transmission")
            or indices is not None
        ):
            raise ValueError(
                "Use a saved prefix with states, widths, resonances or transmission and an additional count."
            )
        if indices is None:
            validate_positive_integer(realizs, label="realizs")
            realizs = draw_index(realizs)
        else:
            indices = ordered_indices(indices)
            realizs = len(indices)
        validate_positive_integer(tasks, label="tasks")
        if not isinstance(cast(object, directory), str | Path):
            raise TypeError("`directory` must be a string or Path.")

        plot_arguments: dict[str, object] = {}
        if "spectral_overlay" in arguments:
            plot_arguments["spectral_overlay"] = arguments.pop("spectral_overlay")
        ensemble_instance = _build_ensemble(ensemble)
        if simulation_name in ("widths", "resonances", "transmission"):
            if compound is not None:
                raise ValueError("Supply realized contacts in the measurement")
            plot_arguments = arguments.pop(
                "histogram" if simulation_name == "widths" else "power", {}
            )
            plan = api.plan(
                ensemble_instance,
                simulation_name,
                sequence=ensemble_instance.sequence,
                measurements=arguments,
            )
            validate_capacity(plan, workers=1, count=realizs)
            if prefix is not None:
                indices = _tail(directory, prefix, plan, realizs)
            measurements = dict(
                fields=list(plan.fields),
                coordinate=plan.coordinate,
                contacts=plan.contacts.record,
                multipliers=list(plan.multipliers),
            )
            if simulation_name == "transmission":
                measurements.update(
                    energies=list(plan.energies),
                    pairs=list(map(list, plan.pairs)),
                    columns=list(plan.columns),
                    tile=plan.tile,
                )
            if simulation_name == "widths":
                measurements.update(
                    states=list(plan.states),
                    channels=list(plan.channels),
                    totals=plan.totals,
                )
            request = ContactRequest(
                experiment=simulation_name,
                ensemble=dict(ensemble),
                indices=indices if indices is not None else range(1, realizs + 1),
                realizs=realizs,
                plan_id=plan.id,
                prefix=prefix,
                measurements=measurements,
            )
            return cls(
                manifest=request,
                tasks=tasks,
                directory=str(directory),
                plot=plot,
                plot_arguments=plot_arguments,
            )
        if simulation_name == "states":
            if compound is not None:
                raise ValueError("States do not accept a compound input.")
            plan = _state_plan(ensemble_instance, arguments)
            validate_capacity(plan, workers=1, count=realizs)
            if prefix is not None:
                indices = _tail(directory, prefix, plan, realizs)
            request = StateRequest(
                ensemble=dict(ensemble),
                indices=indices if indices is not None else range(1, realizs + 1),
                realizs=realizs,
                plan_id=plan.id,
                measurements=dict(
                    coordinate=plan.coordinate,
                    fields=list(plan.fields),
                    initial=plan.initial,
                    times=list(plan.times),
                    tile=plan.tile,
                    evolution=plan.evolution,
                ),
                basis=plan.generation.basis,
                time_unit=f"1/{plan.generation.energy_unit}",
                precision=plan.generation.precision,
                prefix=prefix,
            )
            return cls(
                manifest=request,
                tasks=tasks,
                directory=str(directory),
                plot=plot,
            )
        if simulation_name == "spectra":
            if compound is not None:
                raise ValueError("Spectra do not accept a compound input.")
            plan = api.plan(
                ensemble_instance,
                "spectra",
                sequence=ensemble_instance.sequence,
                measurements={"coordinate": "raw", "fields": ("energies",)},
            )
            validate_capacity(plan, workers=1, count=realizs)
            request = SpectralRequest(
                ensemble=dict(ensemble),
                indices=indices if indices is not None else range(1, realizs + 1),
                realizs=realizs,
                plan_id=plan.id,
            )
            return cls(
                manifest=request,
                tasks=tasks,
                directory=str(directory),
                plot=plot,
                plot_arguments=arguments,
            )
        simulation_type = SIMULATION_TYPES[simulation_name]
        arguments["compound"] = _build_compound(
            compound or {}, ensemble=ensemble_instance
        )
        instance = cast(Callable[..., Simulation], simulation_type)(
            realizs=realizs, indices=indices, **arguments
        )

        return cls(
            manifest=instance.manifest,
            tasks=tasks,
            directory=str(directory),
            plot=plot,
            plot_arguments=cast(dict[str, object], json_value(plot_arguments)),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, object], /) -> ScientificSpec:
        fields = set(attrs.fields_dict(cls))
        reject_unknown_keys(value, fields, label="scientific specification")
        if set(value) != fields:
            raise ValueError("The scientific specification is missing fields.")
        arguments = dict(value)
        manifest = validate_mapping(arguments["manifest"], label="Simulation manifest")
        for request in (SpectralRequest, StateRequest, ContactRequest):
            if set(manifest) == set(attrs.fields_dict(request)):
                arguments["manifest"] = request(**manifest)
                return cls(**arguments)
        if set(manifest) != set(attrs.fields_dict(SimulationManifest)):
            raise ValueError("Manifest fields do not match the required structure.")
        arguments["manifest"] = cast(
            Callable[..., SimulationManifest], SimulationManifest
        )(**manifest)

        return cast(Callable[..., ScientificSpec], cls)(**arguments)

    @classmethod
    def from_json(cls, value: str, /) -> ScientificSpec:
        decoded = cast(object, json.loads(value))
        return cls.from_dict(validate_mapping(decoded, label="Scientific specification"))

    @property
    def indices(self) -> tuple[int, ...]:
        if isinstance(self.manifest, SpectralRequest):
            return self.manifest.indices
        parameters = self.manifest.configuration["parameters"]
        return tuple(parameters["indices"])

    @property
    def total_realizs(self) -> int:
        return len(self.indices)

    def assigned_indices(self, rank: int, /) -> tuple[int, ...]:
        return partition(self.indices, tasks=self.tasks, rank=rank)

    def create_simulation(self, *, rank: int | None = None) -> Simulation:
        if isinstance(self.manifest, SpectralRequest):
            raise TypeError("Use the indexed measurement plan.")
        if rank is None:
            return self.manifest.create_simulation()

        assigned = self.assigned_indices(rank)
        if not assigned:
            raise ValueError("An empty rank has no simulation.")
        parameters = self.manifest.configuration["parameters"]
        return self.manifest.create_simulation(
            realizs=len(assigned),
            indices=assigned,
            compute_theory=False if "compute_theory" in parameters else None,
        )

    def to_dict(self) -> dict[str, object]:
        return cast(dict[str, object], attrs.asdict(self))

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
