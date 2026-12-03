import ast
import json
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import cast

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.compounds.base_compound import COMPOUND_REGISTRY
from rmtpy.conversion import AttrsFields, SourceDict, canonicalize_source_dict
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, ManyBodyEnsemble, Poisson
from rmtpy.ensembles.base_ensemble import ENSEMBLE_REGISTRY
from rmtpy.serialization import json_value, unwrap_json_value
from rmtpy.simulations import (
    ElasticEnhancementFactorSimulation,
    PartialWidthsStatisticsSimulation,
    ResonanceStatisticsSimulation,
    ScatteringCorrelationsSimulation,
    Simulation,
    SpectralStatisticsSimulation,
    TimeDelayStatisticsSimulation,
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.base_simulation import SimulationManifest, replace_nested_seeds
from rmtpy.simulations.enums import ExecutionState

from .validation import reject_unknown_keys, validate_mapping, validate_positive_integer

type MasterSeed = int | list[int]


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
    "spectralstatistics": SpectralStatisticsSimulation,
    "resonancestatistics": ResonanceStatisticsSimulation,
    "partialwidthsstatistics": PartialWidthsStatisticsSimulation,
    "timedelaystatistics": TimeDelayStatisticsSimulation,
    "transmissioncoefficients": TransmissionCoefficientsSimulation,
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
    "spectralstatistics": (
        {"gaussian_window_width_fraction"},
        set(),
    ),
    "resonancestatistics": (
        {
            "gaussian_window_width_fraction",
            "width_histogram_support",
            "width_histogram_num_bins",
            "center_energy",
            "epsilon_over_d",
            "theory_epsilon_over_d",
            "jackknife_blocks",
            "compute_theory",
            "theory_inner_order",
            "theory_inner_mode",
            "theory_max_inner_order",
            "theory_on_nonconvergence",
            "theory_atol",
            "theory_rtol",
        },
        set(),
    ),
    "partialwidthsstatistics": ({"width_indices"}, {"width_indices"}),
    "timedelaystatistics": (
        {
            "energies",
            "spectral_statistics_directory",
            "coupling_multipliers",
            "raw_log_delay_range",
            "unfolded_log_delay_range",
            "delay_num_bins",
        },
        {"energies"},
    ),
    "transmissioncoefficients": (
        {
            "channel_indices",
            "correlation_indices",
            "theory_inner_order",
            "theory_inner_mode",
            "theory_max_inner_order",
            "theory_on_nonconvergence",
            "theory_atol",
            "theory_rtol",
            "coupling_multipliers",
            "compute_theory",
            "resonance_statistics_manifest",
        },
        {"channel_indices", "correlation_indices"},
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


def _normalize_master_seed(seed: object) -> MasterSeed:
    if isinstance(seed, bool):
        raise TypeError("Distributed simulation seed cannot be boolean.")
    if isinstance(seed, int):
        normalized: MasterSeed = seed
    elif isinstance(seed, Sequence) and not isinstance(seed, str | bytes):
        normalized_items = list(seed)
        if not normalized_items or any(
            isinstance(item, bool) or not isinstance(item, int)
            for item in normalized_items
        ):
            raise TypeError("Distributed simulation seed sequence must contain integers.")
        normalized = cast(list[int], normalized_items)
    else:
        raise TypeError("Distributed simulation seed must be an integer or integer list.")

    _ = np.random.SeedSequence(normalized)
    return normalized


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
    seed = arguments.get("seed")
    master_seed = _normalize_master_seed(secrets.randbits(128) if seed is None else seed)
    arguments["seed"] = master_seed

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


@attrs.frozen(kw_only=True, eq=True, weakref_slot=False)
class ScientificSpec:
    manifest: SimulationManifest = attrs.field(
        converter=deepcopy,
        validator=attrs.validators.instance_of(SimulationManifest),
        repr=False,
    )
    realizs_per_task: int
    tasks: int
    directory: str = attrs.field(
        default="outputs",
        validator=(attrs.validators.instance_of(str), attrs.validators.min_len(1)),
    )
    plot: bool = attrs.field(default=True, validator=attrs.validators.instance_of(bool))
    plot_arguments: dict[str, object] = attrs.field(factory=dict, converter=deepcopy)

    def __attrs_post_init__(self) -> None:
        validate_positive_integer(self.realizs_per_task, label="realizs_per_task")
        validate_positive_integer(self.tasks, label="tasks")
        if any(character in self.directory for character in ("\n", "\r", "\0")):
            raise ValueError("Output paths may not contain newlines or NUL characters.")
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
            raise ValueError("Manifest realization count must match the task layout.")

        self._validate_ensemble_configuration(parameters, simulation_type)

        arguments = validate_mapping(self.plot_arguments, label="Plot arguments")
        allowed_plot: set[str] = (
            {"spectral_statistics_directory"}
            if simulation_type is TimeDelayStatisticsSimulation
            else set()
        )
        reject_unknown_keys(arguments, allowed_plot, label="plot argument")
        directory = arguments.get("spectral_statistics_directory")
        if directory is not None and (not isinstance(directory, str) or not directory):
            raise TypeError("Spectral statistics directory must be a nonempty string.")

    def _validate_ensemble_configuration(
        self, parameters: dict[str, object], simulation_type: type[Simulation]
    ) -> None:
        if simulation_type is SpectralStatisticsSimulation:
            ensemble = validate_mapping(parameters["ensemble"], label="Ensemble")
        else:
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
        if ensemble_parameters["seed"] != self.master_seed:
            raise ValueError("Ensemble and manifest master seeds must match.")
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
        realizs_per_task: int,
        tasks: int,
        directory: str | Path = "outputs",
        plot: bool = True,
    ) -> ScientificSpec:
        simulation_name = normalize_name(simulation)
        try:
            simulation_type = SIMULATION_TYPES[simulation_name]
        except KeyError as exc:
            raise ValueError(f"Unknown simulation {simulation!r}.") from exc

        arguments = dict(simulation_arguments)
        allowed, required = SIMULATION_ARGUMENTS[simulation_name]
        reject_unknown_keys(arguments, allowed, label="simulation argument")
        missing = required - set(arguments)
        if missing:
            raise ValueError(f"Missing simulation arguments: `{tuple(sorted(missing))}`.")
        validate_positive_integer(realizs_per_task, label="realizs_per_task")
        validate_positive_integer(tasks, label="tasks")
        if not isinstance(cast(object, directory), str | Path):
            raise TypeError("`directory` must be a string or Path.")

        plot_arguments: dict[str, object] = {}
        if "spectral_statistics_directory" in arguments:
            plot_arguments["spectral_statistics_directory"] = arguments.pop(
                "spectral_statistics_directory"
            )
        ensemble_instance = _build_ensemble(ensemble)
        if simulation_type is SpectralStatisticsSimulation:
            if compound:
                raise ValueError("Spectral statistics does not accept a compound input.")
            arguments["ensemble"] = ensemble_instance
        else:
            arguments["compound"] = _build_compound(
                compound or {}, ensemble=ensemble_instance
            )
        instance = cast(Callable[..., Simulation], simulation_type)(
            realizs=realizs_per_task * tasks, **arguments
        )

        return cls(
            manifest=instance.manifest,
            realizs_per_task=realizs_per_task,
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

    @cached_property
    def master_seed(self) -> MasterSeed:
        return _normalize_master_seed(self.manifest.rng.get("seed"))

    @property
    def total_realizs(self) -> int:
        return self.realizs_per_task * self.tasks

    def child_seed(self, rank: int, /) -> np.random.SeedSequence:
        if (
            isinstance(rank, bool)
            or not isinstance(cast(object, rank), int)
            or not 0 <= rank < self.tasks
        ):
            raise ValueError(f"Rank must be an integer in `[0, {self.tasks})`.")
        return np.random.SeedSequence(self.master_seed, spawn_key=(rank,))

    def configuration_for_rank(self, rank: int, /) -> SourceDict:
        configuration = deepcopy(self.manifest.configuration)
        parameters = cast(dict[str, object], configuration["parameters"])
        parameters["realizs"] = self.realizs_per_task
        if "compute_theory" in parameters:
            parameters["compute_theory"] = False
        configuration["parameters"] = cast(
            dict[str, object],
            replace_nested_seeds(
                parameters, replacement=json_value(self.child_seed(rank))
            ),
        )

        return configuration

    def create_simulation(self, *, rank: int | None = None) -> Simulation:
        if rank is None:
            return self.manifest.create_simulation()

        manifest = SimulationManifest(
            configuration=self.configuration_for_rank(rank),
            rng=self.manifest.rng,
            dtype=self.manifest.dtype,
        )
        return manifest.create_simulation()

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
