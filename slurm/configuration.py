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
from rmtpy.draws import draw_index, unsigned
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, ManyBodyEnsemble, Poisson
from rmtpy.plans import validate_capacity
from rmtpy.power import window_spec
from rmtpy.records import Plan, Run
from rmtpy.sampling import ordered_indices, partition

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

SIMULATION_ARGUMENTS: dict[str, tuple[set[str], set[str]]] = {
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
    "delays": (
        {
            "fields",
            "coordinate",
            "contacts",
            "multipliers",
            "energies",
            "tile",
            "histogram",
        },
        {"fields", "coordinate", "contacts", "multipliers", "energies"},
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
}

SWEEPS = ("correlations", "enhancement")
CONTACT_EXPERIMENTS = ("delays", "resonances", "widths", "transmission", *SWEEPS)
for experiment in SWEEPS:
    required = {"fields", "coordinate", "contacts", "multipliers"}
    SIMULATION_ARGUMENTS[experiment] = (
        required
        | {
            "pairs",
            "directions",
            "slots",
            "tile",
            "center",
            "gaps",
            "units",
            "loss",
            "law",
            "normalize",
        },
        required,
    )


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
        if self.experiment not in CONTACT_EXPERIMENTS:
            raise ValueError("Expected a physical contact measurement")
        if self.experiment in SWEEPS and not isinstance(
            self.measurements.get("binding"), dict
        ):
            raise ValueError("A scheduled sweep needs its prepared probe binding")
        ensemble = _build_ensemble(self.ensemble)
        return api.plan(
            ensemble,
            self.experiment,
            sequence=ensemble.sequence,
            measurements=self.measurements,
            _prepared_id=self.plan_id,
        )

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
    manifest: SpectralRequest = attrs.field(
        converter=deepcopy,
        validator=attrs.validators.instance_of(SpectralRequest),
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
        if (
            isinstance(self.manifest, ContactRequest)
            and self.manifest.experiment == "delays"
        ):
            settings = validate_mapping(self.plot_arguments, label="Delay histogram")
            if self.plot or settings:
                reject_unknown_keys(
                    settings,
                    {
                        "observable",
                        "edges",
                        "coordinate",
                        "degree",
                        "transmission",
                        "model",
                        "incident",
                        "overlay",
                        "spacing",
                    },
                    label="delay histogram",
                )
                edges = np.asarray(settings.get("edges"))
                if (
                    settings.get("observable")
                    not in ("proper", "incident", "incident_mean", "adjusted")
                    or edges.ndim != 1
                    or len(edges) < 2
                    or edges.dtype.kind not in "iuf"
                    or not np.isfinite(edges).all()
                    or np.any(edges <= 0)
                    or np.any(edges[1:] <= edges[:-1])
                ):
                    raise ValueError(
                        "Specify a delay observable and ordered positive edges"
                    )
                if settings.get("coordinate", "raw") not in (
                    "raw",
                    "ensemble",
                    "fit",
                ) or (settings.get("coordinate") == "fit") != ("degree" in settings):
                    raise ValueError("Only fitted delays require a degree")
                if "degree" in settings:
                    validate_positive_integer(settings["degree"], label="degree")
                if (
                    settings["observable"].startswith("incident")
                    and "incident" not in settings
                ):
                    raise ValueError("Specify a physical incident preparation")
                if (
                    settings["observable"] == "adjusted"
                    and "transmission" not in settings
                ):
                    raise ValueError("Specify a transmission model")
            return
        if isinstance(self.manifest, StateRequest) or (
            isinstance(self.manifest, ContactRequest)
            and self.manifest.experiment in ("transmission", *SWEEPS)
        ):
            if validate_mapping(self.plot_arguments, label="Plot arguments"):
                raise ValueError("These figures use the measured physical grid.")
            return
        arguments = validate_mapping(self.plot_arguments, label="Power")
        reject_unknown_keys(arguments, SIMULATION_ARGUMENTS["spectra"][0], label="power")
        if self.plot and not arguments:
            raise ValueError("Provide a power grid to plot scheduled spectra.")
        if arguments:
            if "times" not in arguments:
                raise ValueError("Specify the power grid.")
            coordinate = arguments.get("coordinate", "raw")
            degree = arguments.get("degree")
            if coordinate not in ("raw", "ensemble", "fit") or (coordinate == "fit") != (
                "degree" in arguments
            ):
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
            simulation_name not in ("states", *CONTACT_EXPERIMENTS) or indices is not None
        ):
            raise ValueError(
                "Use a saved prefix with states or a contact measurement and an additional count."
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

        ensemble_instance = _build_ensemble(ensemble)
        if simulation_name in CONTACT_EXPERIMENTS:
            if compound is not None:
                raise ValueError("Supply realized contacts in the measurement")
            plot_arguments = arguments.pop(
                "histogram" if simulation_name in ("widths", "delays") else "power", {}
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
            if simulation_name in SWEEPS:
                if plot and not (
                    plan.pairs if simulation_name == "correlations" else plan.directions
                ):
                    raise ValueError(
                        "Specify ordered channels for scheduled plots or use --no-plot"
                    )
                measurements.update(
                    center=plan.center,
                    gaps=list(plan.gaps),
                    units=plan.units,
                    loss=plan.loss,
                    law=plan.law,
                    pairs=list(map(list, plan.pairs)),
                    directions=list(map(list, plan.directions)),
                    slots=list(map(list, plan.slots)),
                    tile=plan.tile,
                    binding=plan.binding,
                )
            if simulation_name == "delays":
                measurements.update(energies=list(plan.energies), tile=plan.tile)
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
        raise ValueError("Unsupported experiment")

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
        raise ValueError("Manifest fields do not match the required structure.")

    @classmethod
    def from_json(cls, value: str, /) -> ScientificSpec:
        decoded = cast(object, json.loads(value))
        return cls.from_dict(validate_mapping(decoded, label="Scientific specification"))

    @property
    def indices(self) -> tuple[int, ...]:
        return self.manifest.indices

    @property
    def total_realizs(self) -> int:
        return len(self.indices)

    def assigned_indices(self, rank: int, /) -> tuple[int, ...]:
        return partition(self.indices, tasks=self.tasks, rank=rank)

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
