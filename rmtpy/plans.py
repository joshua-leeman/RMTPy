import json
import math
import shutil
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil

from .draws import (
    FixedGeneration,
    Generation,
    Sequence,
    SYKGeneration,
    matrix_fingerprint,
    unsigned,
)
from .records import (
    AmplitudePlan,
    ContactPlan,
    DelayPlan,
    Plan,
    ResonancePlan,
    SweepPlan,
    TransmissionPlan,
    WidthPlan,
)

SWEEPS = ("correlations", "enhancement")
_PLAN_TYPES = {
    "spectra": Plan,
    "states": Plan,
    "delays": DelayPlan,
    "widths": WidthPlan,
    "resonances": ResonancePlan,
    "transmission": TransmissionPlan,
    **dict.fromkeys(SWEEPS, SweepPlan),
}


EXPERIMENTS = tuple(_PLAN_TYPES)
CONTACT_EXPERIMENTS = tuple(
    name for name, plan_type in _PLAN_TYPES.items() if issubclass(plan_type, ContactPlan)
)


def normal_scale(law: str, radius: float, dimension: int) -> float:
    components = 1 if law in ("GOE", "BdGD") else 2
    return radius / 2 / math.sqrt(components * dimension)


def generation_for(ensemble) -> Generation:
    law = ensemble.initialism
    precision = ensemble.real_dtype.name
    if law == "SYK":
        if precision not in ("float32", "float64"):
            raise ValueError("Require native single or double precision")
        if not 0 < ensemble.std_dev <= float(np.finfo(precision).max):
            raise ValueError("SYK scale outside generation precision")
        radius = ensemble.spectral_radius
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Expected finite positive radius")
        return SYKGeneration(
            law=law,
            frame=None,
            num_majoranas=ensemble.num_majoranas,
            dimension=ensemble.dimension,
            sector="even" if ensemble.is_even_parity else "odd",
            basis="real-Majorana" if ensemble.dyson_index == 1 else "Majorana",
            multiplicity=ensemble.eigval_degeneracy,
            radius=radius,
            energy_unit="E",
            precision=precision,
            generator="SeedSequence-pool4-PCG64DXSM",
            distribution="normal-variance=J^2(q-1)!/N^(q-1)-scaled-in-float64",
            ordering="lexicographic-increasing-gamma^2=1-phase=+i-if-q%4=2-else-1",
            sampler_version=1,
            transform_version=1,
            format_version=1,
            q=ensemble.q,
            is_even_parity=ensemble.is_even_parity,
            interaction_strength=ensemble.interaction_strength,
        )
    frame = ensemble.eigvec_ensemble.initialism if law == "Poisson" else None
    return _generation(
        law=law,
        frame=frame,
        num_majoranas=ensemble.num_majoranas,
        radius=ensemble.spectral_radius,
        energy_unit="E",
        precision=precision,
    )


def _generation(
    *,
    law: str,
    num_majoranas: int,
    radius: float,
    energy_unit: str,
    precision: str,
    frame: str | None = None,
) -> Generation:
    if law == "Poisson":
        if frame not in ("GOE", "GUE", "GSE", "BdGC", "BdGD"):
            raise ValueError("Specify a supported Poisson frame")
    elif law not in ("GOE", "GUE", "GSE", "BdGC", "BdGD") or frame is not None:
        raise ValueError("Invalid generation law or frame")
    if energy_unit != "E" or precision not in ("float32", "float64"):
        raise ValueError("Require E units and native single or double precision")
    num_majoranas = unsigned(num_majoranas, bits=64, name="num_majoranas")
    if not 4 <= num_majoranas <= 32 or num_majoranas % 2:
        raise ValueError("num_majoranas must be even and between 4 and 32")
    dimension = 2 ** (num_majoranas // 2 - 1)
    if type(radius) not in (int, float) or not 0 < radius <= sys.float_info.max:
        raise ValueError("Require a finite positive spectral radius")
    if float(radius) != radius:
        raise ValueError("Radius must be representable in binary64")
    radius = float(radius)
    bounds = np.finfo(precision)
    paired = law == "GSE" or frame == "GSE"
    if law == "Poisson":
        if 2 * radius > float(bounds.max) or radius < float(bounds.smallest_subnormal):
            raise ValueError("Poisson interval outside generation precision")
        distribution = (
            "iid-uniform[-R,R)-per-Kramers-pair"
            if paired
            else "iid-uniform[-R,R)-per-level"
        )
        ordering = "ascending-adjacent-pairs" if paired else "ascending"
    else:
        sigma = normal_scale(law, radius, dimension)
        if not float(bounds.smallest_subnormal) <= sigma <= float(bounds.max):
            raise ValueError("Normal scale outside generation precision")
        distribution, ordering = {
            "GOE": (
                "normal-sigma=R/(2sqrt(D))-diagonal-factor=sqrt(2)",
                "column-diagonal-lower-real",
            ),
            "GUE": (
                "normal-sigma=R/(2sqrt(2D))-diagonal-factor=sqrt(2)",
                "column-diagonal-lower-real-lower-imaginary",
            ),
            "GSE": (
                "normal-sigma=R/(2sqrt(2D))",
                "GUE-block-then-skew-column-lower-real-imaginary",
            ),
            "BdGC": (
                "normal-sigma=R/(2sqrt(2D))",
                "GUE-block-then-symmetric-column-diagonal-lower-real-imaginary",
            ),
            "BdGD": ("normal-sigma=R/(2sqrt(D))", "column-lower-imaginary"),
        }[law]
    return Generation(
        law=law,
        frame=frame,
        num_majoranas=num_majoranas,
        dimension=dimension,
        sector="single-parity",
        basis="canonical",
        multiplicity=2 if paired else 1,
        radius=radius,
        energy_unit=energy_unit,
        precision=precision,
        generator="SeedSequence-pool4-PCG64DXSM",
        distribution=distribution,
        ordering=ordering,
        sampler_version=1,
        transform_version=1,
        format_version=1,
    )


def _fixed(matrix):
    from .families.resonances import coordinates

    H = coordinates(matrix, hamiltonian=True)
    if H.ndim != 2 or not len(H) or H.shape[0] != H.shape[1]:
        raise ValueError("Require a square Hermitian matrix")
    H = np.asarray(H, dtype="<c16")
    matrix_fingerprint(H)
    return FixedGeneration(
        law="fixed",
        frame=None,
        num_majoranas=0,
        dimension=len(H),
        sector="supplied",
        basis="canonical",
        multiplicity=1,
        radius=float(np.max(abs(H))),
        energy_unit="E",
        precision="float64",
        generator="supplied",
        distribution="deterministic",
        ordering="physical",
        sampler_version=1,
        transform_version=1,
        format_version=1,
        matrix_hex=H.tobytes().hex(),
    )


def validate_generation(generation: Generation) -> None:
    if not isinstance(generation, Generation):
        raise TypeError("A generation specification is required")
    if isinstance(generation, FixedGeneration):
        expected = _fixed(generation.matrix)
    elif isinstance(generation, SYKGeneration):
        expected = generation_for(generation.model)
    else:
        expected = _generation(
            law=generation.law,
            frame=generation.frame,
            num_majoranas=generation.num_majoranas,
            radius=generation.radius,
            energy_unit=generation.energy_unit,
            precision=generation.precision,
        )
    if generation.canonical != expected.canonical:
        raise ValueError("Inconsistent generation specification")


def ensemble_for(generation: Generation):
    from . import ensembles

    validate_generation(generation)
    if isinstance(generation, SYKGeneration):
        return generation.model
    frame = {"eigvec_ensemble_flag": generation.frame} if generation.frame else {}
    return getattr(ensembles, generation.law)(
        num_majoranas=generation.num_majoranas,
        interaction_strength=generation.radius / generation.num_majoranas,
        dtype=generation.precision,
        **frame,
    )


def capacity(plan: Plan, *, workers: int, count: int) -> dict[str, int]:
    """Estimate byte requirements for a row sample at the given count and worker count.

    Return a mapping for workers, receipts, staging, inference and storage. These
    component estimates include temporary costs. Reservation and measured peaks are
    separate. Use plan_ensemble to budget compact work.
    """
    d, t = plan.dimension, len(plan.times)
    active = min(count, workers)
    matrix = 16 * d * d
    work = (
        0
        if plan.generation.law == "Poisson" and plan.experiment == "spectra"
        else matrix * (10 if t else 3) + 128 * d
    )
    if isinstance(plan.generation, SYKGeneration):
        work += 32 * math.comb(plan.generation.num_majoranas, plan.generation.q)
    tile = min(plan.tile, t)
    receipts = count * (plan.row_bytes + 2048) + workers * (8192 + 8 * t)
    inference = (
        128 * (count * d + count + 80 * d) + 3 * 8 * (20 * d + 100) * t
        if t
        else 128 * 128 * (count + d) + 128 * count * d
    )
    if isinstance(plan, ContactPlan):
        record_bytes = len(plan.contact_record.encode())
        work += 8 * matrix + 96 * d * plan.contacts.channels + 4 * record_bytes
        receipts += (workers + 1) * record_bytes
        inference += 6 * count * plan.row_bytes
    if isinstance(plan, DelayPlan):
        tile = min(plan.tile, len(plan.energies))
        channels = plan.contacts.channels
        work += 512 * tile * channels**2 + 128 * d * channels
        inference += 1024 * count * math.prod(plan.packed_shape)
    if isinstance(plan, AmplitudePlan):
        channels = plan.contacts.channels
        tile = min(plan.tile, len(plan.energies))
        work += 256 * tile * channels**2
        inference += 1024 * count * len(plan.slots) + 1024 * len(plan.pairs) * math.prod(
            plan.amplitude_shape[:2]
        )
    process_bytes = workers * psutil.Process().memory_info().rss if workers > 1 else 0
    return dict(
        workers=process_bytes + active * (work + 128 * d * tile + 4 * plan.row_bytes),
        receipts=receipts,
        staging=7 * receipts,
        inference=inference,
        storage=2 * (receipts + 65536 + inference),
    )


def available_memory(max_memory):
    if max_memory is not None and (type(max_memory) is not int or max_memory < 0):
        raise ValueError("Specify a nonnegative available memory budget")
    try:
        available = psutil.virtual_memory().available
    except OSError, NotImplementedError:
        available = None
    budgets = [x for x in (max_memory, available) if x is not None]
    if not budgets:
        raise MemoryError("Unknown available memory, specify max_memory")
    return min(budgets)


def validate_capacity(
    plan: Plan, *, workers: int, count: int, store=None, max_memory=None
) -> None:
    costs = capacity(plan, workers=workers, count=count)
    if sum(costs.values()) - costs["storage"] > available_memory(max_memory):
        raise MemoryError("Sampling, staging and inference exceed available local memory")
    if store is not None:
        directory = Path(store).resolve()
        while not directory.exists():
            directory = directory.parent
        if not directory.is_dir() or costs["storage"] > shutil.disk_usage(directory).free:
            raise OSError("Insufficient storage for sampling and staging")


def validate_plan(plan: Plan) -> None:
    if not isinstance(plan, Plan) or not isinstance(plan.sequence, Sequence):
        raise TypeError("A plan with a bound sequence is required")
    validate_generation(plan.generation)
    if isinstance(plan.generation, FixedGeneration) and (
        not isinstance(plan, DelayPlan)
        or plan.sequence.master_seed
        or plan.sequence.stream
    ):
        raise ValueError(
            "A supplied matrix requires a single fixed delay calculation with Sequence(0)"
        )
    if (
        plan.coordinate != "raw"
        or type(plan.times) is not tuple
        or type(plan.tile) is not int
        or plan.tile <= 0
        or plan.evolution not in ("native", "mixed")
    ):
        raise ValueError("Require raw energies and a positive tile size")
    if isinstance(plan, ContactPlan):
        from .contacts import validate_multipliers

        if (
            plan.initial is not None
            or plan.times
            or plan.evolution != "native"
            or (plan.tile != 128 and not isinstance(plan, AmplitudePlan | DelayPlan))
            or plan.contact_record != _contact_record(plan.contacts)
        ):
            raise ValueError("Invalid physical contact request")
        if (
            type(plan.multipliers) is not tuple
            or not plan.multipliers
            or any(type(m) is not float or not math.isfinite(m) for m in plan.multipliers)
        ):
            raise ValueError("Specify finite real amplitude multipliers")
        validate_multipliers(plan.contacts, plan.multipliers)
    if isinstance(plan, DelayPlan):
        if (
            plan.experiment != "delays"
            or plan.fields != ("packed",)
            or plan.route not in ("auto", "open")
            or plan.route == "open"
            and plan.fixed_matrix is None
            or type(plan.energies) is not tuple
            or not plan.energies
            or any(type(x) is not float or not math.isfinite(x) for x in plan.energies)
        ):
            raise ValueError(
                "Require real lossless delay probes. Explicit open solves need a supplied matrix"
            )
    elif isinstance(plan, SweepPlan):
        from . import probes

        if (
            plan.experiment not in ("correlations", "enhancement")
            or plan.fields != ("amplitudes",)
            or plan.slots
            != _slots(plan.contacts.channels, plan.pairs, plan.directions, plan.slots)
            or (plan.experiment == "enhancement" and plan.gaps != (0.0,))
        ):
            raise ValueError("Invalid directed amplitude request")
        probes.validate(plan)
    elif isinstance(plan, TransmissionPlan):
        from .families.transmission import slots

        if (
            plan.experiment != "transmission"
            or plan.fields != ("amplitudes",)
            or type(plan.energies) is not tuple
            or not plan.energies
            or any(type(z) is not float or not math.isfinite(z) for z in plan.energies)
            or type(plan.pairs) is not tuple
            or type(plan.columns) is not tuple
            or any(type(pair) is not tuple for pair in plan.pairs)
            or plan.slots != slots(plan.contacts.channels, plan.pairs, plan.columns)
        ):
            raise ValueError(
                "Require ordered physical probes and selected channel amplitudes"
            )
    elif isinstance(plan, ResonancePlan):
        if plan.experiment != "resonances" or plan.fields != ("poles",):
            raise ValueError("Request every algebraic pole for each opening")
    elif isinstance(plan, WidthPlan):
        if (
            plan.experiment != "widths"
            or plan.fields != ("energies", "intensity")
            or type(plan.totals) is not bool
        ):
            raise ValueError("Invalid closed-state width request")
        for selection, size in (
            (plan.states, plan.dimension),
            (plan.channels, plan.contacts.channels),
        ):
            if (
                type(selection) is not tuple
                or not selection
                or any(type(i) is not int or not 0 <= i < size for i in selection)
                or len(set(selection)) != len(selection)
            ):
                raise ValueError("Specify distinct physical indices in range")
        if plan.totals and len(plan.channels) != plan.contacts.channels:
            raise ValueError("Total widths require every channel")
    elif plan.experiment == "spectra":
        if plan != Plan(plan.sequence):
            raise ValueError("Request only complete raw energies for spectra")
    elif plan.experiment == "states":
        if (
            plan.fields != ("energies", "populations")
            or type(plan.initial) is not int
            or not 0 <= plan.initial < plan.dimension
            or not plan.times
            or not all(type(t) is float and math.isfinite(t) for t in plan.times)
        ):
            raise ValueError(
                "Specify energies, populations, basis label and finite physical times"
            )
    else:
        raise ValueError("Unknown measurement plan")


def _contact_record(contacts):
    return json.dumps(
        contacts.record, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _slots(channels, pairs, directions, requested):
    for indices, length in ((pairs, 4), (directions, 2), (requested, 2)):
        if type(indices) is not tuple or any(
            type(row) is not tuple
            or len(row) != length
            or any(type(i) is not int or not 0 <= i < channels for i in row)
            for row in indices
        ):
            raise ValueError("Specify ordered channel indices in range")
    if any(a == b for a, b in directions):
        raise ValueError("Enhancement requires distinct channels")
    slots = dict.fromkeys(requested)
    for a, b, c, f in pairs:
        slots[a, b] = slots[c, f] = None
    if directions:
        slots.update(dict.fromkeys((i, i) for i in range(channels)))
        slots.update(dict.fromkeys(directions))
    if not slots:
        raise ValueError("Specify measured channel pairs, directions or slots")
    return tuple(slots)


def require_slots(plan, selection, enhancement):
    pairs = () if enhancement else selection
    directions = selection if enhancement else ()
    required = _slots(plan.contacts.channels, pairs, directions, ())
    if enhancement:
        if 0.0 not in plan.gaps:
            raise ValueError("Enhancement requires a measured zero gap")
        required = {(i, j) for a, b in directions for i, j in ((a, a), (b, b), (a, b))}
    if not set(required).issubset(plan.slots):
        raise ValueError("Comparison requires unmeasured channel slots")


def _sweep(experiment, generation, contacts, multipliers, settings):
    from . import probes
    from .contacts import validate_multipliers
    from .families.resonances import coordinates

    def indices(name):
        return tuple(
            tuple(int(i) if isinstance(i, np.integer) else i for i in row)
            for row in settings.get(name, ())
        )

    validate_multipliers(contacts, multipliers)
    pairs, directions = indices("pairs"), indices("directions")
    slots = _slots(contacts.channels, pairs, directions, indices("slots"))
    for name in ("center", "loss", "gaps"):
        if any(
            isinstance(x, (bool, np.bool_))
            for x in np.asarray(settings.get(name, ()), dtype=object).flat
        ):
            raise ValueError("Expected numerical probe coordinates")
    gaps = coordinates(settings.get("gaps", (0.0,)))
    if gaps.ndim != 1 or (experiment == "enhancement" and tuple(gaps) != (0.0,)):
        raise ValueError(
            "Enhancement measures only the center. Supply a vector of gaps for correlations"
        )
    center, loss = coordinates([settings.get("center", 0.0), settings.get("loss", 0.0)])
    parameters = dict(
        center=float(center),
        loss=float(loss),
        gaps=tuple(map(float, gaps)),
        units=settings.get("units", "energy" if experiment == "enhancement" else "width"),
        law=settings.get("law"),
    )
    binding = settings.get("binding")
    if binding is None:
        binding = probes.bind(
            generation=generation,
            contacts=contacts,
            multipliers=multipliers,
            **parameters,
        )
    return dict(
        **parameters,
        pairs=pairs,
        directions=directions,
        slots=slots,
        tile=settings.get("tile", 128),
        probe_record=json.dumps(
            binding, allow_nan=False, sort_keys=True, separators=(",", ":")
        ),
    )


def plan(
    ensemble,
    experiment: str,
    *,
    sequence: Sequence,
    measurements: Mapping,
    max_memory: int | None = None,
    _prepared_id: str | None = None,
) -> Plan:
    """Bind an observable family and its measurement settings to an indexed sequence.

    Supply an ensemble instance, generation record or supported parameter mapping,
    an experiment from EXPERIMENTS and its measurements. Give fields in the
    required order and coordinate='raw'. Raw levels and probe energies share the
    energy unit E. Contact columns have units √E and multipliers scale amplitudes.
    State times use 1/E with ℏ=1.

    Return a validated Plan or family subtype. No Hamiltonians are drawn. A fixed
    matrix is restricted to delays with Sequence(0). Leave _prepared_id to
    preparation replay.

    Width-based gaps require verified placement before sampling. A failed grouped
    solve may switch to a verified full solve of the same equations. The probe
    record preserves the switch. Incompatible sequences or fields are rejected.
    max_memory bounds the preliminary capacity check. Size the full calculation
    separately.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}")
    if not isinstance(sequence, Sequence):
        raise TypeError("An explicit sequence is required")
    if experiment == "delays" and isinstance(ensemble, np.ndarray):
        generation = _fixed(ensemble)
    elif isinstance(ensemble, Mapping):
        generation = _generation(**ensemble)
    elif isinstance(ensemble, Generation):
        generation = ensemble
    else:
        generation = generation_for(ensemble)
    if sequence.generation is not None and sequence.generation != generation:
        raise ValueError("Sequence is already bound to a different generation law")
    required = {"fields", "coordinate"}
    optional = set()
    settings = {}
    if experiment in CONTACT_EXPERIMENTS:
        required.update(("contacts", "multipliers"))
    if experiment in SWEEPS:
        optional.update(
            (
                "center",
                "gaps",
                "units",
                "loss",
                "law",
                "pairs",
                "directions",
                "slots",
                "tile",
                "normalize",
            )
        )
        if _prepared_id is not None:
            required.add("binding")
    if experiment == "delays":
        required.add("energies")
        optional.update(("tile", "route"))
    if experiment == "transmission":
        required.add("energies")
        optional.update(("pairs", "columns", "tile"))
    if experiment == "widths":
        required.update(("states", "channels", "totals"))
    if experiment == "states":
        required.update(("initial", "times"))
        optional.update(("tile", "evolution"))
    if not required <= measurements.keys() <= required | optional:
        raise ValueError(f"Specify {sorted(required)} with options {sorted(optional)}")
    if experiment == "states":
        times = np.asarray(measurements["times"])
        if (
            times.ndim != 1
            or times.dtype.kind not in "fiu"
            or any(isinstance(t, bool | np.bool_) for t in measurements["times"])
        ):
            raise ValueError("Require a real physical time vector")
        settings = dict(
            initial=measurements["initial"],
            times=tuple(map(float, times)),
            tile=measurements.get("tile", 128),
            evolution=measurements.get("evolution", "native"),
        )
    if experiment in CONTACT_EXPERIMENTS:
        from .contacts import prepare

        profile = measurements["contacts"]
        if type(measurements.get("normalize", False)) is not bool:
            raise ValueError("Specify whether to normalize the compound profile")
        if measurements.get("normalize"):
            from .contacts import normalize_compound_profile

            profile = normalize_compound_profile(profile)
        contacts = prepare(profile, ensemble=generation)
        multipliers = tuple(measurements["multipliers"])
        if any(
            isinstance(m, bool)
            or not isinstance(m, (int, float, np.integer, np.floating))
            or (float(m) != int(m) if isinstance(m, np.integer) else float(m) != m)
            for m in multipliers
        ):
            raise ValueError(
                "Expected real amplitude multipliers representable in binary64"
            )
        settings = dict(
            contact_record=_contact_record(contacts),
            multipliers=tuple(map(float, multipliers)),
        )
        if experiment in SWEEPS:
            settings.update(
                _sweep(
                    experiment,
                    generation,
                    contacts,
                    settings["multipliers"],
                    measurements,
                )
            )
        if experiment == "delays":
            from .families.resonances import coordinates

            probes = coordinates(measurements["energies"])
            if probes.ndim != 1 or any(
                isinstance(x, (bool, np.bool_)) for x in measurements["energies"]
            ):
                raise ValueError("Expected real energies in physical order")
            settings.update(
                energies=tuple(map(float, probes)),
                tile=measurements.get("tile", 128),
                route=measurements.get("route", "auto"),
            )
        if experiment == "transmission":
            from .families.resonances import coordinates

            probes = coordinates(measurements["energies"])
            if probes.ndim != 1:
                raise ValueError("Require a one-dimensional physical probe vector")

            def indices(values):
                return tuple(int(i) if isinstance(i, np.integer) else i for i in values)

            settings.update(
                energies=tuple(map(float, probes)),
                pairs=tuple(indices(pair) for pair in measurements.get("pairs", ())),
                columns=indices(measurements.get("columns", ())),
                tile=measurements.get("tile", 128),
            )
        if experiment == "widths":
            settings.update(
                states=tuple(measurements["states"]),
                channels=tuple(measurements["channels"]),
                totals=measurements["totals"],
            )
    plan_type = _PLAN_TYPES[experiment]
    spec = plan_type(
        sequence=replace(sequence, generation=generation),
        experiment=experiment,
        fields=tuple(measurements["fields"]),
        coordinate=measurements["coordinate"],
        **settings,
    )
    validate_plan(spec)
    if _prepared_id is not None and spec.id != _prepared_id:
        raise ValueError("Physical preparation or selection changed")
    validate_capacity(spec, workers=1, count=1, max_memory=max_memory)
    return spec
