import json
import math
import shutil
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil

from .draws import Generation, Sequence, SYKGeneration, unsigned
from .records import ContactPlan, Plan, ResonancePlan, TransmissionPlan, WidthPlan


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


def validate_generation(generation: Generation) -> None:
    if not isinstance(generation, Generation):
        raise TypeError("A generation specification is required")
    if isinstance(generation, SYKGeneration):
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
    if isinstance(plan, TransmissionPlan):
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


def validate_capacity(plan: Plan, *, workers: int, count: int, store=None) -> None:
    costs = capacity(plan, workers=workers, count=count)
    if sum(costs.values()) - costs["storage"] > psutil.virtual_memory().available:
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
            or (plan.tile != 128 and not isinstance(plan, TransmissionPlan))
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
    if isinstance(plan, TransmissionPlan):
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


def plan(
    ensemble,
    experiment: str,
    *,
    sequence: Sequence,
    measurements: Mapping,
) -> Plan:
    if not isinstance(sequence, Sequence):
        raise TypeError("An explicit sequence is required")
    if isinstance(ensemble, Mapping):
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
    if experiment in ("widths", "resonances", "transmission"):
        required.update(("contacts", "multipliers"))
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
        if times.ndim != 1 or times.dtype.kind not in "fiu":
            raise ValueError("Require a real physical time vector")
        settings = dict(
            initial=measurements["initial"],
            times=tuple(map(float, times)),
            tile=measurements.get("tile", 128),
            evolution=measurements.get("evolution", "native"),
        )
    if experiment in ("widths", "resonances", "transmission"):
        from .contacts import prepare

        contacts = prepare(measurements["contacts"], ensemble=generation)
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
    plan_type = {
        "widths": WidthPlan,
        "resonances": ResonancePlan,
        "transmission": TransmissionPlan,
    }.get(experiment, Plan)
    spec = plan_type(
        sequence=replace(sequence, generation=generation),
        experiment=experiment,
        fields=tuple(measurements["fields"]),
        coordinate=measurements["coordinate"],
        **settings,
    )
    validate_plan(spec)
    validate_capacity(spec, workers=1, count=1)
    return spec
