import math
import sys
from collections.abc import Mapping
from dataclasses import replace

import psutil

from .draws import Generation, Sequence, unsigned
from .records import Plan


def _generation(
    *,
    law: str,
    num_majoranas: int,
    radius: float,
    energy_unit: str,
    precision: str,
    frame: str | None = None,
) -> Generation:
    if (law, frame) not in (("GUE", None), ("Poisson", "GSE")):
        raise ValueError("Specify GUE or Poisson with a GSE frame")
    if energy_unit != "E" or precision != "float64":
        raise ValueError("Raw spectra require E units and float64 precision")
    num_majoranas = unsigned(num_majoranas, bits=64, name="num_majoranas")
    if not 4 <= num_majoranas <= 32 or num_majoranas % 2:
        raise ValueError("num_majoranas must be even and between 4 and 32")
    dimension = 2 ** (num_majoranas // 2 - 1)
    if type(radius) not in (int, float) or not 0 < radius <= sys.float_info.max:
        raise ValueError("Require a finite positive spectral radius")
    if float(radius) != radius:
        raise ValueError("Radius must be representable in binary64")
    radius = float(radius)
    if law == "GUE":
        if radius / 2 / math.sqrt(2 * dimension) == 0:
            raise ValueError("GUE scale underflows")
        distribution = "normal-sigma=R/(2sqrt(2D))-diagonal-factor=sqrt(2)"
        ordering = "column-diagonal-lower-real-lower-imaginary"
    else:
        if not math.isfinite(2 * radius):
            raise ValueError("Poisson interval overflows")
        distribution = "iid-uniform[-R,R)-per-Kramers-pair"
        ordering = "ascending-adjacent-pairs"
    return Generation(
        law=law,
        frame=frame,
        num_majoranas=num_majoranas,
        dimension=dimension,
        sector="single-parity",
        basis="canonical",
        multiplicity=1 if law == "GUE" else 2,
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


def validate_capacity(plan: Plan, *, workers: int, count: int) -> None:
    dimension = plan.dimension
    worker_bytes = 4 * plan.row_bytes
    if plan.generation.law == "GUE":
        matrix = 16 * dimension**2
        lapack_workspace = 16 * (2 * dimension - 1) + 8 * (3 * dimension - 2)
        worker_bytes += matrix + lapack_workspace
    process_bytes = workers * psutil.Process().memory_info().rss if workers > 1 else 0
    staged_bytes = 3 * count * plan.row_bytes
    required = process_bytes + min(workers, count) * worker_bytes + staged_bytes
    if required > psutil.virtual_memory().available:
        raise MemoryError("Spectrum buffers exceed available local memory")


def validate_plan(plan: Plan) -> None:
    if not isinstance(plan, Plan) or not isinstance(plan.sequence, Sequence):
        raise TypeError("A spectrum plan with a bound sequence is required")
    if plan.sequence.generation is None:
        raise ValueError("Missing generation specification")
    validate_generation(plan.generation)
    if (
        type(plan.experiment) is not str
        or plan.experiment != "spectra"
        or type(plan.fields) is not tuple
        or plan.fields != ("energies",)
        or type(plan.fields[0]) is not str
        or type(plan.coordinate) is not str
        or plan.coordinate != "raw"
    ):
        raise ValueError("Request complete raw energies for spectra")


def plan(
    ensemble: Mapping,
    experiment: str,
    *,
    sequence: Sequence,
    measurements: Mapping,
) -> Plan:
    if not isinstance(sequence, Sequence):
        raise TypeError("An explicit sequence is required")
    generation = _generation(**ensemble)
    if sequence.generation is not None and sequence.generation != generation:
        raise ValueError("Sequence is already bound to a different generation law")
    if set(measurements) != {"fields", "coordinate"}:
        raise ValueError("Specify fields and coordinate")
    spec = Plan(
        sequence=replace(sequence, generation=generation),
        experiment=experiment,
        fields=tuple(measurements["fields"]),
        coordinate=measurements["coordinate"],
    )
    validate_plan(spec)
    validate_capacity(spec, workers=1, count=1)
    return spec
