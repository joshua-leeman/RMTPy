import math
import sys
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import psutil

from .draws import Generation, Sequence, SYKGeneration, unsigned
from .records import Plan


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
    law = plan.generation
    if law.precision != "float64" or (law.law, law.frame) not in (
        ("GUE", None),
        ("Poisson", "GSE"),
    ):
        raise ValueError("Raw spectra require float64 GUE or Poisson with a GSE frame")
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
