import numpy as np

from ..draws import Draw, component_digest, level_fingerprint, matrix_fingerprint
from ..power import estimate_power, trace_amplitude
from ..records import Estimate, Observation, Plan, Prediction, Run
from ..solves import eigensystem
from ..theory.spectra import poisson_power


def measure(draw: Draw, *, plan: Plan, workspace: None = None) -> Observation:
    if workspace is not None:
        raise ValueError("Raw spectra do not use a shared workspace")
    if draw.sequence != plan.sequence:
        raise ValueError("Draw does not belong to this plan")

    if plan.generation.law == "GUE":
        matrix = draw.matrix
        if (
            matrix is None
            or matrix.shape != (plan.dimension, plan.dimension)
            or draw.key != plan.sequence.key(draw.index, 1)
            or matrix_fingerprint(matrix) != draw.fingerprint
        ):
            raise ValueError("Missing or changed GUE input")
        scale = max(float(np.abs(column).max()) for column in matrix.T)
        spectrum = eigensystem(matrix, vectors=False)
        return Observation(
            index=draw.index,
            fingerprint=draw.fingerprint,
            energies=spectrum.energies,
            key_digest=component_digest(draw.key),
            status=spectrum.status,
            reason=spectrum.reason,
            scale=scale,
        )

    levels = draw.levels
    if (
        levels is None
        or levels.shape != (plan.dimension,)
        or levels.dtype != np.float64
        or draw.key != plan.sequence.key(draw.index, 3)
        or draw.frame_key != plan.sequence.key(draw.index, 4)
        or level_fingerprint(levels) != draw.fingerprint
        or not np.isfinite(levels).all()
        or np.any(levels[:-1] > levels[1:])
        or not np.array_equal(levels[::2], levels[1::2])
    ):
        raise ValueError("Missing or changed paired levels")
    return Observation(
        index=draw.index,
        fingerprint=draw.fingerprint,
        energies=levels,
        key_digest=component_digest(draw.key),
        status=None,
        reason="ok",
        scale=float(np.abs(levels).max()),
        frame_digest=component_digest(draw.frame_key),
    )


def _time_grid(times) -> np.ndarray:
    values = np.asarray(times)
    if values.dtype.kind not in "iuf" or values.ndim != 1 or not values.size:
        raise ValueError("Supply physical times as a nonempty real vector")
    grid = values.astype(np.float64)
    if not np.isfinite(grid).all():
        raise ValueError("Supply finite physical times")
    return grid


def estimate(rows: Run, *, statistic, uncertainty: str) -> Estimate:
    if (
        set(statistic) != {"kind", "times", "window"}
        or statistic["kind"] != "power"
        or statistic["window"] is not None
        or uncertainty != "delete_draw"
    ):
        raise ValueError("Request raw unwindowed power with whole-draw deletion")
    times = _time_grid(statistic["times"])
    generation = rows.plan.generation
    energies = [row.energies for row in rows.rows if row.valid]
    series = {name: np.empty_like(times) for name in Estimate.arrays if name != "times"}
    for start in range(0, times.size, 128):
        tile = slice(start, start + 128)
        amplitudes = np.empty((len(energies), times[tile].size), dtype=np.complex128)
        for index, levels in enumerate(energies):
            amplitudes[index] = trace_amplitude(
                levels,
                times=times[tile],
                window=None,
                multiplicity=generation.multiplicity,
                widths=None,
            )
        power = estimate_power(
            amplitudes,
            dimension=generation.dimension,
            window=None,
            multiplicity=generation.multiplicity,
            uncertainty=uncertainty,
        )
        for name, values in series.items():
            values[tile] = getattr(power, name)
    return Estimate(
        parent_id=rows.id,
        membership=rows.membership,
        generation=generation,
        retained=len(energies),
        times=times,
        **series,
    )


def predict(rows: Run, *, model, reference: None) -> Prediction:
    generation = rows.plan.generation
    if (
        set(model) != {"law", "times"}
        or model["law"] != "paired_uniform"
        or generation.law != "Poisson"
        or generation.frame != "GSE"
        or reference is not None
    ):
        raise ValueError(
            "Paired uniform prediction requires raw Poisson doublets and no external reference"
        )
    times = _time_grid(model["times"])
    ordinary, connected = poisson_power(
        times,
        dimension=generation.dimension,
        multiplicity=generation.multiplicity,
        radius=generation.radius,
    )
    return Prediction(
        parent_id=rows.id,
        membership=rows.membership,
        generation=generation,
        retained=int(rows.valid.sum()),
        times=times,
        ordinary=ordinary,
        connected=connected,
    )
