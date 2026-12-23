import numpy as np

from .transmission import PreparedTransmission, channel_model
from .transmission_closure import ReferenceTransform, solve_transmission_closure
from .transmission_prediction import DIAGNOSTIC_COLUMNS, MODEL_IDENTIFIER, THEORY_BACKENDS
from .transmission_solver import (
    ABSOLUTE_TOLERANCE,
    RELATIVE_TOLERANCE,
    RESIDUAL_TOLERANCE,
)


def _full(compound, center, indices, trace):
    transform = ReferenceTransform(compound.ensemble)
    scaled = abs(center) / compound.ensemble.spectral_radius

    def verify(algebra, matrix, energy, eta, depth, zeta, iterations):
        if (
            energy != scaled
            or not np.isfinite(matrix).all()
            or not algebra.retarded(matrix, tolerance=0.0 if eta else 1e-9)
        ):
            raise RuntimeError("Invalid retarded matrix or energy")
        correction = 0j
        normalization = 0.0
        if zeta is not None:
            if not np.isfinite(zeta) or zeta.imag <= 0:
                raise RuntimeError("Invalid auxiliary retarded branch")
            g = transform(zeta, depth)
            normalization = abs(algebra.trace(matrix) / g - 1)
            correction = zeta - 1 / g - algebra.variance * g
        denominator = (
            (energy + 1j * eta - correction) * algebra.identity
            + 1j * algebra.aperture
            - algebra.covariance(matrix)
        )
        residual = float(np.max(abs(matrix @ denominator - algebra.identity)))
        if not (residual < RESIDUAL_TOLERANCE and normalization < RESIDUAL_TOLERANCE):
            raise RuntimeError(
                f"Failed substitution: residual={residual}, normalization={normalization}"
            )
        trace["stages"].append(
            dict(
                eta=float(eta),
                depth=depth,
                residual=residual,
                normalization=float(normalization),
                iterations=iterations,
            )
        )
        b = algebra.contraction(matrix)
        mean = 1 - 1j * (b if indices is None else b[list(indices)])
        trace["mean"] = mean if center >= 0 else mean.conj()

    return solve_transmission_closure(
        compound=compound,
        energies=np.array([center]),
        channel_indices=indices,
        reduce_sectors=False,
        _audit=verify,
    )


def verify_result(mean, t, diagnostics, *, channels):
    if (
        mean.shape != (channels,)
        or t.shape != (channels,)
        or diagnostics.shape != (len(DIAGNOSTIC_COLUMNS),)
        or not np.isfinite(mean).all()
        or not np.all((t >= 0) & (t <= 1))
        or not np.isfinite(diagnostics).all()
        or np.any(diagnostics < 0)
    ):
        raise ValueError("Invalid channel values or diagnostics")
    residual, eta, _, change, depth_change, *_ = diagnostics
    tolerance = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE
    if (
        residual >= RESIDUAL_TOLERANCE
        or eta > 1e-9
        or max(change, depth_change) > tolerance
    ):
        raise ValueError("Unconverged center solution")
    error = float(np.max(abs(1 - abs(mean) ** 2 - t)))
    if error > RESIDUAL_TOLERANCE:
        raise ValueError("Invalid transmission normalization")
    return error


def verify_trace(trace, row, law, error):
    requested = trace["requested"]
    switched = trace["effective"] != requested
    stages = trace["stages"]
    if (
        requested not in THEORY_BACKENDS[1:]
        or trace["model"] != MODEL_IDENTIFIER
        or (law == "optical") != (requested == "semicircle-optical")
        or switched != bool(trace["failure"])
        or switched != bool(stages)
        or trace["validation"] != dict(normalization=error, residual=row[0], eta=row[1])
    ):
        raise ValueError("Inconsistent placement evidence")
    if not switched:
        return
    eta = [step["eta"] for step in stages]
    iterations = [step["iterations"] for step in stages]
    if (
        len(stages) < 2
        or eta[0] < 0.5
        or eta[-1] != row[1]
        or stages[-1]["depth"] != row[2]
        or iterations[-1] != row[5]
        or (eta[-1] == 0) != (requested == "gaussian-finite-opening")
        or np.any(np.diff(eta) > 0)
        or np.any(np.diff(iterations) < 0)
        or trace["effective"] != _ALTERNATIVES.get(requested)
        or any(
            not 0 <= stage[key] < RESIDUAL_TOLERANCE
            for stage in stages
            for key in ("normalization", "residual")
        )
    ):
        raise ValueError("Invalid continuation or full contraction")


_ALTERNATIVES = {
    "poisson-groups": "diagonal",
    "fermion-number": "clifford-blocks",
    "gaussian-finite-opening": "diagonal",
}


def solve(generation, contacts, multiplier, center, law, *, fallback=_full):
    if law not in ("self_consistent", "optical"):
        raise ValueError("Specify self_consistent or optical")
    compound, indices = channel_model(
        ensemble=generation, contacts=contacts, multiplier=multiplier
    )
    solver = PreparedTransmission(
        compound,
        reference_model="ensemble" if law == "self_consistent" else "semicircle-optical",
    )
    requested = solver.algebra.backend if solver.algebra else "semicircle-optical"
    trace = dict(
        requested=requested,
        effective=requested,
        failure=None,
        stages=[],
        model=MODEL_IDENTIFIER,
    )
    failure = None
    try:
        result = solver.predict(energies=np.array([center]), channel_indices=indices)
    except RuntimeError as error:
        if requested not in _ALTERNATIVES:
            raise
        failure = str(error) or type(error).__name__
        if error.__cause__ is not None:
            failure += f" Cause: {error.__cause__}"
        trace.update(failure=failure, effective=_ALTERNATIVES[requested])
    try:
        if failure:
            result = fallback(compound, center, indices, trace)
        if (
            result.mean_scattering_amplitudes.shape != (contacts.channels, 1)
            or result.transmission_coefficients.shape != (contacts.channels, 1)
            or result.diagnostics.shape != (1, len(DIAGNOSTIC_COLUMNS))
        ):
            raise ValueError("Expected a single physical center and every channel")
        mean = result.mean_scattering_amplitudes[:, 0]
        t = result.transmission_coefficients[:, 0]
        row = result.diagnostics[0]
        error = verify_result(mean, t, row, channels=contacts.channels)
        if result.model_identifier != MODEL_IDENTIFIER or result.backend != (
            requested if requested == "gaussian-finite-opening" else trace["effective"]
        ):
            raise ValueError("Changed transmission model")
        if failure and not np.array_equal(trace.pop("mean"), mean):
            raise ValueError("Invalid full contraction")
        trace["validation"] = dict(
            normalization=error, residual=float(row[0]), eta=float(row[1])
        )
        verify_trace(trace, row, law, error)
        return mean, t, row, trace
    except (
        RuntimeError,
        ValueError,
        ArithmeticError,
        AttributeError,
        TypeError,
        IndexError,
        KeyError,
        np.linalg.LinAlgError,
    ) as error:
        if failure:
            raise RuntimeError(
                f"Grouped solve: {failure}. Full solve: {error}"
            ) from error
        raise
