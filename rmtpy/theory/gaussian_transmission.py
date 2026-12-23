import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import cast, final

import numpy as np
from scipy.optimize import NoConvergence, newton_krylov

from ..compounds import CompoundEnsemble
from .covariance import (
    ApertureAlgebra,
    ComplexArray,
    DiagonalAperture,
)
from .transmission_prediction import DIAGNOSTIC_COLUMNS, TransmissionPrediction
from .transmission_solver import (
    ABSOLUTE_TOLERANCE,
    ENERGY_SEED_CACHE_BYTES,
    RELATIVE_TOLERANCE,
    RESIDUAL_TOLERANCE,
    _solve_from_energy_seed,
    scaled_energies,
)


def solve_gaussian_transmission(
    *,
    energies: np.ndarray,
    compound: CompoundEnsemble,
    channel_indices: tuple[int, ...],
    algebra: ApertureAlgebra | DiagonalAperture,
    audit=None,
) -> TransmissionPrediction:
    indices = list(channel_indices)
    mean = np.ones((len(indices), len(energies)), dtype=complex)
    transmission = np.zeros(mean.shape)
    diagnostics = np.zeros((len(energies), len(DIAGNOSTIC_COLUMNS)))
    diagnostics[:, 6:] = algebra.variance
    if not np.any(compound.couplings):
        return TransmissionPrediction(
            mean, transmission, diagnostics, "gaussian-finite-opening"
        )
    scaled = scaled_energies(energies, compound.ensemble.spectral_radius)
    cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    solver = _GaussianSolver(algebra)

    for energy in sorted({abs(float(value)) for value in scaled}):
        cache[energy] = solver.refine_energy(energy, audit=audit)
    for column, energy in enumerate(scaled):
        amplitudes, values, row = cache[abs(float(energy))]
        mean[:, column] = (
            amplitudes[indices].conj() if energy < 0 else amplitudes[indices]
        )
        transmission[:, column] = values[indices]
        diagnostics[column] = row
    return TransmissionPrediction(
        mean, transmission, diagnostics, "gaussian-finite-opening"
    )


@final
class _GaussianSolver:
    def __init__(self, algebra: ApertureAlgebra | DiagonalAperture) -> None:
        self.algebra = algebra
        self.shape = algebra.identity.shape
        self.aperture = algebra.aperture.real
        self.seeds: OrderedDict[float, np.ndarray] = OrderedDict()
        self.seed_capacity = ENERGY_SEED_CACHE_BYTES // (16 * algebra.identity.size + 512)
        self.iterations = 0

    def refine_energy(
        self, energy: float, *, audit=None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.iterations = 0
        scales = np.maximum(np.maximum(1.0, energy), self.aperture)

        start_eta = 1e-10 if 0.0 in self.seeds else 0.5
        initial = (
            (self.seeds[0.0] * scales).ravel()
            if 0.0 in self.seeds
            else (scales / (energy + 1j * (start_eta + self.aperture))).ravel()
        )
        previous_s = previous_t = None
        change = math.inf
        eta = start_eta
        for stage in range(25):
            try:
                solution, error = self.solve(energy, scales, eta, initial)
            except RuntimeError:
                if stage != 0 or eta == 0.5:
                    raise
                eta = 0.5
                initial = (scales / (energy + 1j * (eta + self.aperture))).ravel()
                solution, error = self.solve(energy, scales, eta, initial)
            matrix = cast(ComplexArray, solution.reshape(self.shape) / scales)
            if audit is not None:
                audit(self.algebra, matrix, energy, eta, 0, None, self.iterations)
            b = self.algebra.contraction(matrix)
            amplitudes = 1 - 1j * b

            values = np.asarray(
                self.algebra.contraction(
                    cast(
                        ComplexArray,
                        -2 * np.abs(matrix) ** 2 * self.algebra.covariance(matrix).imag,
                    )
                ).real
            )
            if previous_s is not None and previous_t is not None:
                change = float(
                    max(
                        np.max(abs(values - previous_t)),
                        np.max(abs(amplitudes - previous_s)),
                    )
                )
                stable = np.all(
                    abs(values - previous_t)
                    <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(values)
                ) and np.all(
                    abs(amplitudes - previous_s)
                    <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(amplitudes)
                )
                if eta == 0 and stable:
                    if np.any(values < -ABSOLUTE_TOLERANCE) or np.any(
                        values > 1 + ABSOLUTE_TOLERANCE
                    ):
                        raise RuntimeError("Unphysical Gaussian transmission prediction.")
                    row = np.array(
                        [
                            error,
                            0,
                            0,
                            change,
                            0,
                            self.iterations,
                            self.algebra.variance,
                            self.algebra.variance,
                        ]
                    )
                    return amplitudes, np.clip(values, 0, 1), row
            previous_s, previous_t, initial = amplitudes, values, solution
            eta = 0.0 if eta <= 1e-9 else eta * 0.2
        else:
            raise RuntimeError(f"Gaussian regulator refinement failed at E/R={energy:g}.")

    def solve(
        self,
        energy: float,
        scales: np.ndarray,
        eta: float,
        initial: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        algebra = self.algebra
        shape = self.shape
        aperture = self.aperture

        def residual(y: np.ndarray) -> np.ndarray:
            matrix = cast(ComplexArray, y.reshape(shape) / scales)
            denominator = energy + 1j * (eta + aperture) - algebra.covariance(matrix)
            return (y.reshape(shape) - scales / denominator).ravel()

        def count(_x: np.ndarray, _f: np.ndarray) -> None:
            self.iterations += 1

        def iterate(y: np.ndarray) -> tuple[np.ndarray, float]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    solution = (
                        y.copy()
                        if np.max(abs(residual(y))) < 2e-12
                        else cast(Callable[..., np.ndarray], newton_krylov)(
                            residual,
                            y,
                            f_tol=2e-12,
                            maxiter=180,
                            line_search="armijo",
                            callback=count,
                        )
                    )
                matrix = cast(ComplexArray, np.asarray(solution).reshape(shape) / scales)
                error = float(np.max(abs(residual(solution))))
                imaginary_converged = eta != 0 or np.all(
                    abs(np.imag(residual(solution)))
                    <= 1e-6 * np.maximum(abs(np.imag(solution)), np.finfo(float).tiny)
                )
                if (
                    not math.isfinite(error)
                    or error >= RESIDUAL_TOLERANCE
                    or not imaginary_converged
                    or not algebra.retarded(matrix)
                ):
                    raise ValueError("Non-retarded or unconverged Gaussian root")
                return np.asarray(solution), error
            except NoConvergence, ValueError, RuntimeWarning, np.linalg.LinAlgError:
                candidate = y.copy()
                for _ in range(2000):
                    candidate -= residual(candidate) / 2
                    self.iterations += 1
                    error = float(np.max(abs(residual(candidate))))
                    imaginary_converged = eta != 0 or np.all(
                        abs(np.imag(residual(candidate)))
                        <= 1e-6
                        * np.maximum(abs(np.imag(candidate)), np.finfo(float).tiny)
                    )
                    if (
                        error < 2e-12
                        and imaginary_converged
                        and algebra.retarded(
                            cast(ComplexArray, candidate.reshape(shape) / scales)
                        )
                    ):
                        return candidate, error
                raise RuntimeError(
                    f"Gaussian transmission failed at E/R={energy:.16g}, eta={eta:g}, "
                    f"backend={algebra.backend}, iterations={self.iterations}, residual={error}."
                ) from None

        seed = self.seeds.get(eta)
        seed_y = None if seed is None else (seed * scales).ravel()
        result, error = _solve_from_energy_seed(residual, initial, seed_y, iterate)
        if self.seed_capacity:
            self.seeds.pop(eta, None)
            while len(self.seeds) >= self.seed_capacity:
                self.seeds.popitem(last=False)
            self.seeds[eta] = result.reshape(shape) / scales
        return result, error
