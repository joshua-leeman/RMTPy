import cmath
import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Literal, cast, final

import numpy as np
from scipy.optimize import NoConvergence, newton_krylov

from ...compounds import CompoundEnsemble
from ...ensembles.many_body_ensemble import ManyBodyEnsemble
from ...ensembles.poisson_ensemble import PoissonEnsemble
from ...ensembles.syk_model import SachdevYeKitaevEnsemble
from ...ensembles.wigner_dyson_ensemble import WignerDysonEnsemble
from ...grids import to_increasing_energy_grid
from .transmission_covariance import (
    ApertureAlgebra,
    ComplexArray,
    DiagonalAperture,
    RealArray,
    _ApertureEigenbasis,
    prepare_aperture,
)
from .transmission_prediction import DIAGNOSTIC_COLUMNS, MODEL_IDENTIFIER
from .transmission_prediction import TransmissionPrediction as TransmissionPrediction
from .transmission_solver import (
    ABSOLUTE_TOLERANCE as ABSOLUTE_TOLERANCE,
)
from .transmission_solver import (
    ENERGY_SEED_CACHE_BYTES as ENERGY_SEED_CACHE_BYTES,
)
from .transmission_solver import (
    RELATIVE_TOLERANCE as RELATIVE_TOLERANCE,
)
from .transmission_solver import (
    RESIDUAL_TOLERANCE as RESIDUAL_TOLERANCE,
)
from .transmission_solver import (
    _solve_from_energy_seed as _solve_from_energy_seed,
)

_NEWTON_TOLERANCE = 2e-11


@final
class ReferenceTransform:
    def __init__(self, ensemble: ManyBodyEnsemble):
        self.uniform = isinstance(ensemble, PoissonEnsemble)
        self.eta = (
            ensemble.suppression
            if isinstance(ensemble, SachdevYeKitaevEnsemble) and not self.uniform
            else 0.0
        )
        self.second_moment = 1 / 3 if self.uniform else (1 - self.eta) / 4
        self.depth = (
            max(32, math.ceil(math.log(1e-15) / math.log(abs(self.eta))))
            if self.eta
            else 0
        )

    def __call__(self, z: complex, depth: int | None = None) -> complex:
        if self.uniform:
            return cmath.atanh(1 / z)
        tail = 2 / (z + cmath.sqrt(z - 1) * cmath.sqrt(z + 1))
        if not self.eta:
            return complex(tail)
        for j in range(self.depth if depth is None else depth, 0, -1):
            tail = 1 / (z - (1 - self.eta**j) * tail / 4)
        return complex(tail)

    def self_energy(self, z: complex, depth: int) -> complex:
        if self.uniform:
            if abs(z) > 8:
                numerator = sum(1 / ((2 * j + 1) * z ** (2 * j)) for j in range(1, 13))
                return numerator / self(z)
            return z - 1 / self(z)
        tail = 2 / (z + cmath.sqrt(z - 1) * cmath.sqrt(z + 1))
        for j in range(depth, 1, -1):
            tail = 1 / (z - (1 - self.eta**j) * tail / 4)
        return complex((1 - self.eta) * tail / 4)


def solve_transmission_closure(
    *,
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    compound: CompoundEnsemble,
    channel_indices: tuple[int, ...] | None = None,
    reduce_sectors: bool = True,
    reference_model: Literal["ensemble"] = "ensemble",
    _algebra: ApertureAlgebra | DiagonalAperture | None = None,
) -> TransmissionPrediction:
    energy_values = np.asarray(energies, dtype=np.float64)
    if energy_values.shape == (1,) and np.all(np.isfinite(energy_values)):
        energies = energy_values.copy()
        energies.flags.writeable = False
    else:
        energies = to_increasing_energy_grid(energies)
    if reference_model != "ensemble":
        raise ValueError(f"Unknown transmission reference model: {reference_model}.")
    scaled_energy_label = "E/R"
    energy_scale = compound.ensemble.spectral_radius
    model_identifier = MODEL_IDENTIFIER
    indices = (
        tuple(range(compound.num_open_channels))
        if channel_indices is None
        else tuple(channel_indices)
    )
    if any(
        isinstance(index, bool) or not isinstance(index, (int, np.integer))
        for index in cast(tuple[object, ...], indices)
    ):
        raise ValueError("Selected channel indices must be distinct valid integers.")
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(
            isinstance(i, bool) or i < 0 or i >= compound.num_open_channels
            for i in indices
        )
    ):
        raise ValueError("Selected channel indices must be distinct valid integers.")
    algebra = (
        _algebra
        if _algebra is not None
        else prepare_aperture(compound, reduce_sectors=reduce_sectors)
    )
    if isinstance(compound.ensemble, WignerDysonEnsemble):
        from .gaussian_transmission import solve_gaussian_transmission

        return solve_gaussian_transmission(
            energies=energies, compound=compound, channel_indices=indices, algebra=algebra
        )
    transform = ReferenceTransform(compound.ensemble)
    variance = algebra.variance
    mean = np.ones((len(indices), len(energies)), dtype=np.complex128)
    transmission = np.zeros(mean.shape, dtype=np.float64)
    diagnostics = np.zeros((len(energies), len(DIAGNOSTIC_COLUMNS)), dtype=np.float64)
    diagnostics[:, 6:] = variance, transform.second_moment
    if not np.any(compound.couplings):
        return TransmissionPrediction(
            mean, transmission, diagnostics, algebra.backend, model_identifier
        )

    solver = _ClosureSolver(
        algebra, transform, energy_scale, model_identifier, scaled_energy_label
    )

    scaled = np.asarray(energies) / energy_scale
    cache: dict[float, tuple[ComplexArray, RealArray, RealArray]] = {}
    aperture_scale = (
        float(np.max(algebra.aperture.real))
        if algebra.identity.ndim == 1
        else float(np.max(np.linalg.eigvalsh(algebra.aperture)))
    )
    initial_absorption = max(0.5, aperture_scale)
    max_stages = max(
        19, math.ceil(math.log(initial_absorption / 1e-10) / math.log(5)) + 4
    )
    for energy in sorted(
        {round(abs(float(value)), 14) for value in cast(list[float], scaled.tolist())}
    ):
        cache[float(energy)] = solver.refine_energy(
            energy, initial_absorption, max_stages
        )
    for j, energy in enumerate(cast(list[float], scaled.tolist())):
        amplitudes, values, row = cache[round(abs(energy), 14)]
        mean[:, j] = (
            amplitudes[list(indices)].conj() if energy < 0 else amplitudes[list(indices)]
        )
        transmission[:, j] = values[list(indices)]
        diagnostics[j] = row
    return TransmissionPrediction(
        mean, transmission, diagnostics, algebra.backend, model_identifier
    )


@final
class _ClosureSolver:
    def __init__(
        self,
        algebra: ApertureAlgebra | DiagonalAperture,
        transform: ReferenceTransform,
        energy_scale: float,
        model_identifier: str,
        scaled_energy_label: str,
    ) -> None:
        self.algebra = (
            _ApertureEigenbasis(algebra)
            if isinstance(algebra, ApertureAlgebra)
            and algebra.clifford is not None
            and algebra.identity.ndim == 3
            else algebra
        )
        self.transform = transform
        self.variance = algebra.variance
        self.energy_scale = energy_scale
        self.model_identifier = model_identifier
        self.scaled_energy_label = scaled_energy_label
        self.shape = algebra.identity.shape
        self.size = algebra.identity.size
        self.iteration_count = 0
        self.seed_capacity = ENERGY_SEED_CACHE_BYTES // (16 * (self.size + 1) + 512)
        self.energy_seeds: OrderedDict[tuple[float, int], ComplexArray] = OrderedDict()

    def refine_energy(
        self, energy: float, initial_absorption: float, max_stages: int
    ) -> tuple[ComplexArray, RealArray, RealArray]:
        self.iteration_count = 0
        depth = self.transform.depth

        initial_m = self.algebra.inverse(
            (energy + 1j * initial_absorption) * self.algebra.identity
            + 1j * self.algebra.aperture
        )
        initial_g = self.algebra.trace(initial_m)
        initial_zeta = 1 / initial_g + self.transform.second_moment * initial_g
        initial = np.append(initial_m.ravel(), initial_zeta)
        previous_t: RealArray | None = None
        previous_b: ComplexArray | None = None
        change, depth_change = np.inf, 0.0
        absorption = initial_absorption
        previous_absorption = absorption
        for _stage in range(max_stages):
            solution, error = self.continue_solve(
                energy, absorption, depth, initial, previous_absorption
            )
            matrix, _ = self.decode(solution)
            b = self.algebra.contraction(matrix)
            t = -2 * b.imag - np.abs(b) ** 2
            if previous_t is not None and previous_b is not None:
                change = float(
                    max(np.max(np.abs(t - previous_t)), np.max(np.abs(b - previous_b)))
                )
                stable = np.all(
                    np.abs(t - previous_t)
                    <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(t)
                ) and np.all(
                    np.abs(b - previous_b)
                    <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(1 - 1j * b)
                )
                if absorption <= 1e-9 and stable:
                    if depth:
                        refined, refined_error = self.solve(
                            energy, absorption, depth * 2, solution
                        )
                        refined_b = self.algebra.contraction(self.decode(refined)[0])
                        refined_t = cast(
                            RealArray, -2 * refined_b.imag - np.abs(refined_b) ** 2
                        )
                        depth_change = float(
                            max(
                                np.max(np.abs(refined_t - t)),
                                np.max(np.abs(refined_b - b)),
                            )
                        )
                        if not np.all(
                            np.abs(refined_t - t)
                            <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(refined_t)
                        ) or not np.all(
                            np.abs(refined_b - b)
                            <= ABSOLUTE_TOLERANCE
                            + RELATIVE_TOLERANCE * np.abs(1 - 1j * refined_b)
                        ):
                            depth *= 2
                            initial = refined
                            continue
                        solution, error, b, t = (
                            refined,
                            refined_error,
                            refined_b,
                            refined_t,
                        )
                        depth *= 2
                    if np.any(t < -ABSOLUTE_TOLERANCE) or np.any(
                        t > 1 + ABSOLUTE_TOLERANCE
                    ):
                        raise RuntimeError(
                            f"Unphysical closure transmission at {self.scaled_energy_label}={energy}: range=({t.min()}, {t.max()})."
                        )

                    t = np.clip(t, 0, 1)
                    row = np.array(
                        [
                            error,
                            absorption,
                            depth,
                            change,
                            depth_change,
                            self.iteration_count,
                            self.variance,
                            self.transform.second_moment,
                        ]
                    )
                    return 1 - 1j * b, t, row
            previous_t, previous_b, initial = t, b, solution
            previous_absorption = absorption
            absorption *= 0.2
        else:
            raise RuntimeError(
                f"Regularization/depth refinement failed at {self.scaled_energy_label}={energy}: change={change}, cf_change={depth_change}, eta={absorption}, depth={depth}."
            )

    def decode(self, vector: ComplexArray) -> tuple[ComplexArray, complex]:
        return vector[: self.size].reshape(self.shape), complex(
            cast(np.complexfloating, vector[-1])
        )

    def solve(
        self, energy: float, absorption: float, depth: int, initial: ComplexArray
    ) -> tuple[ComplexArray, float]:
        algebra = self.algebra
        transform = self.transform
        variance = self.variance
        decode = self.decode

        variable_scale = np.ones(self.size + 1)
        if not transform.uniform:
            aperture_diagonal = (
                algebra.aperture.real
                if algebra.identity.ndim == 1
                else np.diagonal(algebra.aperture, axis1=-2, axis2=-1).real
            )
            # Balance SYK open and closed directions before finite differencing.
            # The auxiliary spectral variable has the reciprocal resolvent scale.
            damping = np.sqrt(max(1.0, abs(energy), absorption) + aperture_diagonal)
            matrix_scale = (
                1 / damping**2
                if algebra.identity.ndim == 1
                else 1 / (damping[..., :, None] * damping[..., None, :])
            )
            variable_scale[:-1] = matrix_scale.ravel()
            variable_scale[-1] = max(1.0, abs(initial[-1]))
        residual_scale = variable_scale.copy()
        residual_scale[-1] = 1.0

        def residual(vector: ComplexArray) -> ComplexArray:
            matrix, zeta = decode(vector)
            g = algebra.trace(matrix)
            target = transform(zeta, depth)

            correction = transform.self_energy(zeta, depth) - variance * target
            denominator = (
                (energy + 1j * absorption - correction) * algebra.identity
                + 1j * algebra.aperture
                - algebra.covariance(matrix)
            )
            return np.append(
                (matrix - algebra.inverse(denominator)).ravel(), g / target - 1
            )

        def scaled_residual(vector: ComplexArray) -> ComplexArray:
            return residual(vector) / residual_scale

        def count(_x: ComplexArray, _f: ComplexArray) -> None:
            self.iteration_count += 1

        def iterate(guess: ComplexArray) -> tuple[ComplexArray, float]:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                try:
                    solution = (
                        guess.copy()
                        if np.max(np.abs(scaled_residual(guess))) < _NEWTON_TOLERANCE
                        else cast(Callable[..., ComplexArray], newton_krylov)(
                            lambda vector: scaled_residual(vector * variable_scale),
                            guess / variable_scale,
                            f_tol=_NEWTON_TOLERANCE,
                            maxiter=180,
                            line_search="armijo",
                            callback=count,
                        )
                        * variable_scale
                    )
                except (
                    NoConvergence,
                    ValueError,
                    RuntimeWarning,
                    np.linalg.LinAlgError,
                ) as exc:
                    raise RuntimeError(
                        f"Self-consistent transmission failed at E={energy * self.energy_scale:.16g} "
                        + f"({self.scaled_energy_label}={energy:.16g}, eta={absorption:g}, depth={depth}, "
                        + f"backend={algebra.backend}, model={self.model_identifier}, iterations={self.iteration_count})."
                    ) from exc
            final_residual = residual(solution)
            error = float(cast(np.floating, np.max(np.abs(final_residual))))
            scaled_error = float(np.max(np.abs(final_residual / residual_scale)))
            matrix, zeta = decode(solution)
            if (
                not np.isfinite(error)
                or error >= RESIDUAL_TOLERANCE
                or not np.isfinite(scaled_error)
                or scaled_error > _NEWTON_TOLERANCE
                or zeta.imag <= 0
                or not algebra.retarded(matrix)
            ):
                raise RuntimeError(
                    f"Non-retarded or unconverged closure at {self.scaled_energy_label}={energy}: residual={error}, scaled_residual={scaled_error}, zeta={zeta}."
                )
            return solution, error

        key = (absorption, depth)
        solution, error = _solve_from_energy_seed(
            scaled_residual, initial, self.energy_seeds.get(key), iterate
        )
        if self.seed_capacity:
            self.energy_seeds.pop(key, None)
            while len(self.energy_seeds) >= self.seed_capacity:
                self.energy_seeds.popitem(last=False)
            self.energy_seeds[key] = solution.copy()
        return solution, error

    def continue_solve(
        self,
        energy: float,
        absorption: float,
        depth: int,
        initial: ComplexArray,
        previous_absorption: float,
        subdivisions: int = 0,
    ) -> tuple[ComplexArray, float]:
        try:
            return self.solve(energy, absorption, depth, initial)
        except RuntimeError:
            if subdivisions >= 10 or previous_absorption <= absorption:
                raise
            intermediate = math.sqrt(absorption * previous_absorption)
            bridge, _ = self.continue_solve(
                energy,
                intermediate,
                depth,
                initial,
                previous_absorption,
                subdivisions + 1,
            )
            return self.continue_solve(
                energy, absorption, depth, bridge, intermediate, subdivisions + 1
            )
