import copy
import math
import unittest
from itertools import combinations
from typing import cast
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, ManyBodyEnsemble, Poisson
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    ReferenceTransform,
    _solve_from_energy_seed,
    self_consistent_transmission,
)
from rmtpy.simulations.transmission_coefficients.transmission_closure import (
    _ClosureSolver,
)
from rmtpy.simulations.transmission_coefficients.transmission_covariance import (
    ApertureAlgebra,
    CliffordCovariance,
    ComplexArray,
    _ApertureEigenbasis,
)


def gaussian_basis(flag: str, dimension: int) -> list[ComplexArray]:
    """Independent unit-variance coefficients in the actual matrix generators."""
    half = dimension // 2
    size = half if flag in ("GSE", "BdGC") else dimension
    matrices: list[ComplexArray] = []
    for i in range(size):
        if flag != "BdGD":
            a = np.zeros((size, size), complex)
            a[i, i] = np.sqrt(2)
            matrices.append(a)
        for j in range(i + 1, size):
            if flag != "BdGD":
                a = np.zeros((size, size), complex)
                a[i, j] = a[j, i] = 1
                matrices.append(a)
            if flag != "GOE":
                a = np.zeros((size, size), complex)
                a[i, j], a[j, i] = 1j, -1j
                matrices.append(a)
    if size == dimension:
        return matrices
    sign = 1 if flag == "GSE" else -1
    zeros = np.zeros((half, half))
    result = [np.block([[a, zeros], [zeros, sign * a.conj()]]) for a in matrices]
    for i in range(half):
        for j in range(i if flag == "BdGC" else i + 1, half):
            for value in (1, 1j):
                b = np.zeros((half, half), complex)
                b[i, j] = value * (np.sqrt(2) if i == j else 1)
                if j != i:
                    b[j, i] = -sign * value
                result.append(np.block([[zeros, b], [b.conj().T, zeros]]))
    return [np.asarray(matrix, dtype=np.complex128) for matrix in result]


def direct_syk_covariance(ensemble: SYK, matrix: ComplexArray) -> ComplexArray:
    basis = ensemble.majorana_fermion_basis
    result = np.zeros(matrix.shape, dtype=np.complex128)
    for indices in combinations(range(ensemble.num_majoranas), ensemble.q):
        monomial = basis.majorana_fermions[indices[0]]
        for index in indices[1:]:
            monomial = monomial @ basis.majorana_fermions[index]
        a = monomial[basis.parity_block_slice].toarray()
        if ensemble.q % 4 == 2:
            a = 1j * a
        result += a @ matrix @ a
    return result * (ensemble.std_dev / ensemble.spectral_radius) ** 2


class CovarianceTests(unittest.TestCase):
    def test_aperture_eigenbasis_matches_independent_dense_maps(self) -> None:
        rng = np.random.default_rng(13874)
        for nm, nf, even in ((8, 2, True), (12, 1, False), (16, 2, True)):
            with self.subTest(nm=nm):
                ensemble = SYK(num_majoranas=nm, q=4, is_even_parity=even)
                count = math.comb(nm // 2, nf)
                profile = (
                    np.repeat(np.linspace(0.3, 1.4, count // 2), 2)
                    if ensemble.dyson_index == 4
                    else np.linspace(0.3, 1.4, count)
                )
                profile[:2] = 0
                algebra = ApertureAlgebra(
                    SYKCompoundEnsemble(
                        ensemble=ensemble,
                        num_free_complex_fermions=nf,
                        couplings=math.sqrt(ensemble.spectral_radius) * profile,
                    ),
                    reduce_sectors=False,
                )
                coordinates = _ApertureEigenbasis(algebra)
                matrix = rng.normal(size=algebra.identity.shape) + 1j * rng.normal(
                    size=algebra.identity.shape
                )
                original = coordinates.to_original(matrix)
                dense = np.zeros((ensemble.dimension, ensemble.dimension), complex)
                rows, cols = algebra.blocks[:, :, None], algebra.blocks[:, None, :]
                dense[rows, cols] = original
                covariance = CliffordCovariance(ensemble).dense(dense)
                v = algebra.v.toarray()
                np.testing.assert_allclose(
                    coordinates.to_original(coordinates.covariance(matrix)),
                    covariance[rows, cols],
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    coordinates.contraction(matrix),
                    np.diag(v.conj().T @ dense @ v),
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    coordinates.trace(matrix),
                    np.trace(dense) / ensemble.dimension,
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    coordinates.from_original(original), matrix, atol=2e-14
                )
                np.testing.assert_allclose(
                    coordinates.to_original(coordinates.aperture),
                    algebra.aperture,
                    atol=2e-14,
                )
                self.assertTrue(coordinates.retarded(-1j * coordinates.identity))
                self.assertFalse(coordinates.retarded(1j * coordinates.identity))

    def test_prepared_operators_match_matrix_free_maps_and_respect_cutoff(self) -> None:
        rng = np.random.default_rng(1881)
        compounds = (
            CompoundEnsemble(num_free_complex_fermions=1, ensemble=GOE(num_majoranas=8)),
            PoissonCompoundEnsemble(
                num_free_complex_fermions=1, ensemble=Poisson(num_majoranas=8)
            ),
            SYKCompoundEnsemble(
                ensemble=SYK(num_majoranas=8, q=4, is_even_parity=False),
                num_free_complex_fermions=1,
            ),
            SYKCompoundEnsemble(
                ensemble=SYK(num_majoranas=10, q=4, is_even_parity=False),
                num_free_complex_fermions=1,
            ),
        )
        for compound in compounds:
            with self.subTest(ensemble=type(compound.ensemble).__name__):
                prepared = ApertureAlgebra(compound)
                with patch(
                    "rmtpy.simulations.transmission_coefficients.transmission_covariance.MAX_PREPARED_UNKNOWNS",
                    0,
                ):
                    control = ApertureAlgebra(compound)
                self.assertIsNone(control._covariance_operator)
                self.assertIsNone(control._contraction_operator)
                self.assertIsNotNone(prepared._contraction_operator)
                x = rng.normal(size=prepared.identity.shape) + 1j * rng.normal(
                    size=prepared.identity.shape
                )
                np.testing.assert_allclose(
                    prepared.covariance(x), control.covariance(x), atol=2e-14
                )
                np.testing.assert_allclose(
                    prepared.contraction(x), control.contraction(x), atol=2e-14
                )
        # A real larger algebra must bypass preparation without a patched limit.
        large = ApertureAlgebra(
            CompoundEnsemble(num_free_complex_fermions=1, ensemble=GUE(num_majoranas=18))
        )
        self.assertGreater(large.identity.size, 128)
        self.assertIsNone(large._covariance_operator)
        self.assertIsNone(large._contraction_operator)

    def test_gaussian_kernels_against_independent_coefficient_matrices(self) -> None:
        for cls in (GOE, GUE, GSE, BdGC, BdGD):
            with self.subTest(cls=cls):
                ensemble = cls(num_majoranas=6)
                algebra = ApertureAlgebra(
                    CompoundEnsemble(
                        num_free_complex_fermions=1,
                        ensemble=ensemble,
                        symmetry_preserving_contacts=False,
                    )
                )
                x = np.diag(np.array([0.3 + 0.2j, -0.8j, 1.7, -0.6]))
                exact = sum(a @ x @ a for a in gaussian_basis(ensemble.initialism, 4))
                exact *= (ensemble.std_dev / ensemble.spectral_radius) ** 2
                actual = algebra.covariance(np.diag(x)[:, None, None])[:, 0, 0]
                np.testing.assert_allclose(actual, np.diag(exact), atol=2e-15)
                np.testing.assert_allclose(exact, np.diag(np.diag(exact)), atol=2e-15)

    def test_clifford_modes_all_interaction_orders_and_symmetry_classes(self) -> None:
        rng = np.random.default_rng(11941)
        for nm, q in ((6, 2), (6, 4), (8, 4), (12, 4), (8, 6), (10, 8), (12, 10)):
            for even in (True, False):
                with self.subTest(nm=nm, q=q, even=even):
                    ensemble = SYK(num_majoranas=nm, q=q, is_even_parity=even)
                    d = ensemble.dimension
                    x = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                    np.testing.assert_allclose(
                        CliffordCovariance(ensemble).dense(x),
                        direct_syk_covariance(ensemble, x),
                        atol=2e-14,
                    )

    def test_sector_and_block_solvers_uniform_unequal_and_kramers(self) -> None:
        for nm, q, even, nf in (
            (10, 2, True, 2),
            (10, 4, True, 2),
            (10, 6, False, 1),
            (12, 4, False, 1),
            (8, 4, True, 2),
        ):
            ensemble = SYK(num_majoranas=nm, q=q, is_even_parity=even)
            count = math.comb(nm // 2, nf)
            for unequal in (False, True):
                couplings = np.full(count, math.sqrt(ensemble.spectral_radius))
                if unequal:
                    couplings *= (
                        np.repeat(np.linspace(0.3, 1.4, count // 2), 2)
                        if ensemble.dyson_index == 4
                        else np.linspace(0.3, 1.4, count)
                    )
                compound = SYKCompoundEnsemble(
                    ensemble=ensemble, num_free_complex_fermions=nf, couplings=couplings
                )
                energies = ensemble.spectral_radius * np.array([0.0, 0.63, 1.2])
                optimized = self_consistent_transmission(
                    energies=energies, compound=compound
                )
                general = self_consistent_transmission(
                    energies=energies, compound=compound, reduce_sectors=False
                )
                np.testing.assert_allclose(
                    optimized.mean_scattering_amplitudes,
                    general.mean_scattering_amplitudes,
                    atol=1e-8,
                )
                # Independent dense covariance verifies the inverse-closed block algebra.
                algebra = ApertureAlgebra(compound, reduce_sectors=False)
                x = algebra.identity * (0.4 - 0.7j) + algebra.aperture * (0.2 + 0.3j)
                dense = np.zeros((ensemble.dimension, ensemble.dimension), complex)
                dense[algebra.blocks[:, :, None], algebra.blocks[:, None, :]] = x
                mapped = CliffordCovariance(ensemble).dense(dense)
                np.testing.assert_allclose(
                    algebra.covariance(x),
                    mapped[algebra.blocks[:, :, None], algebra.blocks[:, None, :]],
                    atol=2e-14,
                )


class ClosureTests(unittest.TestCase):
    def test_syk_plot_boundary_couplings_converge(self) -> None:
        ensemble = SYK(num_majoranas=16, q=4, is_even_parity=True)
        tails, means = [], []
        for strength in (1e-5, 0.1, 1.0, 10.0, 805.7122635482672, 25782.79243354455):
            with self.subTest(strength=strength):
                compound = SYKCompoundEnsemble(
                    ensemble=ensemble,
                    num_free_complex_fermions=2,
                    couplings=np.full(28, strength * math.sqrt(ensemble.spectral_radius)),
                )
                prediction = self_consistent_transmission(
                    energies=np.array([0.0]), compound=compound
                )
                t = prediction.transmission_coefficients
                means.append(float(np.mean(t)))
                self.assertTrue(np.all(np.isfinite(t) & (t > 0) & (t <= 1)))
                np.testing.assert_allclose(
                    t + np.abs(prediction.mean_scattering_amplitudes) ** 2,
                    1,
                    atol=2e-14,
                )
                self.assertLess(prediction.diagnostics[0, 0], 1e-9)
                self.assertLessEqual(prediction.diagnostics[0, 1], 1e-9)
                self.assertGreaterEqual(prediction.diagnostics[0, 2], 64)
                self.assertEqual(prediction.backend, "clifford-blocks")
                if strength > 800:
                    tails.append(strength**2 * float(np.mean(t)))
        # The scan extends beyond the resolved positive plot endpoint on both sides.
        self.assertLess(means[0], np.sqrt(np.finfo(float).eps))
        self.assertLess(means[-1], np.sqrt(np.finfo(float).eps))
        np.testing.assert_allclose(tails[0], tails[1], rtol=1e-5)

    def test_small_physical_residual_does_not_skip_open_direction_correction(
        self,
    ) -> None:
        ensemble = SYK(num_majoranas=16, q=4, is_even_parity=True)
        compound = SYKCompoundEnsemble(
            ensemble=ensemble,
            num_free_complex_fermions=2,
            couplings=np.full(
                28, 25782.79243354455 * math.sqrt(ensemble.spectral_radius)
            ),
        )
        solver = _ClosureSolver(
            ApertureAlgebra(compound),
            ReferenceTransform(ensemble),
            ensemble.spectral_radius,
            "test-model",
            "E/R",
        )
        algebra = solver.algebra
        matrix = algebra.inverse(1j * (algebra.identity + algebra.aperture))
        g = algebra.trace(matrix)
        initial = np.append(matrix.ravel(), 1 / g + solver.transform.second_moment * g)
        expected, _ = solver.solve(0.0, 1.0, 32, initial)
        perturbed = expected.copy()
        opened = int(np.argmax(algebra.aperture.real))
        perturbed[opened] *= 1.0001
        # A physically tiny error still changes the channel contraction materially.
        self.assertLess(abs(perturbed[opened] - expected[opened]), 2e-11)
        solver.energy_seeds.clear()
        before = solver.iteration_count
        actual, _ = solver.solve(0.0, 1.0, 32, perturbed)
        self.assertGreater(solver.iteration_count, before)
        np.testing.assert_allclose(
            algebra.contraction(solver.decode(actual)[0]),
            algebra.contraction(solver.decode(expected)[0]),
            atol=2e-11,
            rtol=2e-11,
        )

    def test_syk_extreme_unequal_and_closed_channels_across_symmetry_classes(
        self,
    ) -> None:
        for nm, nf, even in (
            (8, 2, True),
            (10, 1, False),
            (12, 1, False),
            (14, 2, True),
            (16, 1, False),
            (16, 2, True),
            (18, 1, False),
            (18, 2, True),
        ):
            with self.subTest(nm=nm, nf=nf):
                ensemble = SYK(num_majoranas=nm, q=4, is_even_parity=even)
                count = math.comb(nm // 2, nf)
                profile = (
                    np.repeat(np.linspace(0.3, 1.4, count // 2), 2)
                    if ensemble.dyson_index == 4
                    else np.linspace(0.3, 1.4, count)
                )
                profile[:2] = 0
                compound = SYKCompoundEnsemble(
                    ensemble=ensemble,
                    num_free_complex_fermions=nf,
                    couplings=25782.79243354455
                    * math.sqrt(ensemble.spectral_radius)
                    * profile,
                )
                prediction = self_consistent_transmission(
                    energies=ensemble.spectral_radius * np.array([-0.7, 0.0, 0.7, 1.2]),
                    compound=compound,
                )
                t = prediction.transmission_coefficients
                self.assertTrue(np.all(np.isfinite(t) & (t >= 0) & (t <= 1)))
                np.testing.assert_array_equal(t[:2], np.zeros_like(t[:2]))
                np.testing.assert_allclose(prediction.mean_scattering_amplitudes[:2], 1)
                np.testing.assert_allclose(
                    prediction.mean_scattering_amplitudes[:, 0],
                    prediction.mean_scattering_amplitudes[:, 2].conj(),
                )
                self.assertTrue(np.all(prediction.diagnostics[:, 0] < 1e-9))
                self.assertTrue(np.all(prediction.diagnostics[:, 1] <= 1e-9))

    def test_syk_aperture_coordinates_preserve_ordinary_coupling_predictions(
        self,
    ) -> None:
        for nm, nf, even in ((8, 2, True), (12, 1, False)):
            ensemble = SYK(num_majoranas=nm, q=4, is_even_parity=even)
            for strength in (0.1, 1.0, 10.0):
                with self.subTest(nm=nm, strength=strength):
                    compound = SYKCompoundEnsemble(
                        ensemble=ensemble,
                        num_free_complex_fermions=nf,
                        couplings=np.full(
                            math.comb(nm // 2, nf),
                            strength * math.sqrt(ensemble.spectral_radius),
                        ),
                    )
                    energies = ensemble.spectral_radius * np.array([0.0, 0.4, 1.2])
                    actual = self_consistent_transmission(
                        energies=energies, compound=compound
                    )
                    with patch(
                        "rmtpy.simulations.transmission_coefficients.transmission_closure._ApertureEigenbasis",
                        side_effect=lambda algebra: algebra,
                    ):
                        original = self_consistent_transmission(
                            energies=energies, compound=compound
                        )
                    np.testing.assert_allclose(
                        actual.mean_scattering_amplitudes,
                        original.mean_scattering_amplitudes,
                        atol=1e-10,
                        rtol=1e-10,
                    )
                    np.testing.assert_allclose(
                        actual.transmission_coefficients,
                        original.transmission_coefficients,
                        atol=1e-10,
                        rtol=1e-10,
                    )

    def test_continuation_bridges_failed_steps_and_bounds_recovery(self) -> None:
        compound = PoissonCompoundEnsemble(
            ensemble=Poisson(num_majoranas=6), num_free_complex_fermions=1
        )
        solver = _ClosureSolver(
            ApertureAlgebra(compound),
            ReferenceTransform(compound.ensemble),
            compound.ensemble.spectral_radius,
            "test-model",
            "E/R",
        )
        initial = np.array([1 - 1j])
        bridge = np.array([2 - 1j])
        final = np.array([3 - 1j])
        with patch.object(
            solver,
            "solve",
            side_effect=[RuntimeError("step failed"), (bridge, 0.0), (final, 0.0)],
        ) as solve:
            result, error = solver.continue_solve(0.2, 0.01, 32, initial, 0.25)
        self.assertIs(result, final)
        self.assertEqual(error, 0.0)
        self.assertEqual(
            [call.args[1] for call in solve.call_args_list], [0.01, 0.05, 0.01]
        )
        self.assertIs(solve.call_args_list[1].args[3], initial)
        self.assertIs(solve.call_args_list[2].args[3], bridge)
        np.testing.assert_array_equal(initial, [1 - 1j])
        for previous, subdivisions in ((0.01, 0), (0.25, 10)):
            with (
                patch.object(solver, "solve", side_effect=RuntimeError("stop")) as solve,
                self.assertRaisesRegex(RuntimeError, "stop"),
            ):
                _ = solver.continue_solve(0.2, 0.01, 32, initial, previous, subdivisions)
            solve.assert_called_once()

    def test_energy_seed_selection_and_original_initialization_fallback(self) -> None:
        initial, seed = np.array([2 + 0j]), np.array([1 + 0j])
        for failure in ("Newton iteration failed", "Non-retarded closure"):
            attempts = []

            def solve(guess, attempts=attempts, failure=failure):
                attempts.append(guess.copy())
                if len(attempts) == 1:
                    guess.fill(99)
                    raise RuntimeError(failure)
                return guess.copy(), 0.0

            result, _ = _solve_from_energy_seed(lambda x: x, initial, seed, solve)
            np.testing.assert_array_equal(attempts, [seed, initial])
            np.testing.assert_array_equal(seed, [1])
            np.testing.assert_array_equal(result, initial)
        for candidate in (None, np.array([3 + 0j]), np.array([np.nan + 0j])):
            with self.subTest(seed=candidate):
                attempts = []

                def original_only(guess, attempts=attempts):
                    attempts.append(guess.copy())
                    return guess.copy(), 0.0

                _solve_from_energy_seed(lambda x: x, initial, candidate, original_only)
                np.testing.assert_array_equal(attempts, [initial])

        def fail(_guess):
            raise RuntimeError("original failed")

        with self.assertRaisesRegex(RuntimeError, "original failed"):
            _solve_from_energy_seed(
                lambda x: x,
                initial,
                seed,
                fail,
            )

    def test_seeded_prepared_solver_matches_original_paths(self) -> None:
        for ensemble in (
            GOE(num_majoranas=8),
            GOE(num_majoranas=8, dtype="complex64"),
            SYK(num_majoranas=8, q=4, is_even_parity=False),
            SYK(num_majoranas=8, q=4, is_even_parity=False, dtype="complex64"),
        ):
            for strength in (0.01, 10.0):
                compound = (
                    SYKCompoundEnsemble(
                        ensemble=ensemble,
                        num_free_complex_fermions=1,
                        couplings=strength * math.sqrt(ensemble.spectral_radius),
                    )
                    if isinstance(ensemble, SYK)
                    else CompoundEnsemble(
                        num_free_complex_fermions=1,
                        ensemble=ensemble,
                        couplings=strength * np.array([0.0, 0.5, 1.0, 2.0]),
                    )
                )
                energies = ensemble.spectral_radius * np.array(
                    [-1.2, -0.4, 0.0, 0.4, 0.99, 1.0, 1.2]
                )
                optimized = self_consistent_transmission(
                    energies=energies, compound=compound
                )
                with (
                    patch(
                        "rmtpy.simulations.transmission_coefficients.transmission_closure.ENERGY_SEED_CACHE_BYTES",
                        0,
                    ),
                    patch(
                        "rmtpy.simulations.transmission_coefficients.transmission_covariance.MAX_PREPARED_UNKNOWNS",
                        0,
                    ),
                ):
                    control = self_consistent_transmission(
                        energies=energies, compound=compound
                    )
                np.testing.assert_allclose(
                    optimized.transmission_coefficients,
                    control.transmission_coefficients,
                    atol=1e-8,
                    rtol=1e-6,
                )
                np.testing.assert_allclose(
                    optimized.mean_scattering_amplitudes,
                    control.mean_scattering_amplitudes,
                    atol=1e-8,
                    rtol=1e-6,
                )
                self.assertTrue(np.all(optimized.diagnostics[:, 0] < 1e-9))
                self.assertTrue(np.all(optimized.diagnostics[:, 1] <= 1e-9))

    def test_strong_unequal_fully_open_small_system(self) -> None:
        compound = CompoundEnsemble(
            num_free_complex_fermions=1,
            ensemble=GOE(num_majoranas=4),
            couplings=np.array([7.5, 12.5]),
        )
        result = self_consistent_transmission(
            energies=4 * np.array([0.0, 0.84, 1.128, 1.2]), compound=compound
        )
        self.assertTrue(
            np.all(
                (result.transmission_coefficients >= 0)
                & (result.transmission_coefficients < 1)
            )
        )
        self.assertTrue(np.all(result.transmission_coefficients[:, 2:] > 0))
        self.assertTrue(np.all(result.transmission_coefficients[:, :2] > 0))
        self.assertTrue(np.all(result.diagnostics[:, 0] < 1e-9))

    def test_all_families_weak_and_strong_including_uniform_endpoints(self) -> None:
        ensembles = [cls(num_majoranas=8) for cls in (GOE, GUE, GSE, BdGC, BdGD)]
        ensembles += [
            Poisson(num_majoranas=8, eigvec_ensemble_flag=flag)
            for flag in ("GOE", "GUE", "GSE")
        ]
        for ensemble in ensembles:
            for strength in (0.01, 2.0):
                compound_cls = (
                    PoissonCompoundEnsemble
                    if isinstance(ensemble, Poisson)
                    else CompoundEnsemble
                )
                compound = compound_cls(
                    num_free_complex_fermions=1,
                    ensemble=ensemble,
                    symmetry_preserving_contacts=False,
                    couplings=math.sqrt(ensemble.spectral_radius)
                    * strength
                    * np.array([0.0, 0.5, 1.0, 2.0]),
                )
                prediction = self_consistent_transmission(
                    energies=ensemble.spectral_radius * np.array([0.0, 0.99, 1.0, 1.2]),
                    compound=compound,
                )
                self.assertTrue(np.all(np.isfinite(prediction.transmission_coefficients)))
                self.assertTrue(
                    np.all(
                        (prediction.transmission_coefficients >= 0)
                        & (prediction.transmission_coefficients <= 1)
                    )
                )
        with (
            patch(
                "rmtpy.simulations.transmission_coefficients.transmission_closure.newton_krylov",
                side_effect=ValueError("deliberate failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "E=.*backend=.*iterations="),
        ):
            _ = self_consistent_transmission(
                energies=np.array([0.0, 1.0]),
                compound=PoissonCompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=Poisson(num_majoranas=6),
                ),
            )

    def test_reference_transforms_against_independent_weight_integrals(self) -> None:
        for ensemble in (
            GOE(num_majoranas=8),
            Poisson(num_majoranas=8),
            SYK(num_majoranas=10, q=2),
            SYK(num_majoranas=12, q=4),
            SYK(num_majoranas=22, q=4),
            SYK(num_majoranas=32, q=2),
        ):
            transform = ReferenceTransform(ensemble)
            radius = ensemble.spectral_radius
            for z in (0.31 + 0.17j, 1.3 + 0.1j, -0.6 + 0.4j):

                def integrand(
                    x: float,
                    ensemble: ManyBodyEnsemble = ensemble,
                    radius: float = radius,
                    z: complex = z,
                ) -> complex:
                    weight = (
                        float(
                            cast(
                                np.floating,
                                ensemble.spectral_density.weight_pdf(
                                    np.array([radius * x])
                                )[0],
                            )
                        )
                        * radius
                    )
                    return weight / (z - x)

                value = (
                    quad(lambda x: integrand(x).real, -1, 1, epsabs=2e-10)[0]
                    + 1j * quad(lambda x: integrand(x).imag, -1, 1, epsabs=2e-10)[0]
                )
                np.testing.assert_allclose(transform(z), value, atol=2e-9)
                g = transform(z)
                variance = (
                    (ensemble.std_dev / radius) ** 2
                    * math.comb(ensemble.num_majoranas, ensemble.q)
                    if isinstance(ensemble, SYK)
                    else (
                        1 / 3
                        if isinstance(ensemble, Poisson)
                        else (1 + 1 / ensemble.dimension) / 4
                    )
                )
                # Closed M=g I solves both equations, even if generator variance differs.
                correction = transform.self_energy(z, transform.depth) - variance * g
                np.testing.assert_allclose(
                    1 / (z - correction - variance * g), g, atol=2e-13
                )

    def test_all_channels_zero_channels_symmetry_diagnostics_and_rng(self) -> None:
        ensemble = GUE(num_majoranas=8, seed=71891)
        compound = CompoundEnsemble(
            num_free_complex_fermions=1,
            ensemble=ensemble,
            couplings=np.array([0.0, 0.6, 1.2, 1.8]),
        )
        energies = ensemble.spectral_radius * np.array([-1.2, -0.6, 0.0, 0.6, 1.2])
        state = copy.deepcopy(ensemble.sequence)
        result = self_consistent_transmission(energies=energies, compound=compound)
        selected = self_consistent_transmission(
            energies=energies, compound=compound, channel_indices=(2,)
        )
        np.testing.assert_array_equal(result.transmission_coefficients[0], 0)
        np.testing.assert_array_equal(result.mean_scattering_amplitudes[0], 1)
        np.testing.assert_allclose(
            result.transmission_coefficients,
            result.transmission_coefficients[:, ::-1],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            result.mean_scattering_amplitudes,
            result.mean_scattering_amplitudes[:, ::-1].conj(),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            selected.transmission_coefficients[0],
            result.transmission_coefficients[2],
            atol=1e-10,
        )
        self.assertTrue(np.all(result.diagnostics[:, 0] < 1e-9))
        self.assertTrue(np.all(result.diagnostics[:, 1] <= 1e-9))
        self.assertEqual(state, ensemble.sequence)
        closed = CompoundEnsemble(
            num_free_complex_fermions=1, ensemble=ensemble, couplings=np.zeros(4)
        )
        with patch(
            "rmtpy.simulations.transmission_coefficients.transmission_closure.newton_krylov",
            side_effect=AssertionError,
        ):
            np.testing.assert_array_equal(
                self_consistent_transmission(
                    energies=energies, compound=closed
                ).transmission_coefficients,
                0,
            )

    def test_closure_large_energy_tail(self) -> None:
        for ensemble in (
            Poisson(num_majoranas=10, eigvec_ensemble_flag="GUE"),
            Poisson(num_majoranas=10, eigvec_ensemble_flag="GOE"),
            SYK(num_majoranas=10, q=4),
        ):
            compound = (
                SYKCompoundEnsemble(ensemble=ensemble, num_free_complex_fermions=2)
                if isinstance(ensemble, SYK)
                else PoissonCompoundEnsemble(
                    num_free_complex_fermions=1, ensemble=ensemble
                )
            )
            algebra = ApertureAlgebra(compound, reduce_sectors=False)
            # In units R=1, T leading coefficient =2 V^dag C[aperture] V,
            # plus the explicitly retained reference-moment correction.
            exact = 2 * algebra.contraction(algebra.covariance(algebra.aperture)).real
            delta = ReferenceTransform(ensemble).second_moment - algebra.variance
            coefficient = (
                exact
                + 2
                * delta
                * algebra.trace(algebra.aperture).real
                * algebra.contraction(algebra.identity).real
            )
            pred = self_consistent_transmission(
                energies=ensemble.spectral_radius * np.array([12.0, 24.0]),
                compound=compound,
            )
            np.testing.assert_allclose(
                pred.transmission_coefficients[:, 1] * 24**4,
                coefficient,
                atol=2e-4,
                rtol=0.014,
            )
            self.assertTrue(np.all(pred.transmission_coefficients > 0))


class SymplecticPoissonTests(unittest.TestCase):
    def test_basis_structure_seed_moments_and_paths(self) -> None:
        ensemble = Poisson(num_majoranas=8, eigvec_ensemble_flag="GSE", seed=19499)
        clone = Poisson(num_majoranas=8, eigvec_ensemble_flag="GSE", seed=19499)
        d, h = ensemble.dimension, ensemble.dimension // 2
        j = np.block([[np.zeros((h, h)), np.eye(h)], [-np.eye(h), np.zeros((h, h))]])
        for dtype in ("complex128", "complex64"):
            test = Poisson(
                num_majoranas=8, eigvec_ensemble_flag="GSE", seed=19499, dtype=dtype
            )
            levels, q = next(test.eigsys_stream((1,)))
            np.testing.assert_allclose(q.conj().T @ q, np.eye(d), atol=2e-6)
            np.testing.assert_array_equal(levels[::2], levels[1::2])
            for pair in range(h):
                vectors = q[:, 2 * pair : 2 * pair + 2]
                projector = vectors @ vectors.conj().T
                np.testing.assert_allclose(
                    projector, j @ projector.conj() @ j.T, atol=2e-6
                )
        np.testing.assert_array_equal(
            next(ensemble.eigsys_stream((1,)))[1],
            next(clone.eigsys_stream((1,)))[1],
        )
        moment = np.zeros((d, d))
        for _, q in ensemble.eigsys_stream(range(1, 3001)):
            a = (np.abs(q) ** 2).reshape(d, h, 2).sum(axis=2)
            moment += a @ a.T / 3000
        np.testing.assert_allclose(
            moment,
            (2 * np.ones((d, d)) + np.eye(d) + np.roll(np.eye(d), h, axis=1)) / (d + 1),
            atol=0.012,
        )

        def new() -> Poisson:
            return Poisson(num_majoranas=8, eigvec_ensemble_flag="GSE", seed=8392)

        levels, q = next(new().eigsys_stream((1,)))
        expected = (q * levels) @ q.conj().T
        np.testing.assert_allclose(new().generate_matrix(index=1), expected, atol=1e-13)
        np.testing.assert_allclose(next(new().matrix_stream((1,))), expected, atol=1e-13)
        first = PoissonCompoundEnsemble(num_free_complex_fermions=1, ensemble=new())
        second = PoissonCompoundEnsemble(num_free_complex_fermions=1, ensemble=new())
        np.testing.assert_array_equal(
            first.generate_effective_hamiltonian(index=1),
            next(second.effective_hamiltonian_stream((1,))),
        )

    def test_poisson_covariance_all_basis_flags_by_sampling(self) -> None:
        for flag in ("GOE", "GUE", "GSE"):
            ensemble = Poisson(num_majoranas=6, eigvec_ensemble_flag=flag, seed=81991)
            algebra = ApertureAlgebra(
                PoissonCompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=ensemble,
                    symmetry_preserving_contacts=False,
                )
            )
            x = np.array([0.1, 0.4, -0.3, 0.8])
            sampled = np.zeros(4)
            for h in ensemble.matrix_stream(range(1, 5001)):
                sampled += (np.abs(h / ensemble.spectral_radius) ** 2) @ x / 5000
            closure = algebra.covariance(x.astype(complex)[:, None, None])[:, 0, 0]
            if flag == "GSE":
                exact = (x.sum() + 2 * x - np.roll(x, 2)) / (3 * 5)
                np.testing.assert_allclose(sampled, exact, atol=0.009)
                # The documented complex-basis closure omits the partner term.
                np.testing.assert_allclose(closure, (x.sum() + x) / (3 * 5), atol=1e-15)
            else:
                np.testing.assert_allclose(sampled, closure, atol=0.009)


if __name__ == "__main__":
    _ = unittest.main()
