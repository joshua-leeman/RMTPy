"""Equation (6.9), reduced closures, analytic references and memory boundaries."""

import copy
import math
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from rmtpy.simulations.transmission_coefficients import predict_transmission
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    self_consistent_transmission,
)
from rmtpy.simulations.transmission_coefficients.transmission_closure import (
    solve_transmission_closure,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory import (
    semicircle_weisskopf,
)
from rmtpy.simulations.transmission_coefficients.transmission_covariance import (
    ApertureAlgebra,
    DiagonalAperture,
    prepare_aperture,
)
from rmtpy.simulations.transmission_coefficients.transmission_prediction import (
    MODEL_IDENTIFIER,
)


class GaussianOpticalTests(unittest.TestCase):
    def test_formula_phases_edges_and_no_nonlinear_or_matrix_setup(self):
        for family in (GOE, GUE, GSE, BdGC, BdGD):
            ensemble = family(num_majoranas=10)
            radius = ensemble.spectral_radius
            amplitudes = np.array([0.0, 1e-100, 0.3, 1.0, 4.0, 1e100])
            compound = CompoundEnsemble(
                ensemble=ensemble,
                num_open_channels=6,
                couplings=math.sqrt(radius) * amplitudes,
                symmetry_preserving_contacts=False,
            )
            x = np.array([-4.0, -1.0, -0.99, -0.4, 0.0, 0.4, 0.99, 1.0, 4.0])
            state = copy.deepcopy(ensemble.rng.bit_generator.state)
            with (
                patch(
                    "rmtpy.simulations.transmission_coefficients.transmission_covariance.ApertureAlgebra",
                    side_effect=AssertionError("matrix setup"),
                ),
                patch(
                    "rmtpy.simulations.transmission_coefficients.transmission_closure.newton_krylov",
                    side_effect=AssertionError("nonlinear solve"),
                ),
            ):
                result = predict_transmission(
                    compound=compound,
                    energies=radius * x,
                    reference_model="semicircle-optical",
                )
            root = np.sqrt(np.maximum(0, 1 - x * x))
            with localcontext() as context:
                context.prec = 60
                expected = np.array(
                    [
                        [
                            float(
                                4
                                * k
                                * Decimal(float(r))
                                / (1 + k * k + 2 * k * Decimal(float(r)))
                            )
                            for r in root
                        ]
                        for k in [Decimal(float(v)) ** 2 for v in amplitudes]
                    ]
                )
            np.testing.assert_allclose(
                result.transmission_coefficients, expected, rtol=2e-14, atol=1e-300
            )
            np.testing.assert_allclose(
                1 - np.abs(result.mean_scattering_amplitudes) ** 2, expected, atol=1e-15
            )
            np.testing.assert_allclose(
                result.mean_scattering_amplitudes,
                result.mean_scattering_amplitudes[:, ::-1].conj(),
                atol=1e-15,
            )
            np.testing.assert_array_equal(
                result.transmission_coefficients[:, np.abs(x) >= 1], 0
            )
            self.assertEqual(result.transmission_coefficients[3, 4], 1)
            self.assertTrue(np.isfinite(result.mean_scattering_amplitudes).all())
            self.assertEqual(result.backend, "semicircle-optical")
            self.assertEqual(result.model_identifier, MODEL_IDENTIFIER)
            self.assertEqual(state, ensemble.rng.bit_generator.state)
            np.testing.assert_allclose(
                semicircle_weisskopf(energies=radius * x, compound=compound),
                expected.sum(axis=0) / (2 * np.pi),
            )

    def test_analytic_resonance_normalization_round_trip_at_edges(self):
        compound = CompoundEnsemble(ensemble=GOE(num_majoranas=10), num_open_channels=3)
        radius = compound.ensemble.spectral_radius
        reference = WeisskopfReference.compute(compound)
        self.assertEqual(reference.normalization_method, "pchip")
        self.assertGreater(reference.theory_refinement_rounds, 0)
        self.assertGreater(len(reference.theory_energies), 401)
        x = np.array(
            [-1.01, -1.0, np.nextafter(-1.0, 0), 0.0, np.nextafter(1.0, 0), 1.0, 1.01]
        )
        values = reference.evaluate(radius * x, compound=compound)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.all(values > 0))
        with tempfile.TemporaryDirectory() as directory:
            reference.save(directory=directory)
            loaded = WeisskopfReference.load(Path(directory) / reference.to_path)
            with patch(
                "rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory.predict_transmission",
                side_effect=AssertionError("unexpected solve"),
            ):
                np.testing.assert_array_equal(
                    loaded.evaluate(radius * x, compound=compound), values
                )
            self.assertEqual(loaded.normalization_digest, reference.normalization_digest)


class ReducedClosureTests(unittest.TestCase):
    def test_sector_setup_never_constructs_fock_operators(self):
        for nm in (14, 22, 24, 26, 28, 30):
            compound = SYKCompoundEnsemble(
                ensemble=SYK(num_majoranas=nm, q=4),
                num_free_complex_fermions=2,
                symmetry_preserving_contacts=False,
            )
            with patch.object(
                SYK,
                "majorana_fermion_basis",
                new=property(
                    lambda _: (_ for _ in ()).throw(AssertionError("Fock setup"))
                ),
            ):
                algebra = prepare_aperture(compound)
                assert isinstance(algebra, DiagonalAperture)
                kernel = algebra.kernel
                assert kernel is not None
                self.assertEqual(algebra.identity.size, (nm // 2) // 2 + 1)
                np.testing.assert_allclose(
                    kernel.sum(axis=1), algebra.variance, atol=1e-15
                )
                np.testing.assert_allclose(
                    algebra.weights[:, None] * kernel,
                    algebra.weights[None, :] * kernel.T,
                    atol=1e-15,
                )
                result = predict_transmission(compound=compound, energies=np.array([0.0]))
                self.assertTrue(np.isfinite(result.transmission_coefficients).all())

    def test_diagonal_opening_and_equation_6_9_match_explicit_projections(self):
        for q, even in ((2, True), (4, True), (6, False), (8, True)):
            e = SYK(num_majoranas=10, q=q, is_even_parity=even)
            c = SYKCompoundEnsemble(
                ensemble=e, num_open_channels=4, couplings=[0.0, 0.3, 0.8, 1.7]
            )
            a = prepare_aperture(c)
            direct = ApertureAlgebra(c, reduce_sectors=False)
            self.assertEqual(a.backend, "fock-diagonal")
            np.testing.assert_allclose(a.aperture, direct.aperture[:, 0, 0], atol=1e-15)
            m = np.linspace(0.1, 0.8, e.dimension) - 1j * np.linspace(
                0.2, 1.0, e.dimension
            )
            np.testing.assert_allclose(
                a.covariance(m), direct.covariance(m[:, None, None])[:, 0, 0], atol=1e-15
            )
            v = direct.v.toarray()
            projected = v.conj().T @ np.diag(m) @ v
            np.testing.assert_allclose(projected, np.diag(a.contraction(m)), atol=1e-15)
            b = a.contraction(m)
            np.testing.assert_allclose(
                1 - np.abs(1 - 1j * b) ** 2, -2 * b.imag - np.abs(b) ** 2, atol=1e-15
            )
            energies = e.spectral_radius * np.array([0.0, 0.63, 1.2])
            optimized = predict_transmission(compound=c, energies=energies)
            general = solve_transmission_closure(
                compound=c, energies=energies, reduce_sectors=False
            )
            np.testing.assert_allclose(
                optimized.mean_scattering_amplitudes,
                general.mean_scattering_amplitudes,
                atol=1e-8,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                optimized.transmission_coefficients,
                general.transmission_coefficients,
                atol=1e-8,
                rtol=1e-6,
            )

    def test_poisson_grouping_preserves_finite_dimension_covariance_and_tails(self):
        for frame in ("GOE", "GUE", "GSE"):
            e = Poisson(num_majoranas=10, eigvec_ensemble_flag=frame)
            c = PoissonCompoundEnsemble(
                ensemble=e,
                num_open_channels=6,
                couplings=[0.0, 0.3, 0.3, 1.0, 1.0, 2.0],
                symmetry_preserving_contacts=False,
            )
            a = prepare_aperture(c)
            self.assertEqual(a.identity.size, 4)
            strengths = np.zeros(e.dimension)
            strengths[:6] = c.couplings**2 / (2 * e.spectral_radius)
            _, labels = np.unique(strengths, return_inverse=True)
            m = np.arange(4) + 0.3 - 1j * (np.arange(4) + 1)
            direct = ApertureAlgebra(c, reduce_sectors=False)
            np.testing.assert_allclose(
                a.covariance(m)[labels],
                direct.covariance(m[labels, None, None])[:, 0, 0],
                atol=1e-15,
            )
            energies = e.spectral_radius * np.array([-1.2, 0.0, 0.8, 1.2])
            result = predict_transmission(compound=c, energies=energies)
            general = solve_transmission_closure(
                compound=c, energies=energies, reduce_sectors=False
            )
            np.testing.assert_allclose(
                result.transmission_coefficients,
                general.transmission_coefficients,
                atol=1e-8,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                result.mean_scattering_amplitudes,
                general.mean_scattering_amplitudes,
                atol=1e-8,
                rtol=1e-6,
            )
            self.assertTrue(np.all(result.transmission_coefficients[1:, -1] > 0))
            selected = self_consistent_transmission(
                compound=c, energies=energies, channel_indices=(5, 2)
            )
            np.testing.assert_allclose(
                selected.transmission_coefficients,
                result.transmission_coefficients[[5, 2]],
                atol=1e-8,
            )

    def test_complete_prefix_sectors_and_unequal_fully_open_poisson(self):
        e = SYK(num_majoranas=10, q=4)
        for strengths, backend in (
            ([0.3] + [0.7] * 10, "fermion-number"),
            ([0.3] + [0.7] * 9, "fock-diagonal"),
        ):
            c = SYKCompoundEnsemble(
                ensemble=e, num_open_channels=len(strengths), couplings=strengths
            )
            self.assertEqual(prepare_aperture(c).backend, backend)
            energies = e.spectral_radius * np.array([0.0, 0.7])
            reduced = predict_transmission(compound=c, energies=energies)
            general = solve_transmission_closure(
                compound=c, energies=energies, reduce_sectors=False
            )
            np.testing.assert_allclose(
                reduced.mean_scattering_amplitudes,
                general.mean_scattering_amplitudes,
                atol=1e-8,
                rtol=1e-6,
            )
        e = Poisson(num_majoranas=4)
        c = PoissonCompoundEnsemble(ensemble=e, num_open_channels=2, couplings=[0.3, 1.2])
        a = prepare_aperture(c)
        self.assertEqual(a.identity.size, 2)
        self.assertAlmostEqual(float(a.weights.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
