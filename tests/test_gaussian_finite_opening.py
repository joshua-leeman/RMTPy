"""Finite-opening Gaussian predictions, grouping and exact moment diagnostics."""

import copy
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, BdGC, BdGD
from rmtpy.simulations.transmission_coefficients import predict_transmission
from rmtpy.simulations.transmission_coefficients.gaussian_transmission import (
    GaussianAperture,
)
from rmtpy.simulations.transmission_coefficients.transmission_covariance import (
    ApertureAlgebra,
)


class GaussianFiniteOpeningTests(unittest.TestCase):
    def test_grouped_covariance_matches_full_generator_covariance(self):
        rng = np.random.default_rng(731)
        for family, channels in product((GOE, GUE, GSE, BdGC, BdGD), (1, 6, 12, 16)):
            e = family(num_majoranas=10)
            strengths = rng.choice([0.0, 0.3, 0.8, 1.4], size=channels)
            c = CompoundEnsemble(
                ensemble=e,
                num_open_channels=channels,
                couplings=strengths,
                symmetry_preserving_contacts=False,
            )
            grouped, full = GaussianAperture(c), ApertureAlgebra(c, reduce_sectors=False)
            aperture = np.zeros(e.dimension)
            aperture[:channels] = strengths**2 / (2 * e.spectral_radius)
            partner = (
                np.roll(aperture, e.dimension // 2)
                if family in (GSE, BdGC)
                else np.zeros_like(aperture)
            )
            keys = list(zip(aperture, partner, strict=True))
            unique = sorted(set(keys))
            labels = np.array([unique.index(key) for key in keys])
            m = rng.normal(size=len(unique)) - 1j * (1 + rng.random(len(unique)))
            np.testing.assert_allclose(
                grouped.covariance(m)[labels],
                full.covariance(m[labels, None, None])[:, 0, 0],
                atol=1e-15,
            )
            np.testing.assert_allclose(
                grouped.trace(m), full.trace(m[labels, None, None]), atol=1e-15
            )
            np.testing.assert_allclose(
                grouped.contraction(m),
                full.contraction(m[labels, None, None]),
                atol=1e-15,
            )

    def test_predictions_match_full_diagonal_in_both_precisions(self):
        for family, dtype, channels in product(
            (GOE, GUE, GSE, BdGC, BdGD), ("complex64", "complex128"), (3, 12)
        ):
            with self.subTest(family=family.__name__, dtype=dtype, channels=channels):
                e = family(num_majoranas=10, dtype=dtype, seed=41)
                strengths = np.resize([0.0, 0.15, 0.7, 1.3], channels)
                c = CompoundEnsemble(
                    ensemble=e,
                    num_open_channels=channels,
                    couplings=strengths,
                    symmetry_preserving_contacts=False,
                )
                energies = e.spectral_radius * np.array(
                    [-2.0, -1.0, -0.8, 0.0, 0.8, 1.0, 1.05, 1.2, 2.0, 64.0]
                )
                state = copy.deepcopy(e.rng_state)
                a = predict_transmission(compound=c, energies=energies)
                b = predict_transmission(
                    compound=c, energies=energies, reduce_sectors=False
                )
                np.testing.assert_allclose(
                    a.mean_scattering_amplitudes,
                    b.mean_scattering_amplitudes,
                    atol=1e-8,
                    rtol=1e-6,
                )
                np.testing.assert_allclose(
                    a.transmission_coefficients,
                    b.transmission_coefficients,
                    atol=1e-8,
                    rtol=1e-6,
                )
                np.testing.assert_allclose(
                    a.transmission_coefficients,
                    1 - abs(a.mean_scattering_amplitudes) ** 2,
                    atol=2e-10,
                )
                self.assertTrue(
                    np.all(
                        (a.transmission_coefficients >= 0)
                        & (a.transmission_coefficients <= 1)
                    )
                )
                self.assertTrue(np.all(a.diagnostics[:, 0] < 1e-9))
                np.testing.assert_array_equal(a.diagnostics[:, 1], 0)
                self.assertEqual(state, e.rng_state)

    def test_uniform_large_setup_has_only_two_or_three_unknowns(self):
        for family, nm in product((GOE, GUE, GSE, BdGC, BdGD), (24, 26, 28)):
            c = CompoundEnsemble(ensemble=family(num_majoranas=nm), num_open_channels=2)
            with patch(
                "rmtpy.simulations.transmission_coefficients.transmission_covariance.ApertureAlgebra",
                side_effect=AssertionError("full setup"),
            ):
                a = GaussianAperture(c)
                self.assertEqual(a.identity.size, 3 if family is BdGC else 2)
                result = predict_transmission(
                    compound=c, energies=np.array([1.2 * c.ensemble.spectral_radius])
                )
                self.assertTrue(np.all(result.transmission_coefficients > 0))

    def test_exact_leading_tail_coefficient_and_vanishing_case(self):
        for family, channels in product((GOE, GUE, GSE, BdGC, BdGD), (1, 2)):
            e = family(num_majoranas=10)
            c = CompoundEnsemble(
                ensemble=e, num_open_channels=channels, symmetry_preserving_contacts=False
            )
            full = ApertureAlgebra(c, reduce_sectors=False)
            expected = 2 * full.contraction(full.covariance(full.aperture)).real
            x = np.array([128.0, 256.0])
            result = predict_transmission(compound=c, energies=e.spectral_radius * x)
            scaled = result.transmission_coefficients * x**4
            extrapolated = (4 * scaled[:, 1] - scaled[:, 0]) / 3
            np.testing.assert_allclose(extrapolated, expected, rtol=2e-6, atol=2e-10)
            if family is BdGD and channels == 1:
                self.assertEqual(expected[0], 0.0)
                self.assertGreater(result.transmission_coefficients[0, 0], 0.0)

    def test_edges_are_continuous_and_optical_is_an_explicit_comparison(self):
        for family in (GOE, GUE, GSE, BdGC, BdGD):
            e = family(num_majoranas=10)
            c = CompoundEnsemble(ensemble=e, num_open_channels=2)
            x = np.array([-0.000001, 0.0, 0.000001]) + 1
            a = predict_transmission(compound=c, energies=e.spectral_radius * x)
            optical = predict_transmission(
                compound=c,
                energies=e.spectral_radius * x,
                reference_model="semicircle-optical",
            )
            self.assertTrue(np.all(a.transmission_coefficients > 0))
            self.assertLess(np.max(np.ptp(a.transmission_coefficients, axis=1)), 1e-4)
            np.testing.assert_array_equal(optical.transmission_coefficients[:, 1:], 0)
            self.assertEqual(a.backend, "gaussian-finite-opening")
            zero = CompoundEnsemble(ensemble=e, num_open_channels=2, couplings=[0.0, 0.0])
            empty = predict_transmission(
                compound=zero, energies=np.array([0.0, 2 * e.spectral_radius])
            )
            np.testing.assert_array_equal(empty.transmission_coefficients, 0)
            np.testing.assert_array_equal(empty.mean_scattering_amplitudes, 1)

    def test_extreme_coupling_sweeps_and_bounded_continuation(self):
        e = GUE(num_majoranas=8)
        for factor in (0.01, 100.0):
            c = CompoundEnsemble(
                ensemble=e,
                num_open_channels=4,
                couplings=factor * np.array([0.4, 0.8, 1.1, 1.5]),
            )
            energies = e.spectral_radius * np.array([0.0, 0.8, 1.0, 1.2])
            ordinary = predict_transmission(compound=c, energies=energies)
            with patch(
                "rmtpy.simulations.transmission_coefficients.transmission_solver.ENERGY_SEED_CACHE_BYTES",
                0,
            ):
                uncached = predict_transmission(compound=c, energies=energies)
            np.testing.assert_allclose(
                ordinary.transmission_coefficients,
                uncached.transmission_coefficients,
                atol=1e-8,
                rtol=1e-6,
            )

    def test_zero_regulator_resolves_weak_off_band_tails(self):
        e = GUE(num_majoranas=10)
        c = CompoundEnsemble(
            ensemble=e, num_open_channels=2, couplings=1e-12 * np.sqrt(e.spectral_radius)
        )
        x = np.array([128.0, 256.0])
        result = predict_transmission(compound=c, energies=e.spectral_radius * x)
        coefficient = (1e-24) ** 2 * 2 / (4 * e.dimension)
        np.testing.assert_allclose(
            result.transmission_coefficients * x**4, coefficient, rtol=2e-4, atol=0
        )


if __name__ == "__main__":
    unittest.main()
