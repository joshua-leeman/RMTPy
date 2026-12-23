"""Independent controls for the scientific conventions documented in the README."""

import copy
import math
import tempfile
import unittest
from itertools import product
from unittest.mock import patch

import attrs
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment

from rmtpy import api
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble
from rmtpy.conversion import RMT_CONVERTER
from rmtpy.ensembles import GOE, GSE, Poisson
from rmtpy.families import resonances
from rmtpy.simulations import (
    ScatteringCorrelationsSimulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.resonance_statistics.width_references import (
    width_reference_parameters,
)
from rmtpy.simulations.transmission_coefficients import predict_transmission
from rmtpy.simulations.transmission_coefficients.transmission_covariance import (
    coupling_matrix,
)
from rmtpy.theory.spectra import gaussian_bulk


def symplectic_form(dimension):
    half = dimension // 2
    return np.block(
        [[np.zeros((half, half)), -np.eye(half)], [np.eye(half), np.zeros((half, half))]]
    )


def paired_coupling(dimension, strengths):
    """Explicit W in the documented physical basis, independent of contact helpers."""
    w = np.zeros((dimension, len(strengths)), dtype=complex)
    for channel, strength in enumerate(strengths):
        w[channel // 2 + (channel % 2) * (dimension // 2), channel] = strength
    return w


def gse_compound(nm, dtype, poisson, count, **kwargs):
    arguments = dict(
        num_majoranas=nm, dtype=dtype, seed=871, max_spectral_polynomial_degree=0
    )
    e = Poisson(**arguments, eigvec_ensemble_flag="GSE") if poisson else GSE(**arguments)
    cls = PoissonCompoundEnsemble if poisson else CompoundEnsemble
    return cls(ensemble=e, num_open_channels=count, **kwargs)


class FixedBasisGSEContactsTests(unittest.TestCase):
    def test_actual_opening_scattering_and_poles_match_dense_controls(self):
        for nm, dtype, poisson in product(
            (4, 8, 12), ("complex64", "complex128"), (False, True)
        ):
            dimension = 2 ** (nm // 2 - 1)
            for count in sorted({2, dimension}):
                with self.subTest(nm=nm, dtype=dtype, poisson=poisson, count=count):
                    strengths = np.repeat(np.linspace(0.4, 1.1, count // 2), 2)
                    c = gse_compound(nm, dtype, poisson, count, couplings=strengths)
                    state = copy.deepcopy(c.ensemble.sequence)
                    w = paired_coupling(dimension, strengths)
                    np.testing.assert_array_equal(coupling_matrix(c).toarray(), w)
                    self.assertEqual(state, c.ensemble.sequence)
                    np.testing.assert_allclose(
                        w.conj().T @ w, np.diag(strengths**2), atol=1e-14
                    )
                    self.assertTrue(c.opening_preserves_antiunitary())
                    control = copy.deepcopy(c)
                    levels, vectors = next(control.ensemble.eigsys_stream((1,)))
                    h = (vectors * levels) @ vectors.conj().T
                    j = symplectic_form(dimension)
                    a = w @ w.conj().T
                    tolerance = 4e-5 if dtype == "complex64" else 1e-10
                    np.testing.assert_allclose(
                        a, j @ a.conj() @ j.conj().T, atol=tolerance
                    )
                    effective = h - 0.5j * a
                    np.testing.assert_allclose(
                        effective, j @ effective.T @ j.conj().T, atol=tolerance
                    )
                    expected_poles = np.linalg.eigvals(effective)
                    plan = api.plan(
                        c.ensemble,
                        "resonances",
                        sequence=state,
                        measurements=dict(
                            fields=("poles",),
                            coordinate="raw",
                            contacts=c,
                            multipliers=(1.0,),
                        ),
                    )
                    row = resonances.measure(
                        api.draw(state, index=1, frame=poisson), plan=plan
                    )
                    self.assertTrue(row.valid)
                    actual = resonances.opening(row, 0)
                    self.assertEqual(actual.multiplicity, 2)
                    actual_poles = actual.poles
                    rows, columns = linear_sum_assignment(
                        abs(actual_poles[:, None] - expected_poles[None, :])
                    )
                    np.testing.assert_allclose(
                        actual_poles[rows],
                        expected_poles[columns],
                        atol=3 * tolerance,
                        rtol=tolerance,
                    )
                    distances = abs(actual_poles[:, None] - actual_poles[None, :])
                    np.fill_diagonal(distances, np.inf)
                    self.assertLess(float(distances.min(axis=1).max()), 5 * tolerance)
                    np.testing.assert_allclose(
                        -2 * actual_poles.imag.sum(),
                        np.sum(strengths**2),
                        atol=10 * tolerance,
                        rtol=tolerance,
                    )
                    energy = 0.123
                    resolvent = np.linalg.inv(energy * np.eye(dimension) - effective)
                    s = np.eye(count) - 1j * w.conj().T @ resolvent @ w
                    q = w.conj().T @ resolvent.conj().T @ resolvent @ w
                    sampled_s, _ = next(
                        copy.deepcopy(c).scattering_matrix_stream(
                            (1,), energies=np.array([energy])
                        )
                    )
                    sampled_q, _ = next(
                        copy.deepcopy(c).wigner_smith_matrix_stream(
                            (1,), energies=np.array([energy])
                        )
                    )
                    np.testing.assert_allclose(
                        sampled_s[0], s, atol=10 * tolerance, rtol=tolerance
                    )
                    np.testing.assert_allclose(
                        sampled_q[0], q, atol=30 * tolerance, rtol=tolerance
                    )
                    jc = np.kron(np.eye(count // 2), np.array([[0.0, -1.0], [1.0, 0.0]]))
                    np.testing.assert_allclose(
                        s, jc @ s.T @ jc.conj().T, atol=10 * tolerance
                    )
                    np.testing.assert_allclose(
                        s.conj().T @ s, np.eye(count), atol=10 * tolerance
                    )

    def test_pair_validation_opt_out_actual_eligibility_and_provenance(self):
        for poisson in (False, True):
            for count, strengths in ((1, [1.0]), (2, [1.0, 0.9]), (2, [0.0, 1.0])):
                with self.subTest(poisson=poisson, count=count, strengths=strengths):
                    with self.assertRaisesRegex(ValueError, "Kramers"):
                        gse_compound(8, "complex128", poisson, count, couplings=strengths)
                    explicit = gse_compound(
                        8,
                        "complex128",
                        poisson,
                        count,
                        couplings=strengths,
                        symmetry_preserving_contacts=False,
                    )
                    self.assertEqual(explicit.channel_model, "basis-state")
            paired = gse_compound(
                8, "complex128", poisson, 4, couplings=[0.0, 0.0, 0.7, 0.7]
            )
            self.assertTrue(paired.opening_preserves_antiunitary())
            self.assertEqual(width_reference_parameters(paired), (4, 2, None))
            broken = gse_compound(
                8, "complex128", poisson, 2, symmetry_preserving_contacts=False
            )
            self.assertFalse(broken.opening_preserves_antiunitary())
            self.assertIsNotNone(width_reference_parameters(broken)[2])
            invariant_opt_out = gse_compound(
                8, "complex128", poisson, 8, symmetry_preserving_contacts=False
            )
            self.assertTrue(invariant_opt_out.opening_preserves_antiunitary())
            self.assertIsNone(width_reference_parameters(invariant_opt_out)[2])
            self.assertNotEqual(paired.source_path, broken.source_path)
            source = RMT_CONVERTER.unstructure(paired)
            restored = type(paired).create(source)
            np.testing.assert_array_equal(
                coupling_matrix(restored).toarray(), coupling_matrix(paired).toarray()
            )
            for field in ("channel_model", "symmetry_preserving_contacts"):
                incomplete = copy.deepcopy(source)
                del incomplete["parameters"][field]
                with self.assertRaisesRegex(ValueError, field):
                    type(paired).create(incomplete)
            with self.assertRaisesRegex(ValueError, "contradicts"):
                attrs.evolve(paired, channel_model="basis-state")

    def test_reduced_theory_and_saved_delay_run_use_paired_opening(self):
        for dtype, poisson in product(("complex64", "complex128"), (False, True)):
            c = gse_compound(8, dtype, poisson, 4, couplings=[0.4, 0.4, 1.1, 1.1])
            energies = np.array([-0.7, 0.0, 0.7])
            state = copy.deepcopy(c.ensemble.sequence)
            reduced = predict_transmission(compound=c, energies=energies)
            full = predict_transmission(
                compound=c, energies=energies, reduce_sectors=False
            )
            np.testing.assert_allclose(
                reduced.mean_scattering_amplitudes,
                full.mean_scattering_amplitudes,
                atol=1e-8,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                reduced.transmission_coefficients[::2],
                reduced.transmission_coefficients[1::2],
                atol=1e-8,
            )
            self.assertEqual(c.ensemble.sequence, state)
            simulation = TimeDelayStatisticsSimulation(
                compound=c, energies=[0.123], realizs=2, coupling_multipliers=(1.0,)
            )
            simulation.execute()
            with tempfile.TemporaryDirectory() as root:
                directory = simulation.save(root)
                restored = TimeDelayStatisticsSimulation.load(directory)
                self.assertEqual(restored.compound.channel_model, "kramers-paired")
                np.testing.assert_array_equal(
                    restored.results[1.0].raw_buffers.time_delays[0].counts,
                    simulation.results[1.0].raw_buffers.time_delays[0].counts,
                )


def independently_convolved_bulk(time, width, beta, cutoff=10.0):
    """Integrate in the physical time variable, not production's Gaussian variable."""
    g = 2 if beta == 4 else 1
    scale = width / g
    left, right = time - cutoff / scale, time + cutoff / scale
    edges = sorted(
        {left, right}
        | {
            v
            for v in (-4 * math.pi, -2 * math.pi, 0.0, 2 * math.pi, 4 * math.pi)
            if left < v < right
        }
    )

    def integrand(v):
        t = abs(v) / (2 * math.pi)
        if beta == 1:
            k = (
                t * (2 - math.log(1 + 2 * t))
                if t <= 1
                else 2 - t * math.log((2 * t + 1) / (2 * t - 1))
            )
        elif beta == 2:
            k = min(t, 1.0)
        else:
            k = t * (2 - math.log(abs(t - 1))) / 4 if t < 2 else 1.0
        return scale / math.sqrt(math.pi) * math.exp(-((scale * (time - v)) ** 2)) * k

    return sum(
        quad(integrand, a, b, epsabs=2e-12, epsrel=2e-11, limit=300)[0]
        for a, b in zip(edges, edges[1:], strict=False)
    )


class WindowedReferenceControlsTests(unittest.TestCase):
    def test_nonfinite_and_unconverged_quadrature_cannot_return_a_reference(self):
        for result in ((float("nan"), 0.0), (1.0, float("inf")), (1.0, 1e-3)):
            with (
                self.subTest(result=result),
                patch("rmtpy.theory.spectra.quad", return_value=result),
                self.assertRaisesRegex(RuntimeError, "did not converge"),
            ):
                gaussian_bulk(
                    np.array([0.0]),
                    dyson_index=4,
                    dimension=32,
                    width=6.4,
                )

    def test_independent_convolution_singularities_tails_shapes_and_refinement(self):
        times = np.array(
            [
                0.0,
                math.pi,
                2 * math.pi - 0.1,
                2 * math.pi,
                2 * math.pi + 0.1,
                4 * math.pi,
                100.0,
            ]
        )
        for beta, width in product((1, 2, 4), (0.4, 2.0, 6.4, 25.6)):
            with self.subTest(beta=beta, width=width):
                expected = np.array(
                    [independently_convolved_bulk(t, width, beta) for t in times]
                )
                actual = 32 * gaussian_bulk(
                    times, dyson_index=beta, dimension=32, width=width
                )
                np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-9)
                negative = 32 * gaussian_bulk(
                    -times, dyson_index=beta, dimension=32, width=width
                )
                np.testing.assert_array_equal(actual, negative)
                with (
                    patch("rmtpy.theory.spectra.WINDOW_CONVOLUTION_ATOL", 1e-12),
                    patch("rmtpy.theory.spectra.WINDOW_CONVOLUTION_RTOL", 1e-10),
                    patch("rmtpy.theory.spectra.WINDOW_GAUSSIAN_CUTOFF", 14.0),
                ):
                    refined = 32 * gaussian_bulk(
                        times, dyson_index=beta, dimension=32, width=width
                    )
                np.testing.assert_allclose(actual, refined, atol=2e-10, rtol=2e-9)
                self.assertTrue(np.isfinite(actual).all())
        shaped = gaussian_bulk(
            times[:6].reshape(2, 3),
            dyson_index=4,
            dimension=32,
            width=6.4,
        )
        self.assertEqual(shaped.shape, (2, 3))
        for width in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gaussian_bulk(times, dyson_index=4, dimension=32, width=width)
        np.testing.assert_array_equal(
            gaussian_bulk(times, dyson_index=0, dimension=32, width=2.0),
            np.full(times.shape, 1 / 32),
        )

    def test_gue_zero_time_has_the_exact_gaussian_integral(self):
        for width in (0.4, 2.0, 6.4, 25.6):
            step = 1 / (2 * math.pi * width)
            exact = step / math.sqrt(math.pi) * (-math.expm1(-1 / step**2)) + math.erfc(
                1 / step
            )
            actual = gaussian_bulk(
                np.array([0.0]), dyson_index=2, dimension=32, width=width
            )[0]
            self.assertAlmostEqual(32 * actual, exact, delta=1e-11)

    def test_support_validation_does_not_imply_local_stationarity(self):
        import attrs

        e = GOE(seed=123, num_majoranas=4, max_spectral_polynomial_degree=0)
        center_energy = 0.5 * e.spectral_radius
        prototype = ScatteringCorrelationsSimulation(
            compound=CompoundEnsemble(ensemble=e, num_open_channels=2),
            realizs=4,
            correlation_indices=((0, 0, 0, 0),),
            epsilon_over_gamma_w=[0, 1],
            center_energy=center_energy,
            coupling_multipliers=(1.0,),
            compute_theory=False,
        )
        prototype._prepare_sampling()
        endpoint = (
            2
            * (0.99 * e.spectral_radius - center_energy)
            / next(iter(prototype)).weisskopf_width
        )
        self.assertLess(endpoint, 5.5)
        simulation = attrs.evolve(
            prototype,
            epsilon_over_gamma_w=[0, endpoint / 2, endpoint],
            theory_epsilon_over_gamma_w=None,
        )
        simulation._prepare_sampling()
        ratios = e.spectral_density.weight_pdf(
            simulation.energies
        ) / e.spectral_density.weight_pdf(np.array([0.0]))
        self.assertLess(float(ratios.min()), 0.2)
        self.assertLess(float(abs(simulation.energies).max()), e.spectral_radius)
