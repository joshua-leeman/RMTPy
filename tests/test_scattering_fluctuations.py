import itertools
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
from scipy.integrate import quad

from rmtpy import solves
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GSE, BdGC, BdGD
from rmtpy.scattering import VWZ, EricsonCorrelation, GUECorrelation
from rmtpy.simulations.base_data import Data
from tests.scattering_support import (
    build_scattering_simulation,
    mock_references,
    sample_data,
)
from tests.test_scattering_estimator_bias import direct_gaussian_contraction


def explicit_values(samples, *, plugin=False):
    left, right = samples[:, ::-1, 0, 1], samples[:, :, 0, 1]
    first, second = left.mean(axis=0), right.mean(axis=0)
    dl, dr = left - first, right - second
    normal = np.sum(dl * dr.conj(), axis=0) / (len(samples) - 1)
    anomalous = np.sum(dl * dr, axis=0) / (len(samples) - 1)
    intensity_left, intensity_right = abs(left) ** 2, abs(right) ** 2
    cross = np.sum(
        (intensity_left - intensity_left.mean(axis=0))
        * (intensity_right - intensity_right.mean(axis=0)),
        axis=0,
    ) / (len(samples) - 1)
    gaussian = (
        abs(normal) ** 2
        + abs(anomalous) ** 2
        + 2
        * np.real(
            first.conj() * second * normal + first.conj() * second.conj() * anomalous
        )
    )
    if not plugin:
        gaussian = direct_gaussian_contraction(left, right)
    return cross, gaussian, cross - gaussian


def offline_error(full, replicates, sizes):
    weights = np.array(sizes, float) / sum(sizes)
    pseudo = np.array(
        [
            (full - (1 - weight) * value) / weight
            for weight, value in zip(weights, replicates, strict=True)
        ]
    )
    center = sum(weight * value for weight, value in zip(weights, pseudo, strict=True))
    return np.sqrt(
        sum(
            weight * (value - center) ** 2
            for weight, value in zip(weights, pseudo, strict=True)
        )
        / (len(weights) - 1)
    )


class AbsorbingScatteringTests(unittest.TestCase):
    def test_complex_cayley_matches_dense_open_resolvent(self):
        rng = np.random.default_rng(71)
        for dtype in (np.complex64, np.complex128):
            a = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
            h = (a + a.conj().T) / 2
            v = rng.normal(size=(7, 3)) * 0.3
            for gamma in (0.0, 0.15):
                energies = np.array([-0.2, 0.1]) + 1j * gamma
                reactions, expected = [], []
                for z in energies:
                    reactions.append(v.T @ np.linalg.solve(z * np.eye(7) - h, v) / 2)
                    expected.append(
                        np.eye(3)
                        - 1j
                        * v.T
                        @ np.linalg.solve(z * np.eye(7) - h + 0.5j * v @ v.T, v)
                    )
                reactions = np.array(reactions, dtype=dtype)
                preserved = reactions.copy()
                actual = solves.amplitudes(
                    reactions,
                    workspace=solves.ChannelWorkspace(reactions.shape, np.dtype(dtype)),
                )
                np.testing.assert_allclose(
                    actual, expected, atol=2e-6 if dtype == np.complex64 else 2e-14
                )
                np.testing.assert_array_equal(reactions, preserved)
                self.assertLessEqual(
                    np.max(np.linalg.svd(actual, compute_uv=False)),
                    1 + (2e-6 if dtype == np.complex64 else 2e-14),
                )

    def test_absorption_energy_routing_and_stream(self):
        base = build_scattering_simulation()
        base._prepare_sampling()
        for value in (None, 0.0, 0.7):
            simulation = attrs.evolve(
                base, absorption=value, inelastic_indices=(), jackknife_blocks=3
            )
            simulation._prepare_sampling()
            self.assertEqual(np.iscomplexobj(simulation.energies), bool(value))
            np.testing.assert_array_equal(simulation.energies.real, base.energies)
            if value:
                np.testing.assert_allclose(
                    simulation.energies.imag,
                    value * simulation.mean_level_spacing / (4 * np.pi),
                )
            reaction, _ = next(
                simulation.compound.reaction_matrix_stream(
                    (1,), energies=simulation.energies
                )
            )
            scattering = solves.amplitudes(
                reaction,
                workspace=solves.ChannelWorkspace(
                    reaction.shape, simulation.compound.ensemble.complex_dtype
                ),
            )
            self.assertLessEqual(
                np.max(np.linalg.svd(scattering, compute_uv=False)), 1 + 2e-13
            )
        self.assertEqual(
            attrs.evolve(base, absorption=None).to_path,
            attrs.evolve(base, absorption=0.0).to_path,
        )
        for invalid in (-1, np.nan, np.inf, True):
            with self.assertRaises((ValueError, TypeError)):
                attrs.evolve(base, absorption=invalid)

    def test_absorbing_reference_damping_symmetry_and_enhancement(self):
        for cls in (VWZ, GUECorrelation):
            base = cls(transmissions=[0.2, 0.5], inner_order=16)
            absorbing = cls(transmissions=[0.2, 0.5], absorption=0.6, inner_order=16)
            self.assertAlmostEqual(
                absorbing.time_density(0.4, "B", 0, 1),
                base.time_density(0.4, "B", 0, 1) * np.exp(-0.24),
                places=14,
            )
            grid = absorbing.correlations([-0.4, 0, 0.4], [(0, 1, 0, 1)])
            np.testing.assert_allclose(
                grid.value[0, 0], grid.value[0, 2].conjugate(), atol=1e-13
            )
            self.assertEqual(grid.value[0, 1].imag, 0)
            direct = (
                quad(
                    lambda t, absorbing=absorbing: absorbing.time_density(t, "B", 0, 1),
                    0,
                    1,
                    epsabs=1e-9,
                )[0]
                + quad(
                    lambda t, absorbing=absorbing: absorbing.time_density(t, "B", 0, 1),
                    1,
                    np.inf,
                    epsabs=1e-9,
                )[0]
            )
            np.testing.assert_allclose(grid.value[0, 1], direct, atol=2e-7)
            for gamma in (0.0, 0.8):
                ideal = cls(transmissions=np.ones(3), absorption=gamma)
                elastic = ideal.correlation(0, 0, 0, 0, 0).value
                inelastic = ideal.correlation(0, 0, 1, 0, 1).value
                self.assertAlmostEqual(
                    (elastic / inelastic).real, 2 if cls is VWZ else 1, places=10
                )
            with self.assertRaises(ValueError):
                cls(transmissions=[0.2], absorption=-0.1)

    def test_ericson_formula_signs_and_weak_channel_limit(self):
        for beta, cls in ((1, VWZ), (2, GUECorrelation)):
            transmissions = np.full(400, 0.005)
            model = EricsonCorrelation(
                transmissions=transmissions, dyson_index=beta, absorption=0.3
            )
            points = [-0.4, 0, 0.4]
            grid = model.correlations(points, [(0, 1, 0, 1), (0, 0, 1, 1)])
            np.testing.assert_allclose(
                grid.value[0], 0.005**2 / (2.3 + 2j * np.pi * np.array(points))
            )
            np.testing.assert_allclose(grid.value[:, 0], grid.value[:, 2].conj())
            np.testing.assert_allclose(
                model.correlation(0.4, 0, 0, 1, 1).value, grid.value[1, 2]
            )
            if beta == 2:
                z = 2.3 + 0.8j * np.pi
                np.testing.assert_allclose(
                    grid.value[1, 2], 0.005**2 * (1 - np.exp(-z)) / z**2
                )
            exact = (
                cls(transmissions=transmissions, absorption=0.3)
                .correlation(0.4, 0, 1, 0, 1)
                .value
            )
            self.assertLess(abs(exact - grid.value[0, 2]) / abs(exact), 0.01)
        self.assertEqual(
            EricsonCorrelation(transmissions=[0, 0], dyson_index=1)
            .correlation(0, 0, 1, 0, 1)
            .value,
            0,
        )
        with self.assertRaises(ValueError):
            EricsonCorrelation(transmissions=[0.1], dyson_index=4)

    def test_ericson_extreme_rates_preserve_spectral_tail(self):
        for beta in (1, 2):
            with self.subTest(beta=beta), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                weak = EricsonCorrelation(transmissions=[1e-6, 1e-6], dyson_index=beta)
                integral = weak.correlation(0, 0, 0, 1, 1).value.real / 1e-12
                self.assertAlmostEqual(integral - 1 / 2e-6, -0.5, delta=0.001)
                strong = EricsonCorrelation(
                    transmissions=[0.3, 0.4], absorption=1e5, dyson_index=beta
                )
                integral = strong.correlation(0, 0, 0, 1, 1).value.real / 0.12
                self.assertAlmostEqual(integral * (1e5 + 0.7) ** 2, 2 / beta, delta=1e-4)


class FluctuationStatisticsTests(unittest.TestCase):
    samples: np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]] = np.empty(
        0, dtype=np.complex128
    )

    def setUp(self):
        rng = np.random.default_rng(45)
        self.samples = (
            rng.normal(size=(19, 5, 2, 2)) + 1j * rng.normal(size=(19, 5, 2, 2))
        ) / 5 + 0.1

    def test_cross_sections_gaussian_residual_and_paired_errors(self):
        data = sample_data(self.samples)
        expected = explicit_values(self.samples)
        for name, value in zip(
            (
                "cross_section_correlation",
                "gaussian_cross_section",
                "non_gaussian_residual",
            ),
            expected,
            strict=True,
        ):
            np.testing.assert_allclose(getattr(data, name)[0], value, atol=1e-16)
        previous = explicit_values(self.samples, plugin=True)
        np.testing.assert_allclose(
            data.gaussian_cross_section_plugin[0], previous[1], atol=1e-16
        )
        np.testing.assert_allclose(
            data.non_gaussian_residual_plugin[0], previous[2], atol=1e-16
        )
        groups = np.arange(len(self.samples)) % 4
        replicates = [
            explicit_values(self.samples[groups != group]) for group in range(4)
        ]
        sizes = [np.count_nonzero(groups == group) for group in range(4)]
        for index, name in (
            (0, "cross_section_standard_error"),
            (2, "non_gaussian_standard_error"),
        ):
            error = offline_error(
                expected[index], [row[index] for row in replicates], sizes
            )
            np.testing.assert_allclose(
                getattr(data, name)[0], error, rtol=2e-13, atol=1e-16
            )

    def test_full_gaussian_contraction_and_non_gaussian_control(self):
        nodes, weights = np.polynomial.hermite.hermgauss(4)
        indices = np.array(list(itertools.product(range(4), repeat=4)))
        v = np.sqrt(2) * nodes[indices]
        w = np.prod(weights[indices] / np.sqrt(np.pi), axis=1)
        first = 1 + 0.4j + v[:, 0] + 0.6j * v[:, 1]
        second = -0.2 + 0.3j + 0.35 * first + 0.5 * v[:, 2] + 0.4j * v[:, 3]

        def mean(values):
            return np.sum(w * values)

        m1, m2 = mean(first), mean(second)
        normal, anomalous = (
            mean((first - m1) * (second - m2).conj()),
            mean((first - m1) * (second - m2)),
        )
        gaussian = (
            abs(normal) ** 2
            + abs(anomalous) ** 2
            + 2
            * np.real(
                m1.conjugate() * m2 * normal + m1.conjugate() * m2.conjugate() * anomalous
            )
        )
        cross = mean(abs(first) ** 2 * abs(second) ** 2) - mean(abs(first) ** 2) * mean(
            abs(second) ** 2
        )
        self.assertAlmostEqual(gaussian, cross, places=13)
        self.assertGreater(abs(cross - abs(normal) ** 2), 0.1)
        samples = np.zeros((400, 5, 2, 2), complex)
        samples[:, :, 0, 1] = np.tile([1.0, -1.0], 200)[:, None]
        result = sample_data(samples)
        self.assertTrue(np.all(result.non_gaussian_residual < -1.9))

    def test_group_rotation_persistence_and_constant_storage(self):
        direct = sample_data(self.samples)
        merged = sample_data(self.samples[:7])
        merged.add_data_contribution(sample_data(self.samples[7:12]))
        merged.add_data_contribution(sample_data(self.samples[12:]))
        merged.compute_statistics()
        for name in direct._statistics:
            np.testing.assert_allclose(
                getattr(merged, name), getattr(direct, name), atol=1e-14
            )
        np.testing.assert_array_equal(merged.group_counts, direct.group_counts)

        def size(data):
            return sum(
                getattr(data, field.name).nbytes
                for field in attrs.fields(type(data))
                if isinstance(getattr(data, field.name), np.ndarray)
            )

        self.assertEqual(size(sample_data(self.samples[:3])), size(direct))
        self.assertFalse(
            any("enhancement" in field.name for field in attrs.fields(type(direct)))
        )
        with tempfile.TemporaryDirectory() as root:
            direct.save(directory=root)
            with np.load(Path(root) / direct.to_path, allow_pickle=False) as archive:
                self.assertFalse(any("enhancement" in key for key in archive.files))
            loaded = Data.load(Path(root) / direct.to_path)
            for name in direct._statistics:
                np.testing.assert_array_equal(
                    getattr(loaded, name), getattr(direct, name)
                )
        for changes in (
            {"absorption": 0.2},
            {"jackknife_blocks": 5},
            {"inelastic_indices": ()},
        ):
            other = sample_data(self.samples)
            for key, value in changes.items():
                object.__setattr__(other, key, value)
            with self.assertRaises(ValueError):
                direct.validate_contribution(other)

    def test_invalid_selections_and_missing_errors(self):
        base = build_scattering_simulation()
        for pairs in (((0, 0),), ((0, 1), (0, 1)), ((-1, 1),), ((True, 1),), ((0, 20),)):
            with self.assertRaises((ValueError, TypeError)):
                attrs.evolve(base, inelastic_indices=pairs)
        for blocks in (True, 2, 2.5):
            with self.assertRaises((ValueError, TypeError)):
                attrs.evolve(base, jackknife_blocks=blocks)
        for n in (0, 1, 2):
            data = sample_data(self.samples[:n])
            self.assertTrue(np.all(np.isnan(data.cross_section_standard_error)))
            self.assertTrue(np.all(np.isnan(data.non_gaussian_standard_error)))
        constant = sample_data(np.ones_like(self.samples))
        np.testing.assert_array_equal(constant.cross_section_correlation, 0)
        np.testing.assert_array_equal(constant.non_gaussian_residual, 0)


class FluctuationIntegrationTests(unittest.TestCase):
    def test_theory_call_count_is_independent_of_mc_jackknife_groups(self):
        errors = []
        for blocks in (3, 16):
            simulation = attrs.evolve(
                build_scattering_simulation(realizs=11), jackknife_blocks=blocks
            )
            original_goe, original_gue = VWZ.correlations, GUECorrelation.correlations
            with (
                mock_references(),
                patch.object(
                    VWZ, "correlations", autospec=True, side_effect=original_goe
                ) as goe,
                patch.object(
                    GUECorrelation,
                    "correlations",
                    autospec=True,
                    side_effect=original_gue,
                ) as gue,
            ):
                simulation.execute()
            strengths = 1
            self.assertEqual(goe.call_count, strengths)
            self.assertEqual(gue.call_count, strengths)
            data = simulation.results[1.0].data
            errors.append(
                (data.real_standard_error.copy(), data.imag_standard_error.copy())
            )
        np.testing.assert_array_equal(errors[0], errors[1])

    def test_theory_evaluates_only_the_requested_theory_grid(self):
        simulation = attrs.evolve(
            build_scattering_simulation(realizs=11),
            jackknife_blocks=4,
            theory_epsilon_over_gamma_w=np.array([0.0, 0.2, 1.0]),
            absorption=0.4,
        )
        original_goe, original_gue = VWZ.correlations, GUECorrelation.correlations
        with (
            mock_references(),
            patch.object(
                VWZ, "correlations", autospec=True, side_effect=original_goe
            ) as goe,
            patch.object(
                GUECorrelation, "correlations", autospec=True, side_effect=original_gue
            ) as gue,
        ):
            simulation.execute()
        data = simulation.results[1.0].data
        self.assertIn(0.0, data.epsilon_over_gamma_w)
        self.assertIn(0.0, data.theory_epsilon_over_gamma_w)
        for theory, reference in enumerate((goe, gue)):
            self.assertEqual(reference.call_count, 1)
            np.testing.assert_array_equal(
                reference.call_args_list[0].args[1],
                data.theory_epsilon_over_gamma_w * data.theory_weisskopf_estimate,
            )
            expected = (
                data.theory_transmission_coefficients.sum()
                / (
                    theory
                    + 1
                    + 1j
                    * data.theory_epsilon_over_gamma_w
                    * data.theory_weisskopf_estimate
                )
                + data.theory_mean_s.sum() ** 2
            )
            np.testing.assert_allclose(
                data.theory_correlation[theory],
                np.broadcast_to(expected, data.theory_correlation[theory].shape),
            )

    def test_theory_cross_sections_share_batched_components_and_sampling(self):
        indices = ((0, 0, 1, 1), (0, 1, 0, 1))
        pairs = ((0, 1), (1, 0), (0, 2))
        simulation = attrs.evolve(
            build_scattering_simulation(realizs=9, indices=indices),
            absorption=0.3,
            jackknife_blocks=3,
            inelastic_indices=pairs,
        )
        original_goe, original_gue = VWZ.correlations, GUECorrelation.correlations
        with (
            mock_references(),
            patch.object(
                VWZ, "correlations", autospec=True, side_effect=original_goe
            ) as goe,
            patch.object(
                GUECorrelation, "correlations", autospec=True, side_effect=original_gue
            ) as gue,
        ):
            simulation.execute()
        expected_components = (*indices, (1, 0, 1, 0), (0, 2, 0, 2))
        self.assertEqual(goe.call_args_list[0].args[2], expected_components)
        self.assertEqual(gue.call_args_list[0].args[2], expected_components)
        self.assertEqual(goe.call_count, 1)
        self.assertEqual(gue.call_count, 1)
        data = simulation.results[1.0].data
        self.assertEqual(data.theory_cross_section_correlation.shape, (2, 3, 5))
        for theory in (0, 1):
            expected = (
                np.sum(data.theory_transmission_coefficients)
                / (
                    theory
                    + 1
                    + 1j
                    * data.theory_epsilon_over_gamma_w
                    * data.theory_weisskopf_estimate
                )
                + np.sum(data.theory_mean_s) ** 2
            )
            np.testing.assert_allclose(
                data.theory_inelastic_correlation[theory],
                np.broadcast_to(expected, (3, 5)),
            )
            np.testing.assert_allclose(
                data.theory_cross_section_correlation[theory],
                np.broadcast_to(abs(expected) ** 2, (3, 5)),
            )
            np.testing.assert_allclose(data.theory_inelastic_outer_error[theory], 1e-8)
            self.assertEqual(len(data.theory_inelastic_messages[theory]), 3)
        control = attrs.evolve(
            build_scattering_simulation(realizs=9, indices=indices),
            absorption=0.3,
            jackknife_blocks=3,
            inelastic_indices=(),
        )
        with mock_references():
            control.execute()
        np.testing.assert_array_equal(simulation.energies, control.energies)
        np.testing.assert_array_equal(
            data.connected_correlation,
            control.results[1.0].data.connected_correlation,
        )
        self.assertEqual(
            simulation.manifest.rng["sequences"], control.manifest.rng["sequences"]
        )
        self.assertEqual(
            control.results[1.0].data.theory_cross_section_correlation.shape,
            (2, 0, 5),
        )

    def test_dense_cross_section_theory_matches_independent_scalar_evaluation(self):
        simulation = attrs.evolve(
            build_scattering_simulation(realizs=7, indices=((0, 0, 0, 0),)),
            absorption=0.4,
            jackknife_blocks=3,
            inelastic_indices=((1, 0), (0, 2)),
        )
        simulation.execute()
        data = simulation.results[1.0].data
        for theory, cls in enumerate((VWZ, GUECorrelation)):
            model = cls(
                transmissions=data.theory_transmission_coefficients,
                mean_s=data.theory_mean_s,
                absorption=0.4,
                inner_order=simulation.theory_inner_order,
            )
            for pair, (a, b) in enumerate(data.inelastic_indices):
                expected = np.array(
                    [
                        model.correlation(
                            float(epsilon * data.theory_weisskopf_estimate), a, b, a, b
                        ).value
                        for epsilon in data.theory_epsilon_over_gamma_w
                    ]
                )
                np.testing.assert_allclose(
                    data.theory_inelastic_correlation[theory, pair], expected, atol=1e-13
                )
                np.testing.assert_allclose(
                    data.theory_cross_section_correlation[theory, pair],
                    abs(expected) ** 2,
                    atol=1e-13,
                )
            model.clear_cache()
        self.assertGreater(
            np.max(
                abs(
                    data.theory_cross_section_correlation[0]
                    - data.theory_cross_section_correlation[1]
                )
            ),
            1e-5,
        )

    def test_both_cross_section_benchmarks_exist_for_other_ensembles(self):
        for cls in (GSE, BdGC, BdGD):
            simulation = attrs.evolve(
                build_scattering_simulation(realizs=3, indices=((0, 0, 0, 0),)),
                compound=CompoundEnsemble(
                    num_free_complex_fermions=1, ensemble=cls(num_majoranas=8, seed=123)
                ),
                inelastic_indices=((0, 1),),
                jackknife_blocks=3,
            )
            with mock_references():
                simulation.execute()
            self.assertTrue(
                np.all(
                    np.isfinite(
                        simulation.results[1.0].data.theory_cross_section_correlation
                    )
                )
            )
