import itertools
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad

from rmtpy import api, solves
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GSE, BdGC, BdGD
from rmtpy.families import correlations
from rmtpy.scattering import VWZ, EricsonCorrelation, GUECorrelation
from tests.test_ordered_inference import analysis, fixture, physical
from tests.test_scattering_estimator_bias import direct_gaussian_contraction


def sample_data(samples, *, blocks=4):
    data = np.stack([samples[:, ::-1], samples], axis=2)[:, None]
    result = correlations.estimate(fixture(data), groups=blocks)
    return {
        name: values[0, :, 0]
        for name, values in result.values.items()
        if result.details["axes"][name] == ["multiplier", "gap", "pair"]
    }


def benchmark(run, branch, **settings):
    return api.predict(
        run, model=dict(law="optical", branch=branch, **settings), reference=None
    )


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
        with tempfile.TemporaryDirectory() as root:
            base = physical(root)
            for value in (0.0, 0.7):
                run = physical(root, loss=value)
                energies = np.asarray(run.plan.energies)
                np.testing.assert_array_equal(
                    energies.real, np.asarray(base.plan.energies).real
                )
                np.testing.assert_allclose(
                    energies.imag, value * run.plan.binding["spacing"] / (4 * np.pi)
                )
                np.testing.assert_equal(run.membership, base.membership)
                for a, b in zip(run.rows, base.rows, strict=True):
                    self.assertEqual(a.fingerprint, b.fingerprint)
                S = run.amplitudes
                self.assertLessEqual(np.max(abs(S)), 1 + 2.0e-13)
            self.assertEqual(
                physical(root, loss=0.0).plan.measurement_id, base.plan.measurement_id
            )
            for invalid in (-1, np.nan, np.inf, True):
                with self.assertRaises((ValueError, TypeError)):
                    physical(root, loss=invalid)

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
                "intensity",
                "gaussian",
                "residual",
            ),
            expected,
            strict=True,
        ):
            np.testing.assert_allclose(data[name], value, atol=1e-16)
        previous = explicit_values(self.samples, plugin=True)
        np.testing.assert_allclose(data["gaussian_plugin"], previous[1], atol=1e-16)
        np.testing.assert_allclose(data["residual_plugin"], previous[2], atol=1e-16)
        groups = np.arange(len(self.samples)) % 4
        replicates = [
            explicit_values(self.samples[groups != group]) for group in range(4)
        ]
        sizes = [np.count_nonzero(groups == group) for group in range(4)]
        for index, name in (
            (0, "intensity_se"),
            (2, "residual_se"),
        ):
            error = offline_error(
                expected[index], [row[index] for row in replicates], sizes
            )
            np.testing.assert_allclose(data[name], error, rtol=2e-13, atol=1e-16)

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
        self.assertTrue(np.all(result["residual"] < -1.9))

    def test_group_rotation_persistence_and_constant_storage(self):
        with tempfile.TemporaryDirectory() as root:
            direct = analysis(physical(root, indices=range(1, 20)), groups=4)
            shards = [
                physical(root, indices=indices)
                for indices in (range(1, 8), range(8, 13), range(13, 20))
            ]
            run = api.save(api.pool(shards[::-1]), store=root)
            result = analysis(run, groups=4)
            loaded = api.load(api.attach(run, result), store=root)
            for name in direct.values:
                np.testing.assert_array_equal(loaded.values[name], direct.values[name])
            self.assertFalse("F" in loaded.values)

            def size(data):
                return sum(
                    array.nbytes
                    for name, array in data.values.items()
                    if "draw" not in data.details["axes"][name]
                )

            self.assertEqual(size(direct), size(analysis(shards[0], groups=4)))
            for options in (
                dict(loss=0.2),
                dict(gaps=(0.0, 0.5)),
                dict(pairs=((0, 1, 0, 1),)),
            ):
                other = physical(root, indices=range(20, 24), **options)
                with self.assertRaises(ValueError):
                    api.pool([run, other])
            self.assertEqual(analysis(run, groups=5).values["sizes"].shape[0], 5)

    def test_invalid_selections_and_missing_errors(self):
        with tempfile.TemporaryDirectory() as root:
            run = physical(root)
            for pairs in (
                ((0, 0),),
                ((0, 1, 0, 1), (0, 1, 0, 1)),
                ((-1, 1, 0, 1),),
                ((True, 1, 0, 1),),
                ((0, 20, 0, 1),),
            ):
                with self.assertRaises((ValueError, TypeError)):
                    analysis(run, pairs=pairs)
            for blocks in (True, 2, 2.5):
                with self.assertRaises((ValueError, TypeError)):
                    analysis(run, groups=blocks)
        for n in (0, 1, 2):
            data = sample_data(self.samples[:n])
            self.assertTrue(np.isnan(data["intensity_se"]).all())
            self.assertTrue(np.isnan(data["residual_se"]).all())
        constant = sample_data(np.ones_like(self.samples))
        np.testing.assert_array_equal(constant["intensity"], 0)
        np.testing.assert_array_equal(constant["residual"], 0)


class FluctuationIntegrationTests(unittest.TestCase):
    def test_theory_call_count_is_independent_of_mc_jackknife_groups(self):
        with tempfile.TemporaryDirectory() as root:
            run = physical(root, indices=range(1, 12), loss=0.1)
            for cls, branch in ((VWZ, "GOE"), (GUECorrelation, "GUE")):
                with patch.object(
                    cls, "correlations", autospec=True, side_effect=cls.correlations
                ) as evaluate:
                    theory = benchmark(run, branch)
                    calls = evaluate.call_count
                    self.assertEqual(calls, 6)
                    for groups in (3, 4, 11):
                        result = analysis(run, groups=groups)
                        self.assertEqual(
                            result.values["normal"].shape, theory.values["normal"].shape
                        )
                        self.assertEqual(evaluate.call_count, calls)

    def test_theory_evaluates_only_the_requested_theory_grid(self):
        with tempfile.TemporaryDirectory() as root:
            run = physical(root, loss=0.4, indices=range(1, 12))
            for cls, branch in ((VWZ, "GOE"), (GUECorrelation, "GUE")):
                with patch.object(
                    cls, "correlations", autospec=True, side_effect=cls.correlations
                ) as evaluate:
                    gaps = (0.0, 0.2, 0.7, 1.0)
                    theory = benchmark(run, branch, gaps=gaps)
                    np.testing.assert_array_equal(theory.times, gaps)
                    np.testing.assert_allclose(
                        [
                            call.kwargs["epsilon_over_d"][0]
                            for call in evaluate.call_args_list
                        ],
                        np.tile(gaps, 2) / run.plan.binding["spacing"],
                    )
                    self.assertEqual(theory.details["loss"], 0.4)
                    self.assertTrue(theory.values["valid"].all())

    def test_theory_cross_sections_share_batched_components_and_sampling(self):
        indices = ((0, 0, 1, 1), (0, 1, 0, 1))
        pairs = (*indices, (1, 0, 1, 0), (0, 2, 0, 2))
        with tempfile.TemporaryDirectory() as root:
            run = physical(root, pairs=pairs, loss=0.3)
            control = physical(root, pairs=indices, loss=0.3)
            for cls, branch in ((VWZ, "GOE"), (GUECorrelation, "GUE")):
                with patch.object(
                    cls, "correlations", autospec=True, side_effect=cls.correlations
                ) as evaluate:
                    theory = benchmark(run, branch)
                    self.assertEqual(evaluate.call_count, 6)
                    for call in evaluate.call_args_list:
                        self.assertEqual(call.kwargs["correlation_indices"], pairs)
                    self.assertEqual(theory.values["normal"].shape, (2, 3, 4))
                    self.assertTrue(np.isfinite(theory.values["outer_error"]).all())
                    self.assertEqual(len(theory.details["messages"][0][0]), 4)
            np.testing.assert_array_equal(run.plan.energies, control.plan.energies)
            np.testing.assert_array_equal(
                [r.fingerprint for r in run.rows], [r.fingerprint for r in control.rows]
            )
            np.testing.assert_array_equal(
                analysis(run).values["normal"][:, :, :2],
                analysis(control).values["normal"],
            )

    def test_dense_cross_section_theory_matches_independent_scalar_evaluation(self):
        pairs = ((1, 0, 1, 0), (0, 2, 0, 2))
        predictions = []
        with tempfile.TemporaryDirectory() as root:
            run = physical(root, pairs=pairs, loss=0.4)
            for cls, branch in ((VWZ, "GOE"), (GUECorrelation, "GUE")):
                data = benchmark(run, branch, gaps=np.linspace(0.0, 1.0, 5)).values
                for i, t in enumerate(data["T"]):
                    model = cls(
                        transmissions=t,
                        mean_s=data["mean_s"][i],
                        absorption=0.4,
                        inner_order=64,
                    )
                    for j, pair in enumerate(pairs):
                        expected = np.array(
                            [
                                model.correlation(
                                    float(e), *pair, atol=1.0e-7, rtol=1.0e-6
                                ).value
                                for e in data["frequency"][i]
                            ]
                        )
                        np.testing.assert_allclose(
                            data["normal"][i, :, j], expected, atol=1.0e-13
                        )
                        np.testing.assert_allclose(
                            abs(data["normal"][i, :, j]) ** 2,
                            abs(expected) ** 2,
                            atol=1.0e-13,
                        )
                    model.clear_cache()
                predictions.append(abs(data["normal"]) ** 2)
        self.assertGreater(np.max(abs(predictions[0] - predictions[1])), 1.0e-5)

    def test_both_cross_section_benchmarks_exist_for_other_ensembles(self):
        with tempfile.TemporaryDirectory() as root:
            for cls in (GSE, BdGC, BdGD):
                run = physical(
                    root,
                    ensemble=cls,
                    indices=range(1, 4),
                    pairs=((0, 1, 0, 1),),
                    contacts=CompoundEnsemble(
                        num_free_complex_fermions=1,
                        ensemble=cls(num_majoranas=8, seed=231),
                    ),
                    multipliers=(1.0,),
                    gaps=(0.0, 0.4),
                    loss=0.1,
                )
                for branch in ("GOE", "GUE"):
                    data = benchmark(run, branch)
                    self.assertTrue(np.isfinite(abs(data.values["normal"]) ** 2).all())
