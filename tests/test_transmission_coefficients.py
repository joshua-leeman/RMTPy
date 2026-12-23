import unittest
from dataclasses import replace
from itertools import permutations
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rmtpy import api
from rmtpy.ensembles import GUE
from rmtpy.families import transmission
from rmtpy.inference.transmission import deficit
from rmtpy.simulations.statistics import project_realization_cross_products
from rmtpy.theory import comparison
from tests.support import build_compound
from tests.test_transmission_measurement import experiment
from tests.transmission_support import estimate, predict, retained, saved


def diagonal_fixture(root, values, *, first=1):
    values = np.asarray(values, dtype=complex)
    count, probes, channels = values.shape
    ensemble = GUE(num_majoranas=14 if channels > 4 else 6, seed=123)
    plan = experiment(
        ensemble,
        np.eye(ensemble.dimension, channels),
        multipliers=(1.0,),
        energies=np.linspace(-1, 1, probes),
    )
    measure = transmission.measure

    def observe(draw, **settings):
        row = measure(draw, **settings)
        return replace(row, amplitudes=values[draw.index - first][None])

    with patch.object(transmission, "measure", side_effect=observe):
        return api.save(
            api.sample(plan, indices=range(first, first + count), workers=1), store=root
        )


def distinct_deficit(x):
    return 1 - np.mean([a * b.conj() for a, b in permutations(x, 2)], axis=0).real


def deletion_error(x, statistic):
    deleted = [statistic(np.delete(x, i, axis=0)) for i in range(len(x))]
    return np.std(deleted, axis=0) * np.sqrt(len(x) - 1)


def escape(x):
    return distinct_deficit(x).sum(axis=-1) / (2 * np.pi)


class TransmissionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(TemporaryDirectory())

    def test_complex_average_precedes_modulus_and_routes_selected_channels(self):
        data = np.array([[1.0, 0.5 + 0.5j], [-1.0, -0.5 + 0.5j]])
        run = diagonal_fixture(self.root, np.broadcast_to(data[:, None, :], (2, 27, 2)))
        measured = retained(run, estimate(run))
        self.assertFalse(measured.times.flags.writeable)
        self.assertEqual(measured.retained, 2)
        self.assertEqual(run.plan.slots, ((0, 0), (1, 1)))
        for a, mean, primary, plugin in ((1, 0.5j, 1.0, 0.75), (0, 0.0, 2.0, 1.0)):
            np.testing.assert_array_equal(measured.values["mean"][0, :, a], mean)
            np.testing.assert_array_equal(measured.values["T"][0, 0, :, a], primary)
            np.testing.assert_array_equal(measured.values["T"][1, 0, :, a], plugin)
        np.testing.assert_allclose(measured.values["escape"][0], 3 / (2 * np.pi))
        np.testing.assert_array_equal(
            measured.point_status("T")[0, 0, :, 0], "outside_unit_interval"
        )
        compound = build_compound()
        interval = compound.ensemble.spectral_density.plot_range
        for n in (27, 401):
            parent = saved(
                self.root, compound=compound, energies=np.linspace(*interval, n), count=2
            )
            with patch.object(
                comparison, "predict_contacts", wraps=comparison.predict_contacts
            ) as resolvent:
                curve = retained(parent, predict(parent))
            resolvent.assert_called_once()
            self.assertEqual(curve.times.size, n)
            self.assertFalse(curve.times.flags.writeable)
            np.testing.assert_array_equal(curve.times[[0, -1]], interval)
            self.assertTrue(np.isfinite(curve.values["T"]).all())
            np.testing.assert_allclose(
                curve.values["T"], 1 - abs(curve.values["mean"]) ** 2, atol=1e-12
            )
            self.assertTrue(np.all(curve.values["diagnostics"][:, 0] < 1e-9))

    def test_weisskopf_uses_all_channels_without_spacing_or_density(self):
        run = diagonal_fixture(self.root, np.tile([0.5, 0.0], (1, 3, 1)))
        v = estimate(run).values
        np.testing.assert_array_equal(v["T"][1, 0], np.tile([0.75, 1.0], (3, 1)))
        np.testing.assert_allclose(v["escape"][1], 1.75 / (2 * np.pi))
        np.testing.assert_allclose(v["width"][1, 0], v["spacing"] * 1.75 / (2 * np.pi))
        self.assertTrue(np.isnan(v["T"][0]).all())
        self.assertTrue(np.isnan(v["escape"][0]).all())

    def test_standalone_theory_grid_defaults_validation_and_reset(self):
        energies = np.array([-1.0, 0.0, 1.0])
        run = saved(self.root, energies=energies)
        energies[0] = -2.0
        prediction = retained(run, predict(run))
        np.testing.assert_array_equal(prediction.times, [-1.0, 0.0, 1.0])
        self.assertFalse(prediction.times.flags.writeable)
        self.assertFalse(prediction.values["T"].flags.writeable)
        for grid in (np.linspace(-1, 1, 11), [-0.5, 0.5]):
            changed = saved(self.root, energies=grid, indices=[6, 7])
            with self.assertRaises(ValueError):
                api.pool([run, changed])
            with self.assertRaises(ValueError):
                api.attach(changed, prediction)
        tail = saved(self.root, energies=prediction.times, indices=[6, 7])
        pooled = api.save(api.pool([run, tail]), store=self.root)
        with self.assertRaises(ValueError):
            api.attach(pooled, prediction)
        self.assertNotEqual(retained(pooled, predict(pooled)).id, prediction.id)
        np.testing.assert_array_equal(
            api.load(prediction.id, store=self.root).values["T"], prediction.values["T"]
        )


class ScatteringUncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(TemporaryDirectory())
        self.s = np.array(
            [0.4 + 0.1j, 0.5 + 0.2j, 0.6 + 0.25j, 0.45 + 0.12j, 0.55 + 0.2j]
        )

    def test_transmission_delta_uses_complex_covariance_and_detects_degeneracy(self):
        x = self.s
        values, errors = deficit(x)
        np.testing.assert_allclose(
            values,
            [1 - abs(x.mean()) ** 2 + np.var(x, ddof=1) / len(x), 1 - abs(x.mean()) ** 2],
        )
        self.assertAlmostEqual(errors[0], deletion_error(x, distinct_deficit))
        self.assertAlmostEqual(
            errors[1], deletion_error(x, lambda y: 1 - abs(y.mean()) ** 2)
        )
        self.assertNotAlmostEqual(
            errors[0], np.std(1 - abs(x) ** 2, ddof=1) / len(x) ** 0.5
        )
        for amplitude in (0j, 0.5 + 0.2j):
            np.testing.assert_array_equal(deficit(np.full(4, amplitude))[1], 0.0)
        balanced = np.array([0.2, -0.2, 0.2j, -0.2j])
        np.testing.assert_array_equal(deficit(balanced)[1], 0.0)
        shifted = balanced + 0.001
        self.assertGreater(deficit(shifted)[1][0], 0)
        self.assertAlmostEqual(
            deficit(shifted)[1][0], deletion_error(shifted, distinct_deficit)
        )
        self.assertTrue(np.isnan(deficit([0.5 + 0.2j, 0.5 - 0.2j])[1][0]))
        outside, error = deficit(np.full(3, 1.1))
        np.testing.assert_allclose(outside, -0.21)
        np.testing.assert_array_equal(error, 0.0)
        for n in range(4):
            values, errors = deficit(np.full(n, 0.5 + 0.2j))
            np.testing.assert_array_equal(np.isfinite(values), [n >= 2, n >= 1])
            np.testing.assert_array_equal(np.isfinite(errors), [n >= 3, n >= 2])

    def test_weisskopf_keeps_correlations_without_spacing(self):
        x = np.tile(self.s[:, None, None], (1, 3, 2))
        result = estimate(diagonal_fixture(self.root, x)).values
        error = result["escape_se"][0, 0]
        np.testing.assert_allclose(error, deletion_error(x, escape))
        independent = np.linalg.norm(result["T_se"][0, 0], axis=-1) / (2 * np.pi)
        np.testing.assert_allclose(error / independent, np.sqrt(2))
        np.testing.assert_allclose(result["escape"][0, 0], escape(x))
        x[:, :, 1] = np.array([0.2, -0.2, 0, 0, 0])[:, None]
        mixed = estimate(diagonal_fixture(self.root, x)).values
        np.testing.assert_allclose(mixed["escape_se"][0, 0], deletion_error(x, escape))
        offsets = np.array([-0.1, 0.1, -0.1, 0.1])
        cancelling = np.tile(
            np.stack((0.5 + offsets, 0.5 - offsets), axis=-1)[:, None, :], (1, 3, 1)
        )
        values = estimate(diagonal_fixture(self.root, cancelling)).values
        np.testing.assert_array_equal(values["escape_se"], 0.0)
        self.assertTrue(np.all(values["T_se"] > 0))

    def test_packed_channel_covariance_across_numerical_blocks(self):
        for channel_count in (3, 46):
            with self.subTest(channel_count=channel_count):
                weights = np.linspace(0.5, 1.0, channel_count)
                variation = np.array([-0.03, -0.01, 0.01, 0.03])[:, None, None]
                x = (
                    0.5
                    + 0.2j
                    + variation * (1 + 0.5j) * weights[None, None, :] * np.ones((1, 2, 1))
                )
                data = estimate(diagonal_fixture(self.root, x))
                np.testing.assert_allclose(
                    data.values["escape_se"][0, 0], deletion_error(x, escape), rtol=1e-13
                )

    def test_invalid_summary_shapes_and_covariance_are_rejected(self):
        run = saved(self.root)
        data = estimate(run)
        for shape in ((3, 3), (2, 3), (2, 1, 3, 1)):
            altered = replace(
                data,
                values=data.values | dict(T=np.zeros(shape)),
                calculation_digest=None,
            )
            with self.assertRaises(ValueError):
                api.attach(run, altered)
        for values in (np.zeros((3, 2)), np.full(3, np.nan)):
            with self.assertRaises(ValueError):
                deficit(values)
        with self.assertRaises(ValueError):
            project_realization_cross_products(
                np.array([[1.0, 2.0, 1.0]]), np.array([[1.0, -1.0]])
            )
        np.testing.assert_array_equal(
            project_realization_cross_products(
                np.array([[1.0, 1.0 + np.finfo(float).eps, 1.0]]), np.array([[1.0, -1.0]])
            ),
            [0.0],
        )
