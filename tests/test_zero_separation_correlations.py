import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, solves
from rmtpy.inference.connected import covariance
from rmtpy.scattering import VWZ, GUECorrelation
from rmtpy.theory import comparison
from tests.support import PlotTestCase
from tests.transmission_support import PAIRS, draw, estimate, predict, retained, saved


def connected(x, y):
    return np.mean((x - x.mean()) * (y - y.mean()).conj())


class ZeroSeparationStatisticsTests(TestCase):
    def test_covariance_and_errors_match_independent_complex_jackknife(self):
        rng = np.random.default_rng(582)
        samples = rng.normal(size=(2, 13)) + 1j * rng.normal(size=(2, 13))
        x, y = samples
        for a, b in ((x, y), (y, x), (x, x), (1j * y, y)):
            point, error = covariance(a, b)
            assert_allclose(point, connected(a, b) * np.array([13 / 12, 1]))
            for i, factor in enumerate((12 / 11, 1)):
                values = np.array(
                    [
                        factor * connected(np.delete(a, j), np.delete(b, j))
                        for j in range(13)
                    ]
                )
                assert_allclose(
                    error[i],
                    np.sqrt(12) * np.array([values.real.std(), values.imag.std()]),
                    atol=1e-15,
                )
        assert_array_equal(covariance(y, x)[0], covariance(x, y)[0].conj())

    def test_unequal_size_merge_matches_pooled_samples_and_invalidates_theory(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = saved(root, count=3), saved(root, indices=range(4, 11))
            attached = retained(a, predict(a))
            pool = api.save(api.pool([b, a]), store=root)
            direct = estimate(saved(root, count=10))
            for name in ("cov", "cov_se", "retained"):
                assert_array_equal(estimate(pool).values[name], direct.values[name])
            with self.assertRaises(ValueError):
                api.attach(pool, attached)

    def test_insufficient_samples_and_constant_amplitudes(self):
        x = np.full(4, 0.5j)
        self.assertTrue(np.isnan(covariance(x[:1], x[:1])[0][0]))
        self.assertTrue(np.isnan(covariance(x[:2], x[:2])[1][0]).all())
        for result in covariance(x, x):
            assert_array_equal(result, 0)

    def test_validation_and_round_trip_sufficient_statistics(self):
        with tempfile.TemporaryDirectory() as root:
            run = saved(root)
            result = estimate(run)
            reloaded = retained(run, result)
            for key in result.values:
                assert_array_equal(reloaded.values[key], result.values[key])
            with self.assertRaises(ValueError):
                covariance(np.ones(2), np.ones(3))
            with self.assertRaises(ValueError):
                estimate(run, pairs=[(0, 1, 0, 2)])


class ZeroSeparationSimulationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_existing_grids_and_one_scattering_evaluation_per_strength_and_draw(self):
        with (
            patch.object(solves, "reactions", wraps=solves.reactions) as reactions,
            patch.object(solves, "amplitudes", wraps=solves.amplitudes) as matrices,
        ):
            grid = np.linspace(-4.8, 4.8, 27)
            run = saved(self.root, energies=grid, multipliers=(0.5, 1.0))
            self.assertEqual(reactions.call_count, 5)
            self.assertEqual(matrices.call_count, 5 * 2 * 27)
            assert_array_equal(estimate(run).times, grid)
            self.assertFalse(run.amplitudes.flags.writeable)

    def test_theory_reuses_one_all_channel_prediction_and_preserves_phases(self):
        run = saved(self.root)
        with patch.object(
            comparison, "predict_contacts", wraps=comparison.predict_contacts
        ) as solve:
            model = predict(run, zero_gap=True, inner_order=8)
            self.assertEqual(solve.call_count, 1)
        self.assertGreater(abs(model.values["mean"].imag).max(), 0.001)
        assert_allclose(model.values["T"], 1 - abs(model.values["mean"]) ** 2, atol=1e-14)
        self.assertEqual(len(model.details["messages"]), 2)
        self.assertEqual(model.details["accuracy"]["inner_order"], 8)
        self.assertEqual(model.details["accuracy"]["rtol"], 1e-6)
        assert_array_equal(model.values["cov"], retained(run, model).values["cov"])

    def test_theory_is_independent_of_realizations_seed_and_measured_inputs(self):
        a = predict(saved(self.root), zero_gap=True, inner_order=8)
        b = predict(saved(self.root, count=3, seed=123), zero_gap=True, inner_order=8)
        for key in a.values:
            assert_array_equal(a.values[key], b.values[key])

    def test_references_match_standalone_zero_separation_integrals(self):
        run = saved(self.root, energies=np.linspace(-0.75, 0.75, 5))
        data = predict(run, zero_gap=True, inner_order=8)
        for branch, cls in enumerate((VWZ, GUECorrelation)):
            for i in (0, 2, 4):
                model = cls(
                    transmissions=data.values["T"][i],
                    mean_s=data.values["mean"][i],
                    inner_order=8,
                )
                try:
                    direct = model.correlations([0.0], PAIRS, atol=1e-7, rtol=1e-6)
                    for name in (
                        "value",
                        "outer_error",
                        "inner_error_estimate",
                        "accuracy_status",
                        "inner_order_used",
                    ):
                        assert_array_equal(
                            data.values["cov" if name == "value" else name][branch, i],
                            getattr(direct, name)[:, 0],
                        )
                finally:
                    model.clear_cache()

    def test_simulation_round_trip_deferred_completion_and_aggregation(self):
        pool = api.save(
            api.pool([saved(self.root, seed=12), saved(self.root)]), store=self.root
        )
        measured = retained(pool, estimate(pool))
        with patch("rmtpy.sampling.draw", side_effect=AssertionError):
            first = retained(pool, predict(pool, zero_gap=True, inner_order=8))
            again = retained(pool, predict(pool, zero_gap=True, inner_order=8))
            self.assertEqual(first.id, again.id)
            assert_array_equal(estimate(pool).values["cov"], measured.values["cov"])

    def test_required_indices_and_numerical_controls(self):
        for pair in ((1, 2, 3), (-1, 0, 0, 0)):
            with self.assertRaises(ValueError):
                saved(self.root, pairs=(pair,))
        run = saved(self.root)
        for options in (
            dict(inner_order=7),
            dict(atol=0),
            dict(rtol=np.inf),
            dict(absorption=0.1),
        ):
            with self.assertRaises(ValueError):
                predict(run, zero_gap=True, **options)
        with self.assertRaises(ValueError):
            predict(saved(self.root, pairs=()), zero_gap=True)

    def test_nonorthogonal_correlation_basis_is_rejected(self):
        run = saved(self.root, contacts=np.array([[0.3, 0.2], [0.0, 0.7]]))
        self.assertTrue(np.isfinite(estimate(run).values["cov"]).all())
        for law in ("self_consistent", "optical"):
            with self.assertRaisesRegex(ValueError, "orthogonal"):
                predict(run, law, zero_gap=True)
        assert_array_equal(api.load(run.id, store=self.root).amplitudes, run.amplitudes)


class ZeroSeparationPlotTests(PlotTestCase):
    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = saved(self.root)
        self.data = retained(self.run, estimate(self.run))

    def test_real_and_imaginary_plots_use_saved_grids_curves_and_optional_errors(self):
        model = retained(self.run, predict(self.run, zero_gap=True, inner_order=8))
        for part in ("real", "imag"):
            for enabled in (True, False):
                axis = draw(
                    self.data,
                    "cov",
                    [model],
                    index=1,
                    component=part,
                    show_uncertainty=enabled,
                    scale=2.0,
                )
                for k, artist in enumerate(axis.containers):
                    self.assertEqual(artist.has_yerr, enabled)
                    line = artist.lines[0]
                    assert_array_equal(line.get_xdata(), self.data.times)
                    y = 2 * getattr(self.data.values["cov"][k, 0, :, 1], part)
                    assert_array_equal(line.get_ydata(), y)
                    if enabled:
                        se = (
                            self.data.values["cov_se"][k, 0, :, 1, int(part == "imag")]
                            * 2
                        )
                        assert_allclose(
                            np.array(artist.lines[2][0].get_segments())[:, :, 1],
                            np.stack([y - se, y + se], 1),
                        )
                for b in range(2):
                    assert_array_equal(
                        axis.lines[b + 2].get_ydata(),
                        2 * getattr(model.values["cov"][b, :, 1], part),
                    )

    def test_repeated_rendering_preserves_statistics_and_explicit_limits(self):
        before = self.data._digest()
        for _ in range(2):
            axis = draw(self.data, "cov", ylim=(-0.25, 0.25))
            assert_array_equal(axis.get_ylim(), (-0.25, 0.25))
            self.assertEqual(self.data._digest(), before)
        for options in (dict(index=-1), dict(index=3), dict(component="modulus")):
            with self.assertRaises(ValueError):
                draw(self.data, "cov", **options)

    def test_component_paths_pending_theory_and_no_reintegration_when_plotting(self):
        with patch.object(
            comparison, "evaluate_scattering_correlations", side_effect=AssertionError
        ):
            for i in range(len(PAIRS)):
                axis = draw(self.data, "cov", index=i)
                self.assertEqual(len(axis.containers), 2)
                self.assertIn(str(PAIRS[i]), axis.get_ylabel())
                self.assertEqual(len(axis.lines), 2)

    def test_png_output_missing_errors_and_overwrite_protection(self):
        sample = estimate(saved(self.root, count=2))
        axis = draw(sample, "cov")
        self.assertFalse(axis.containers[0].has_yerr)
        self.assertTrue(axis.containers[1].has_yerr)
        path = self.root / "curve.png"
        with path.open("xb") as stream:
            axis.figure.savefig(stream, format="png")
        self.assertGreater(path.stat().st_size, 100)
        with self.assertRaises(FileExistsError):
            api.export(sample, selection="all_series", destination=path)
