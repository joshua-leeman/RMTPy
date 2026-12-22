import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from rmtpy import api
from rmtpy.coordinates import distinct_gaps
from rmtpy.ensembles import GOE, GSE, Poisson
from rmtpy.power import (
    Window,
    estimate_power,
    level_weights,
    trace_amplitude,
    window_spec,
)
from rmtpy.theory.spectra import uniform_window, unit_plateau
from rmtpy.universal import cdo_depolarization_parameter


def form_factor_moments(
    samples: tuple[np.ndarray[tuple[int], np.dtype[np.floating]], ...],
    *,
    times: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.complexfloating]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
]:
    first_moment = np.zeros(len(times), dtype=np.complex128)
    second_moment = np.zeros(len(times), dtype=np.float64)
    single_realiz_form_factor = np.zeros(len(times), dtype=np.float64)
    for index, sample in enumerate(samples):
        contribution = np.sum(np.exp(-1j * np.outer(sample, times)), axis=0) / len(sample)
        first_moment += contribution
        second_moment += np.abs(contribution) ** 2
        if index == 0:
            single_realiz_form_factor[:] = np.abs(contribution) ** 2
    return (first_moment, second_moment, single_realiz_form_factor)


class SpectralSamplingTests(unittest.TestCase):
    def setUp(self):
        self.store = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_rows(self, ensemble, count=8):
        plan = api.plan(
            ensemble,
            "spectra",
            sequence=ensemble.sequence,
            measurements=dict(fields=("energies",), coordinate="raw"),
        )
        return api.save(
            api.sample(plan, indices=range(1, count + 1), workers=1), store=self.store
        )

    def test_poisson_gse_statistics_account_for_kramers_degeneracy(self):
        ensemble = Poisson(num_majoranas=8, eigvec_ensemble_flag="GSE", seed=314159)
        rows = self.run_rows(ensemble, 2)
        samples = np.stack([x.copy() for x in ensemble.eigvals_stream((1, 2))])
        np.testing.assert_array_equal(rows.energies, samples)
        gaps = np.diff(samples[:, ::2], axis=1)
        self.assertTrue(np.all(gaps > 0))
        for name, values in [
            ("distinct_gaps", gaps),
            ("state_spacings", np.repeat(gaps / 2, 2, axis=1)),
        ]:
            hist = api.histogram(rows, quantity=name, edges=np.linspace(0, 20, 51))
            np.testing.assert_array_equal(
                hist.counts, [np.histogram(x, hist.edges)[0] for x in values]
            )
            self.assertEqual(hist.counts.sum(), values.size)
        times = np.array([0.0, 0.1, 1.0, 9.0])
        power = api.estimate(
            rows,
            statistic=dict(kind="power", times=times, window=None),
            uncertainty="delete_draw",
        )
        np.testing.assert_allclose(
            power.ordinary,
            np.mean(
                abs(np.exp(-1j * samples[:, :, None] * times).mean(axis=1)) ** 2, axis=0
            ),
        )

    def test_seeded_accumulation_unfolding_and_finalization_match_control(self):
        ensemble = GOE(num_majoranas=8, seed=314159, max_spectral_polynomial_degree=2)
        observed = []
        samples = np.stack(
            [x.copy() for x in ensemble.eigvals_stream((1, 2), observe=observed.append)]
        )
        rows = self.run_rows(ensemble, 2)
        np.testing.assert_array_equal(rows.energies, samples)
        self.assertEqual(
            [row.fingerprint for row in rows.rows],
            [item.fingerprint for item in observed],
        )
        grid = np.linspace(-12, 12, 49)
        coeff = api.coefficient_statistics(rows, degree=2, grid=grid)
        model = ensemble.spectral_density
        values = np.stack([model.compute_variate_coeffs(x) for x in samples])
        np.testing.assert_allclose(coeff.values, values)
        np.testing.assert_allclose(coeff.mean, values.mean(axis=0))
        np.testing.assert_allclose(coeff.spread, values.std(axis=0, ddof=1))
        np.testing.assert_allclose(coeff.se, values.std(axis=0, ddof=1) / np.sqrt(2))
        np.testing.assert_allclose(
            coeff.mean_profile,
            np.mean([model.variate_pdf(grid, sample=x) for x in samples], axis=0),
        )
        for index in (1, 2):
            hist = api.histogram(
                rows, edges=grid, quantity="coefficient", coefficient=index
            )
            np.testing.assert_array_equal(
                hist.counts.sum(axis=0), np.histogram(values[:, index], grid)[0]
            )
        for name, x in (
            ("levels", samples),
            ("state_spacings", np.diff(samples, axis=1)),
        ):
            hist = api.histogram(rows, edges=grid, quantity=name)
            np.testing.assert_array_equal(
                hist.counts, [np.histogram(y, grid)[0] for y in x]
            )
            np.testing.assert_allclose(
                hist.density, np.histogram(x, grid, density=True)[0]
            )
        times = np.array([0.0, 0.1, 0.5, 1.0, 3.0])
        power = api.estimate(
            rows,
            statistic=dict(kind="power", times=times, window=None, single=0),
            uncertainty="delete_draw",
        )
        first, second, single = form_factor_moments(tuple(samples), times=times)
        np.testing.assert_allclose(power.ordinary, second / 2)
        np.testing.assert_allclose(
            power.connected, 2 * (power.ordinary - abs(first / 2) ** 2), atol=1e-15
        )
        np.testing.assert_allclose(power.extra["single"], single)
        for degree in (None, 1, 2):
            mapping = dict(coordinate="fit" if degree else "ensemble", degree=degree)
            hist = api.histogram(rows, edges=grid, **mapping)
            for levels, diagnostic in zip(samples, hist.details["maps"], strict=True):
                if diagnostic["coordinates"] is None:
                    self.assertTrue(np.any(abs(levels) > 8))
                    continue
                expansion = model.compute_variate_coeffs(levels)
                expansion[(degree or 0) + 1 :] = 0

                def integrand(x, coefficients=expansion):
                    return 8 * model.variate_pdf(np.array([x]), coeffs=coefficients)[0]

                expected = [quad(integrand, 0, x)[0] for x in levels]
                np.testing.assert_allclose(diagnostic["coordinates"], expected, atol=3e-7)

    def test_indexed_maps_windows_common_membership_and_reopen(self):
        rows = self.run_rows(GSE(num_majoranas=8, seed=231))
        times = [0.3, 0.0, 1.0, 0.2, 4.0]
        hard = dict(kind="hard", left=-1.0, right=2.0, closed=True)
        gaussian = dict(kind="gaussian", center=0.25, width=1.25)
        fit = dict(kind="power", times=times, window=None, coordinate="fit", degree=1)
        result = api.estimate(rows, statistic=fit, uncertainty="delete_draw")
        eligible = [i for i, why in enumerate(result.details["excluded"]) if not why]
        self.assertGreaterEqual(len(eligible), 3)
        for coordinate in ("raw", "ensemble", "fit"):
            for window in (None, hard, gaussian):
                options = dict(
                    fit,
                    coordinate=coordinate,
                    degree=1 if coordinate == "fit" else None,
                    window=window,
                    eligible=eligible,
                    single=eligible[0],
                )
                power = api.estimate(rows, statistic=options, uncertainty="delete_draw")
                self.assertEqual(power.retained, len(eligible))
                loaded = api.load(api.attach(rows, power), store=self.store)
                self.assertEqual(loaded.details, power.details)
                for name, values in power.payload.items():
                    np.testing.assert_array_equal(loaded.payload[name], values)
                hist = api.histogram(
                    rows,
                    edges=[-1, 0, 1],
                    coordinate=coordinate,
                    degree=options["degree"],
                    eligible=eligible,
                )
                np.testing.assert_array_equal(
                    hist.counts.sum(axis=1) + hist.underflow + hist.overflow,
                    np.full(len(eligible), 8),
                )
                np.testing.assert_allclose(
                    hist.se, hist.counts.std(axis=0, ddof=1) / 8 / np.sqrt(len(eligible))
                )
                if window is None:
                    self.assertEqual(power.ordinary[1], 1.0)
                    self.assertEqual(power.connected[1], 0.0)
                    levels = (
                        rows.energies[eligible[0]]
                        if coordinate == "raw"
                        else np.asarray(hist.details["maps"][eligible[0]]["coordinates"])
                    )
                    np.testing.assert_allclose(
                        power.extra["single"],
                        abs(np.exp(-1j * levels[:, None] * times).mean(axis=0)) ** 2,
                    )
        prediction = api.predict(
            rows, model=dict(law="bulk", times=[0.0001, 2.0]), reference=None
        )
        self.assertGreater(prediction.ordinary[0], 1.0)
        self.assertTrue(np.isnan(prediction.connected[1]))
        with self.assertRaises(ValueError):
            api.predict(
                rows,
                model=dict(law="bulk", times=times, coordinate="fit"),
                reference=None,
            )

    def test_one_exact_doublet_has_zero_ordinary_error(self):
        rows = self.run_rows(GSE(num_majoranas=4, seed=123))
        power = api.estimate(
            rows,
            statistic=dict(kind="power", times=[0.3, 1.0, 3.0], window=None, single=2),
            uncertainty="delete_draw",
        )
        np.testing.assert_array_equal(power.ordinary, np.ones(3))
        np.testing.assert_array_equal(power.extra["single"], np.ones(3))
        np.testing.assert_array_equal(power.ordinary_se, np.zeros(3))
        self.assertTrue(np.any(power.connected > 0))

    def test_histogram_edges_and_external_arrays(self):
        rows = self.run_rows(Poisson(num_majoranas=8, seed=12))
        edges = rows.energies[0, [0, 2, -1]]
        hist = api.histogram(rows, edges=edges)
        self.assertEqual(hist.overflow[0], 1)
        self.assertEqual(hist.underflow[0], 0)
        np.testing.assert_array_equal(hist.counts[0], [2, 5])
        self.assertLess(hist.density @ np.diff(edges), 1)
        conditional = api.histogram(rows, edges=edges, conditional=True)
        self.assertAlmostEqual(conditional.density @ np.diff(edges), 1.0)
        for data in [hist, api.coefficient_statistics(rows, degree=2, grid=edges)]:
            path = self.store / "external.npz"
            data.export(path)
            with np.load(path, allow_pickle=False) as archive:
                for name, array in vars(data).items():
                    if name != "details":
                        np.testing.assert_array_equal(array, archive[name])


def kernel(x, times, window):
    rows = (
        None
        if window is None
        else [
            Window(np.full(len(row), 0.3), 0.0)
            if window == "constant"
            else level_weights(row, window=window)
            for row in x
        ]
    )
    z = np.stack(
        [
            trace_amplitude(
                row,
                times=times,
                window=None if rows is None else rows[i],
                multiplicity=2,
                widths=None,
            )
            for i, row in enumerate(x)
        ]
    )
    return estimate_power(
        z, dimension=x.shape[1], multiplicity=2, window=rows, uncertainty="delete_draw"
    )


class WindowTests(unittest.TestCase):
    x = np.repeat(
        [
            [-2.0, 0.0, 1.0],
            [-3.0, -1.0, 2.0],
            [-1.0, 1.0, 4.0],
            [-2.0, 2.0, 3.0],
            [0.0, 1.0, 3.0],
        ],
        2,
        axis=1,
    )
    times = np.array([0.0, 0.3, 1.0, 2.0, 4.0])

    def test_inclusive_endpoints_empty_draw_and_sparse_deletions(self):
        np.testing.assert_array_equal(distinct_gaps(self.x[0], multiplicity=2), [2, 1])
        hard = dict(kind="hard", left=-1.0, right=2.0, closed=True)
        powers = kernel(self.x, self.times, hard)
        np.testing.assert_allclose(
            [powers.ordinary[0], powers.connected[0]], [0.3148148148, 0.0185185185]
        )
        narrow = dict(kind="hard", left=-1.5, right=1.5, closed=False)
        powers = kernel(self.x, self.times, narrow)
        np.testing.assert_allclose(
            [powers.ordinary[0], powers.connected[0]], [13 / 42, 2 / 21]
        )
        sparse = dict(kind="hard", left=3.5, right=4.5, closed=True)
        powers = kernel(self.x, self.times, sparse)
        for quantity in ("ordinary", "connected"):
            self.assertTrue(np.isfinite(getattr(powers, quantity)).all())
            self.assertTrue(np.isnan(getattr(powers, quantity + "_se")).all())
        empty = kernel(self.x, self.times, dict(sparse, left=4.1))
        self.assertTrue(np.isnan(empty.ordinary).all())
        for n in (1, 2):
            power = kernel(self.x[:n], self.times, hard)
            self.assertEqual(np.isfinite(power.connected).all(), n >= 2)
            self.assertEqual(np.isfinite(power.ordinary_se).all(), n >= 2)
            self.assertTrue(np.isnan(power.connected_se).all())

    def test_gaussian_dominant_row_against_literal_recentered_deletions(self):
        for width in (0.17, 0.02, 1.25):
            rows = self.x[:3]
            power = kernel(
                rows, self.times, dict(kind="gaussian", center=0.0, width=width)
            )

            def direct(levels, b=width):
                logs = -0.5 * (levels / b) ** 2
                w = np.exp(logs - logs.max())
                z = (w[:, :, None] * np.exp(-0.5j * levels[:, :, None] * self.times)).sum(
                    axis=1
                )
                return np.array(
                    [(abs(z) ** 2).mean(axis=0), abs(z[0] - z[1]) ** 2 / 2]
                ) / (12 * (w**2).sum(axis=1).mean())

            deletions = np.stack([direct(np.delete(rows, k, axis=0)) for k in range(3)])
            np.testing.assert_allclose(
                [power.ordinary_se, power.connected_se],
                np.sqrt(2) * deletions.std(axis=0),
                atol=1e-14,
            )
        for width in (0, -1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                window_spec(dict(kind="gaussian", center=1.0, width=width))

    def test_constant_window_scales_both_powers_and_errors(self):
        complete = kernel(self.x, self.times / 2, None)
        explicit = kernel(
            np.concatenate([self.x[2:], self.x[:2]]), self.times, "constant"
        )
        for name in ("ordinary", "connected", "ordinary_se", "connected_se"):
            np.testing.assert_allclose(
                getattr(explicit, name) * 2, getattr(complete, name), atol=2e-15
            )
        times = 2 * np.pi * np.arange(32) / 32
        self.assertAlmostEqual(kernel(self.x, times, None).ordinary.mean(), 2 / 6)
        self.assertAlmostEqual(
            kernel(self.x, 2 * times, "constant").ordinary.mean(), 1 / 6
        )

    def test_analytical_windowed_uniform_blocks(self):
        for g in (1, 2):
            window = dict(kind="gaussian", center=-0.6, width=0.7)
            ordinary, connected = uniform_window(
                self.times, dimension=6, multiplicity=g, radius=2.0, window=window
            )
            nodes, weights = np.polynomial.legendre.leggauss(64)
            levels = 2 * nodes
            w = np.exp(-0.5 * ((levels + 0.6) / 0.7) ** 2)
            mean = (weights * w / 2) @ np.exp(-1j * levels[:, None] * self.times / g)
            diagonal = (weights / 2) @ (w * w)
            np.testing.assert_allclose(
                connected, (diagonal - abs(mean) ** 2) / (6 * diagonal)
            )
            np.testing.assert_allclose(
                ordinary - connected, abs(mean) ** 2 / (g * diagonal)
            )

    def test_unit_plateau_and_scalar_restrictions(self):
        np.testing.assert_allclose(
            unit_plateau(np.array([0, 0.5, 1, 2, 3]), dyson_index=4),
            [0, (2 + np.log(2)) / 8, np.nan, 1, 1],
        )
        for beta in (0, 4):
            with self.assertRaises(ValueError):
                cdo_depolarization_parameter(
                    dimension=8, dyson_index=beta, cdo_form_factor=np.array([1.0])
                )
