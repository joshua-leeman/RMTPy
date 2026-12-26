import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

from rmtpy import api
from rmtpy.delay_coordinates import unfold
from rmtpy.families.delay_statistics import modes
from rmtpy.theory.delays import _scaled_delay_support, time_delay_pdf
from tests import delay_views as delay
from tests.support import PlotTestCase, no_sampling


class CollisionSamplingTests(unittest.TestCase):
    def test_complex_eigenvectors_mix_physical_channels_before_unfolding(self):
        T = np.array([[0.2, 0.8], [0.4, 0.9]])
        vectors = np.array(
            [
                [[np.sqrt(0.8), np.sqrt(0.2)], [1j * np.sqrt(0.2), -1j * np.sqrt(0.8)]],
                [[1, 1j], [1j, 1]],
            ],
            complex,
        )
        vectors[1] /= np.sqrt(2)
        q = np.array([[2.0, 7.0], [3.0, 11.0]])
        matrices = np.einsum("eab,eb,ecb->eac", vectors, q, vectors.conj())
        expected = q / np.einsum("eab,ea->eb", abs(vectors) ** 2, T)
        for matrix, t, values in zip(matrices, T, expected, strict=True):
            np.testing.assert_allclose(modes(matrix, transmission=t)["adjusted"], values)
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, energies=[0.0, 0.1])
            raw = delay.estimate(run, "adjusted", transmission=T[None]).values
            mapped = delay.estimate(
                run, "adjusted", transmission=T[None], coordinate="ensemble"
            ).values
            from rmtpy.plans import ensemble_for

            density = ensemble_for(run.plan.generation).spectral_density
            grid = np.array(run.plan.energies)[:, None]

            def transform(x):
                return unfold(
                    x,
                    energies=grid,
                    cdf=density.weight_cdf,
                    support=density.support,
                    dimension=run.plan.dimension,
                )

            denominator = np.einsum("nmeja,ea->nmej", raw["weights"], T)
            np.testing.assert_allclose(raw["samples"], raw["proper"] / denominator)
            actual = transform(raw["samples"])
            np.testing.assert_allclose(mapped["samples"], actual)
            self.assertTrue(
                np.any(abs(actual - transform(raw["proper"]) / denominator) > 1.0e-6)
            )
            self.assertTrue((raw["counts"].sum(axis=-1) == 8).all())

    def test_uniform_scalar_and_array_couplings_use_eigenvalues_only(self):
        for amplitudes in ([0.5, 0.5], [0.3, 0.8]):
            with tempfile.TemporaryDirectory() as root:
                run = delay.saved(root, contacts=np.eye(8, 2) * amplitudes)
                with patch(
                    "numpy.linalg.eigh",
                    side_effect=AssertionError("Eigenvectors requested"),
                ):
                    adjusted = delay.estimate(
                        run, "adjusted", transmission=[[[0.25, 0.25]]]
                    )
                np.testing.assert_allclose(
                    adjusted.values["mean"], delay.estimate(run).values["mean"] / 0.25
                )
                self.assertNotIn("basis", adjusted.values)
                unequal = delay.estimate(run, "adjusted", transmission=[[[0.25, 1.0]]])
                self.assertIn("basis", unequal.values)
                self.assertFalse(
                    np.allclose(
                        unequal.values["adjusted"], unequal.values["proper"] / 0.625
                    )
                )

    def test_closed_channel_divisions_reject_samples_without_losing_accounting(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, contacts=np.eye(8, 2) * [0, 0.5], indices=[1])
            data = delay.estimate(run, "adjusted", transmission=[[[0.0, 0.5]]]).values
            self.assertEqual(data["counts"].sum(), 1)
            self.assertEqual(data["rejected"].item(), 1)
            self.assertAlmostEqual(data["mean"].item(), 2 * data["proper"][0, 0, 0, 1])


class CollisionGridTests(unittest.TestCase):
    def test_logarithmic_ranges_and_tail_inclusive_means(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            for observable, options in (
                ("proper", {}),
                ("adjusted", dict(transmission=[[[0.5, 0.5]]])),
            ):
                for coordinate, degree in (("raw", None), ("ensemble", None), ("fit", 1)):
                    result = delay.estimate(
                        run,
                        observable,
                        coordinate=coordinate,
                        degree=degree,
                        edges=np.geomspace(1.0e-8, 1.0e-5, 9),
                        **options,
                    )
                    data = result.values
                    self.assertGreater(data["counts"][0, 0, -1], 0)
                    self.assertGreater(data["mean"].item(), data["edges"][-1])
                    self.assertEqual(data["counts"].sum() + data["rejected"].item(), 8)
                    self.assertAlmostEqual(
                        data["mean"].item(), np.nanmean(data["samples"])
                    )

    def test_unavailable_references_reject_collision_times(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, multipliers=[0.0], energies=[0.0, 100.0])
            for coordinate in ("raw", "ensemble"):
                data = delay.estimate(
                    run,
                    "adjusted",
                    transmission=np.zeros((1, 2, 2)),
                    coordinate=coordinate,
                ).values
                np.testing.assert_array_equal(data["rejected"], 8)
                self.assertTrue(np.isnan(data["mean"]).all())
                self.assertTrue(np.isnan(data["reference"]).all())

    def test_round_trip_and_pooling_use_saved_theory(self):
        with tempfile.TemporaryDirectory() as root:
            runs = [
                delay.saved(
                    root, indices=idx, energies=[0.1, 0.0], multipliers=[0.5, 1.0]
                )
                for idx in ([1], [2, 3, 4])
            ]
            estimates = [
                delay.reopen(r, delay.estimate(r, "adjusted", transmission="semicircle"))
                for r in runs
            ]
            a, b = estimates
            with (
                no_sampling(),
                patch(
                    "rmtpy.delay_coordinates.predict_contacts", side_effect=AssertionError
                ),
            ):
                pooled = api.save(api.pool(runs[::-1]), store=root)
                data = delay.reopen(
                    pooled, delay.estimate(pooled, "adjusted", transmission=a.values["T"])
                ).values
            np.testing.assert_array_equal(
                data["counts"], a.values["counts"] + b.values["counts"]
            )
            np.testing.assert_allclose(
                data["mean"], (a.values["mean"] + 3 * b.values["mean"]) / 4
            )
            np.testing.assert_allclose(data["reference"], a.values["reference"])
            np.testing.assert_array_equal(data["retained"], 4)

    def test_fresh_runs_retain_packed_q_and_rebin_without_sampling(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(
                root, indices=[1], energies=[0.0, 0.1], multipliers=[0.5, 1.0]
            )
            directory = Path(root) / "objects" / run.id
            self.assertEqual(
                {p.name for p in directory.glob("*.npy")},
                {
                    "energies.npy",
                    "evidence.npy",
                    "packed.npy",
                    "index.npy",
                    "valid.npy",
                    "sequence.npy",
                },
            )
            q = np.load(directory / "packed.npy", allow_pickle=False)
            self.assertEqual(q.shape, (1, 2, 2, 4))
            np.testing.assert_array_equal(q, run.packed)
            with no_sampling():
                for k in (4, 16):
                    data = delay.estimate(
                        run, edges=np.geomspace(0.01, 100, k + 1)
                    ).values
                    self.assertEqual(data["density"].shape, (2, 2, k))
                    np.testing.assert_array_equal(data["counts"].sum(axis=-1), 2)


class Equation16Tests(unittest.TestCase):
    def test_weak_transmission_at_the_depressed_cubic_and_both_edges(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, contacts=np.eye(8, 3), indices=[1])
            for t in (2.0**-29, 2.0**-32, 2.0**-43):
                g = 2 / t - 1
                s = 2 * g
                y = brentq(lambda u, s=s: u**3 + u - s, 0, 2 * np.cbrt(s))
                expected = np.sqrt(1 + 0.75 * y**2) / (np.pi * s**2)
                lower, upper = _scaled_delay_support(t)
                self.assertGreater(upper, s)
                probes = np.array(
                    [
                        np.nextafter(lower, 0),
                        lower,
                        np.nextafter(lower, upper),
                        s,
                        np.nextafter(upper, lower),
                        upper,
                        np.nextafter(upper, np.inf),
                    ]
                )
                x = 2 * np.unique(np.r_[probes, probes / t])
                curve = delay.prediction(
                    run, x=x, spacing=2 * np.pi / 6, transmission=[[[t / 2, t, 1.5 * t]]]
                )
                values = delay.reopen(run, curve).values
                for j, (name, factor) in enumerate((("proper", 1), ("adjusted", t))):
                    indices = np.searchsorted(x, 2 * probes / factor)
                    pdf = values[name][0, 0, indices]
                    np.testing.assert_array_equal(pdf[[0, 1, 5, 6]], 0)
                    self.assertTrue(np.all(pdf[2:5] > 0))
                    np.testing.assert_allclose(pdf[3], expected * factor / 2, rtol=2e-13)
                    np.testing.assert_array_equal(
                        values["edge_x"][0, 0, j, :, 0], 2 * probes[[1, 5]] / factor
                    )
                    self.assertTrue(np.all(values["edge_pdf"][0, 0, j, :, 1:] > 0))

    def test_moments_resolve_the_weak_transmission_upper_edge(self):
        nodes, weights = np.polynomial.legendre.leggauss(96)
        for t in (1.0, 0.35, 2.0**-27, 2.0**-39, 0.73 * 2.0**-44):
            lower, upper = _scaled_delay_support(t)
            g = 2 / t - 1
            width = np.cbrt(g)
            a = np.sqrt(np.log(g / lower))
            b = np.sqrt(np.log1p((upper - g) / width))
            u, v = a * (nodes + 1) / 2, b * (nodes + 1) / 2
            left = lower * np.exp(u**2)
            right = upper - width * np.expm1(v**2)
            s = np.r_[left, right]
            ds = np.r_[weights * a * u * left, weights * b * v * width * np.exp(v**2)]
            pdf = time_delay_pdf(
                s, num_open_channels=1, heisenberg_time=1, transmission=t
            )
            self.assertTrue(np.all(pdf > 0))
            moments = [ds @ (pdf * s**n) for n in range(3)]
            np.testing.assert_allclose(moments, (1, 1, 2 / t), rtol=2e-10)

    def test_normalization_moments_and_ideal_recovery(self):
        for transmission in (1.0, 0.33, 0.04, 0.001):
            g = 2 / transmission - 1

            def discriminant(s, g=g):
                return (
                    -(s**4)
                    + 6 * g * s**3
                    + (11 - 12 * g * g) * s * s
                    + 8 * g * (g * g - 1) * s
                    + 1
                    - g * g
                )

            if transmission == 1:
                lower, upper = 3 - np.sqrt(8), 3 + np.sqrt(8)
            else:
                lower = brentq(discriminant, 1 / (64 * g), 1.0)
                upper = brentq(discriminant, 1.0, 16 * g)

            def density(s, transmission=transmission):
                return float(
                    time_delay_pdf(
                        np.array([s]),
                        num_open_channels=1,
                        heisenberg_time=1,
                        transmission=transmission,
                    )[0]
                )

            moments = [
                quad(
                    lambda x, n=n: np.exp((n + 1) * x) * density(np.exp(x)),
                    np.log(lower),
                    np.log(upper),
                    epsabs=1e-8,
                )[0]
                for n in (0, 1, 2)
            ]
            np.testing.assert_allclose(
                moments, (1, 1, 2 / transmission), rtol=2e-7, atol=1e-8
            )
            np.testing.assert_allclose([density(lower * 0.99), density(upper * 1.01)], 0)
            points = np.geomspace(lower * 1.001, upper * 0.999, 60)
            self.assertTrue(
                np.all(
                    time_delay_pdf(
                        points,
                        num_open_channels=1,
                        heisenberg_time=1,
                        transmission=transmission,
                    )
                    >= 0
                )
            )
        points = np.geomspace(0.01, 10, 200)
        expected = time_delay_pdf(points, num_open_channels=1, heisenberg_time=1)
        actual = np.array(
            [max(np.roots([1, 2 - s, 1, s]).imag) / (np.pi * s * s) for s in points]
        )
        np.testing.assert_allclose(actual, expected, atol=5e-13)

    def test_invalid_transmission_and_nonpositive_times(self):
        for transmission in (0, -1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                time_delay_pdf(
                    np.array([1.0]),
                    num_open_channels=2,
                    heisenberg_time=1,
                    transmission=transmission,
                )
        np.testing.assert_array_equal(
            time_delay_pdf(
                np.array([-1.0, 0.0, np.nan]),
                num_open_channels=2,
                heisenberg_time=1,
                transmission=0.3,
            ),
            0,
        )


class CollisionPlotTests(PlotTestCase):
    def test_saved_pdf_uses_mean_transmission_and_collision_jacobian(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            for coordinate in ("raw", "ensemble"):
                comparison = delay.reopen(
                    run, delay.prediction(run, coordinate=coordinate)
                )
                for observable in ("proper", "adjusted"):
                    options = (
                        dict(transmission="semicircle")
                        if observable == "adjusted"
                        else {}
                    )
                    view = delay.reopen(
                        run,
                        delay.estimate(run, observable, coordinate=coordinate, **options),
                    )
                    with (
                        no_sampling(),
                        patch(
                            "rmtpy.theory.delays.time_delay_pdf",
                            side_effect=AssertionError,
                        ),
                        patch(
                            "rmtpy.delay_coordinates.predict_contacts",
                            side_effect=AssertionError,
                        ),
                    ):
                        fig = delay.figure(
                            api.load(view.id, store=root),
                            api.load(comparison.id, store=root),
                        )
                        fig.canvas.draw()
                    top, bottom = fig.axes
                    self.assertEqual(top.get_yscale(), "linear")
                    self.assertEqual(bottom.get_yscale(), "log")
                    self.assertEqual(
                        bottom.get_xlabel(),
                        r"$t / t_0$" if coordinate == "raw" else r"$\tau / \tau_0$",
                    )
                    transmission = float(np.mean(comparison.values["T"]))
                    self.assertNotEqual(*comparison.values["T"][0, 0])
                    factor = transmission if observable == "adjusted" else 1.0
                    symbol = "t" if coordinate == "raw" else r"\tau"
                    for ax in (top, bottom):
                        self.assertEqual(ax.get_xscale(), "log")
                        curve = next(
                            line
                            for line in ax.lines
                            if line.get_label().startswith(r"Eq.\ (16)")
                        )
                        self.assertIn("mean-transmission approx.", curve.get_label())
                        self.assertIn(
                            curve.get_label(),
                            [t.get_text() for t in top.get_legend().get_texts()],
                        )
                        x = np.asarray(curve.get_xdata())
                        expected = factor * time_delay_pdf(
                            factor * x,
                            num_open_channels=2,
                            heisenberg_time=4.0 if coordinate == "raw" else 2 * np.pi,
                            transmission=transmission,
                        )
                        actual = np.asarray(curve.get_ydata())
                        self.assertTrue((actual > 0).any())
                        np.testing.assert_allclose(
                            actual[actual > 0], expected[actual > 0]
                        )
                        self.assertEqual(ax.lines[-1].get_linestyle(), "-")
                        self.assertTrue(
                            ax.lines[-1]
                            .get_label()
                            .startswith(rf"$\overline{{{symbol}}} / {symbol}_0 =")
                        )
                        self.assertAlmostEqual(
                            ax.lines[-1].get_xdata()[0], view.values["mean"].item()
                        )
                    plt.close(fig)
