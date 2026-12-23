import tempfile
import unittest

import numpy as np

from rmtpy import api
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
)
from tests.resonance_support import estimate, saved, scale
from tests.support import (
    build_compound,
)


def histogram2d_counts(
    x_values: np.ndarray[tuple[int], np.dtype[np.floating]],
    y_values: np.ndarray[tuple[int], np.dtype[np.floating]],
    *,
    histogram: ComplexEnergyHistogram,
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    counts = np.zeros_like(histogram.counts)
    x_indices = np.searchsorted(histogram.x_bins, x_values, side="right") - 1
    y_indices = np.searchsorted(histogram.y_bins, y_values, side="right") - 1
    valid = (
        (x_indices >= 0)
        & (x_indices < counts.shape[0])
        & (y_indices >= 0)
        & (y_indices < counts.shape[1])
    )
    np.add.at(counts, (x_indices[valid], y_indices[valid]), 1)
    return counts


class ResonanceSamplingTests(unittest.TestCase):
    def test_poles_are_accumulated_and_finalized_in_raw_and_weight_buffers(self):
        from scipy.interpolate import PchipInterpolator

        with tempfile.TemporaryDirectory() as root:
            run = saved(root, indices=(1,))
            poles = run.rows[0].poles[0]
            axis = np.array([0.0, 1.0])
            powers = estimate(run, "open_powers", times=axis, window=None)
            for i, values in enumerate((poles.real, poles)):
                expected = abs(np.exp(-1j * values[:, None] * axis).mean(0)) ** 2
                np.testing.assert_allclose(powers.values["ordinary"][0, i], expected)
                self.assertTrue(np.isnan(powers.values["connected"][0, i]).all())
                np.testing.assert_array_equal(powers.values["plugin"][0, i], 0.0)
            ref = scale(run)
            key = api.attach(run, ref)
            local = PchipInterpolator(
                ref.times, ref.values["weisskopf"], extrapolate=False
            )
            x = poles.real
            w = -2 * poles.imag
            e = build_compound().ensemble
            y = w * e.dimension * e.spectral_density.weight_pdf(x)
            for name, expected, options in (
                ("centers", x, {}),
                ("gaps", np.diff(x), {}),
                ("widths", w, {}),
                ("widths", y / local(x), dict(normalization=key)),
            ):
                data = api.histogram(
                    run,
                    observable=name,
                    opening=0,
                    edges=np.linspace(-10.0, 10.0, 201),
                    **options,
                )
                v = data.values
                np.testing.assert_equal(
                    v["counts"], np.histogram(expected, v["edges"])[0]
                )
                np.testing.assert_allclose(
                    v["density"] * np.diff(v["edges"]), v["counts"] / len(expected)
                )
            z = estimate(
                run,
                "complex_histogram",
                edges=np.linspace(-1.2, 1.2, 41),
                width_edges=np.geomspace(1e-8, 1e8, 41),
            )
            a = z.values
            np.testing.assert_equal(
                a["counts"],
                np.histogram2d(
                    x / e.spectral_radius, y, bins=[a["edges"], a["width_edges"]]
                )[0],
            )
            self.assertAlmostEqual(a["conditional_mass"].sum(), 1.0)

    def test_seeded_sampling_and_unfolding_match_control(self):
        c = build_compound(max_degree=2, seed=314159)
        with tempfile.TemporaryDirectory() as root:
            run = saved(root, compound=c, indices=(1, 2))
            expected = []
            for i, row in enumerate(run.rows, 1):
                h = c.generate_effective_hamiltonian(index=i)
                p = np.linalg.eigvals(h)
                np.testing.assert_allclose(row.poles[0], np.sort_complex(p))
                expected.append(
                    c.resonance_density.compute_variate_coeffs(np.sort(p.real))
                )
            for k in (1, 2):
                coeff = api.coefficient_statistics(
                    run, opening=0, degree=k, edges=np.linspace(-3, 3, 51)
                )
                self.assertAlmostEqual(
                    coeff.values["mean"][0], np.mean(expected, axis=0)[k]
                )
            for coordinate, degree in (("ensemble", None), ("fit", 1), ("fit", 2)):
                for window in (None, dict(kind="gaussian", center=0.0, width=0.4)):
                    times = np.array([0.0, 0.25, 1.0])
                    curve = estimate(
                        run,
                        "open_powers",
                        times=times,
                        coordinate=coordinate,
                        degree=degree,
                        window=window,
                    )
                    info = curve.details["openings"][0]
                    xs = [
                        np.array(m["coordinates"])
                        for m, reason in zip(info["maps"], info["excluded"], strict=True)
                        if reason is None
                    ]
                    if not xs:
                        self.assertTrue(np.isnan(curve.values["ordinary"]).all())
                        continue
                    x = np.stack(xs)
                    weights = (
                        np.ones_like(x)
                        if window is None
                        else np.exp(-0.5 * (x / 0.4) ** 2)
                    )
                    z = (weights[:, :, None] * np.exp(-1j * x[:, :, None] * times)).sum(1)
                    denominator = (
                        4 if window is None else 2 * np.sum(weights**2, axis=1).mean()
                    )
                    np.testing.assert_allclose(
                        curve.values["ordinary"][0, 0],
                        np.mean(abs(z) ** 2, axis=0) / denominator,
                        atol=1e-14,
                    )
                    if len(xs) > 1:
                        np.testing.assert_allclose(
                            curve.values["connected"][0, 0],
                            z.var(0, ddof=1) / denominator,
                            atol=1e-14,
                        )
                    self.assertTrue(np.isnan(curve.values["ordinary"][0, 1]).all())
