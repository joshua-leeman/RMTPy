import unittest
from dataclasses import asdict

import numpy as np

from rmtpy.power import (
    estimate_power,
    level_weights,
    paired_power,
    trace_amplitude,
    trace_pair,
    window_spec,
)

SPECTRA = np.array(
    [
        [-2.0, -0.4, 0.2, 1.1],
        [-1.7, -0.3, 0.8, 2.5],
        [-3.0, -0.9, 0.4, 1.8],
        [-1.2, -0.1, 0.6, 1.7],
    ]
)
TIMES = np.array([0.0, 0.2, 0.9, 1.6, 4.3])


def powers(*parts, times=TIMES, width=None, g=1, tile=2):
    samples = np.concatenate(parts)
    window = window_spec(
        None if width is None else dict(kind="gaussian", center=0, width=width)
    )
    windows = (
        None if window is None else [level_weights(x, window=window) for x in samples]
    )
    if not len(samples):
        return asdict(
            estimate_power(
                np.empty((0, len(times))),
                dimension=samples.shape[1],
                window=windows,
                multiplicity=g,
                uncertainty="delete_draw",
            )
        )
    pieces = []
    for start in range(0, len(times), tile):
        u = times[start : start + tile] / (1 if window is None else g)
        rows = [
            trace_pair(
                x,
                widths=np.zeros_like(x),
                arguments=u,
                window=None if windows is None else windows[i],
            )
            for i, x in enumerate(samples)
        ]
        result = paired_power(
            rows, dimension=samples.shape[1], windows=windows, multiplicity=g, single=0
        )
        pieces.append(result.values)
    return {
        k: np.concatenate([v[k][0] for v in pieces])
        for k in ("ordinary", "connected", "single", "ordinary_se", "connected_se")
    }


def direct_estimates(samples, width, g):
    d = samples.shape[1]
    weights = (
        np.ones_like(samples) if width is None else np.exp(-(samples**2) / (2 * width**2))
    )
    divisor = 1 if width is None else g
    z = np.sum(
        weights[:, :, None] * np.exp(-1j * samples[:, :, None] * (TIMES / divisor)),
        axis=1,
    )
    mass = d * divisor * np.sum(weights**2, axis=1)

    def statistics(indices):
        norm = mass[indices].mean()
        return (
            np.stack(
                (
                    np.mean(abs(z[indices]) ** 2, axis=0),
                    np.var(z[indices], axis=0, ddof=1),
                )
            )
            / norm
        )

    indices = np.arange(len(samples))
    ordinary, connected = statistics(indices)
    deleted = np.stack([statistics(np.delete(indices, i)) for i in indices])
    se, connected_se = np.sqrt((len(indices) - 1) * np.var(deleted, axis=0))
    return dict(
        ordinary=ordinary,
        connected=connected,
        single=abs(z[0]) ** 2 / mass.mean(),
        ordinary_se=se,
        connected_se=connected_se,
    )


class FormFactorStateTests(unittest.TestCase):
    def test_uncertainty_requires_enough_realizations_and_repeated_spectra_have_zero_error(
        self,
    ) -> None:
        levels = np.array([[-0.7, 0.2], [-0.3, 0.8], [-0.9, 0.5]])
        for n in range(4):
            with self.subTest(realization_count=n):
                data = powers(levels[:n], times=TIMES[:4])
                for k, required in (("ordinary_se", 2), ("connected_se", 3)):
                    self.assertEqual(bool(np.isfinite(data[k]).all()), n >= required)
                    if n < required:
                        self.assertTrue(np.isnan(data[k]).all())
        data = powers(np.tile(levels[0], (5, 1)), times=TIMES[:4])
        for k in ("ordinary_se", "connected_se"):
            np.testing.assert_array_equal(data[k], np.zeros(4))

    def test_nearly_identical_amplitudes_and_shifted_merge(self) -> None:
        times = TIMES[1:]
        for perturbation_scale in (1e-6, 1e-9, 1e-12):
            with self.subTest(perturbation_scale=perturbation_scale):
                x = np.array([0.2, 0.8])[None, :] + perturbation_scale * np.arange(7)[
                    :, None
                ] * np.array([1.0, -0.4])
                amplitudes = np.exp(-1j * x[:, :, None] * times).mean(axis=1)
                shifted = amplitudes - amplitudes[0]
                variance = np.var(shifted, axis=0, ddof=1)
                deleted = np.array(
                    [
                        np.var(np.delete(shifted, r, axis=0), axis=0, ddof=1)
                        for r in range(7)
                    ]
                )
                error = np.sqrt(
                    6 / 7 * np.sum((deleted - deleted.mean(axis=0)) ** 2, axis=0)
                )
                for parts in ((x,), (x[:2], x[2:])):
                    traces = np.stack(
                        [
                            trace_amplitude(
                                row, times=times, window=None, multiplicity=1, widths=None
                            )
                            for part in parts
                            for row in part
                        ]
                    )
                    result = estimate_power(
                        traces,
                        dimension=2,
                        window=None,
                        multiplicity=1,
                        uncertainty="delete_draw",
                    )
                    np.testing.assert_allclose(
                        result.connected, variance, rtol=1e-12, atol=0
                    )
                    np.testing.assert_allclose(
                        result.connected_se, error, rtol=1e-12, atol=0
                    )

    def test_updates_invalidate_results_and_keep_summary_memory_bounded(self) -> None:
        before = powers(SPECTRA[:3])
        saved = {name: v.copy() for name, v in before.items()}
        extended = powers(SPECTRA[:3], SPECTRA[3:])
        self.assertFalse(np.array_equal(extended["connected_se"], before["connected_se"]))
        for name, values in before.items():
            np.testing.assert_array_equal(values, saved[name])
            self.assertEqual(values.nbytes, extended[name].nbytes)
            self.assertTrue(np.isfinite(extended[name]).all())

    def test_zero_time_has_deterministic_form_factors(self) -> None:
        data = powers(np.array([[-v, v] for v in (0.2, 0.4, 0.6)]), times=np.zeros(4))
        np.testing.assert_array_equal(data["ordinary"], np.ones(4))
        for k in ("connected", "ordinary_se", "connected_se"):
            np.testing.assert_array_equal(data[k], np.zeros(4))


class FormFactorTests(unittest.TestCase):
    def test_curves_and_errors_match_independent_batch_estimators(self) -> None:
        for width in (None, 0.8):
            for g in (1, 2):
                with self.subTest(width=width, degeneracy=g):
                    x = np.repeat(SPECTRA, g, axis=1)
                    original = x.copy()
                    data = powers(x, width=width, g=g)
                    for name, expected in direct_estimates(x, width, g).items():
                        np.testing.assert_allclose(
                            data[name], expected, rtol=1e-12, atol=1e-14
                        )
                    np.testing.assert_array_equal(x, original)
                    if width is not None:
                        weights = np.exp(-(x**2) / (2 * width**2))
                        z = (
                            weights[:, :, None] * np.exp(-1j * x[:, :, None] * TIMES / g)
                        ).sum(axis=1)
                        per_row = abs(z) ** 2 / (
                            g * x.shape[1] * (weights**2).sum(axis=1)[:, None]
                        )
                        self.assertFalse(
                            np.allclose(data["ordinary"], per_row.mean(axis=0))
                        )

    def test_chunking_and_unequal_merges_preserve_curves_and_errors(self) -> None:
        for width in (None, 0.8):
            for g in (1, 2):
                with self.subTest(width=width, degeneracy=g):
                    x = np.repeat(SPECTRA, g, axis=1)
                    full = powers(x, width=width, g=g, tile=20)
                    short = powers(x[:1], width=width, g=g)
                    self.assertTrue(np.isnan(short["connected_se"]).all())
                    merged = powers(x[:1], x[1:], x[:0], width=width, g=g)
                    for name, expected in direct_estimates(x, width, g).items():
                        np.testing.assert_allclose(
                            merged[name], expected, rtol=1e-12, atol=1e-14
                        )
                        np.testing.assert_array_equal(full[name], merged[name])

    def test_gaussian_limits_small_counts_and_invalid_windows(self) -> None:
        broad = powers(SPECTRA, width=1e9)
        complete = powers(SPECTRA)
        for name in ("ordinary", "connected"):
            np.testing.assert_allclose(broad[name], complete[name], atol=1e-14)
        for n in (0, 1, 2):
            data = powers(SPECTRA[:n], width=0.8)
            self.assertEqual(np.isfinite(data["ordinary_se"]).all(), n >= 2)
            self.assertTrue(np.isnan(data["connected_se"]).all())
            if n < 2:
                self.assertTrue(np.isnan(data["connected"]).all())
        narrow = powers(SPECTRA, width=1e-10)
        np.testing.assert_allclose(narrow["ordinary"], 0.25, atol=1e-14)
        self.assertTrue(np.isfinite(narrow["connected_se"]).all())
        for width in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(width=width), self.assertRaises(ValueError):
                powers(SPECTRA, width=width)

    def test_levels_and_contributions_require_compatible_scientific_settings(
        self,
    ) -> None:
        for x in (np.array([]), np.array([np.nan]), np.array([[0.0]])):
            with self.subTest(levels=x), self.assertRaises(ValueError):
                trace_pair(x, widths=np.zeros_like(x), arguments=TIMES, window=None)
        row = trace_pair(SPECTRA[0], widths=np.zeros(4), arguments=TIMES, window=None)
        shorter = trace_pair(
            SPECTRA[1], widths=np.zeros(4), arguments=TIMES[:3], window=None
        )
        w = level_weights(SPECTRA[0], window=dict(kind="gaussian", center=0, width=0.8))
        with self.assertRaises(ValueError):
            paired_power([row, shorter], dimension=4, windows=None, multiplicity=1)
        with self.assertRaises(ValueError):
            paired_power([row, row], dimension=4, windows=[w], multiplicity=1)
        with self.assertRaises(ValueError):
            paired_power([row], dimension=4, windows=[w], multiplicity=3)
