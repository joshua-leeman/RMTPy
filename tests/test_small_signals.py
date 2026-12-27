import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, power, sampling, state_grid
from rmtpy.families.state_statistics import joint_statistics
from tests.test_indexed_spectrum import PAIRED_INPUT, indexed_plan
from tests.test_spectral_grid import hard, selected_levels


def gaussian(width):
    return dict(kind="gaussian", center=0.0, width=width)


def populations(rows):
    return joint_statistics(rows, initial=0, partner=None, state_ids=range(len(rows)))


def transfer(n, shift):
    rows = np.full((n, 4, 1), 0.25)
    rows[0, 1] += shift
    rows[0, 2] -= shift
    return rows


class SmallSignals(TestCase):
    def grid(self, rows, width, times, **opts):
        root = Path(self.enterContext(TemporaryDirectory()))
        for path in (root / "store", root / "scratch"):
            path.mkdir()
        plan = indexed_plan(PAIRED_INPUT | dict(num_majoranas=6, radius=4.0))
        with patch.object(sampling, "draw", selected_levels(rows)):
            return api.ensemble(
                plan,
                count=len(rows),
                store=root / "store",
                scratch=root / "scratch",
                statistic=dict(kind="power", times=times, window=gaussian(width), **opts),
            ).values

    def test_gaussian_tail_on_doublet(self):
        xs = [[0, 0, j, j] for j in range(1, 5)]
        for order in (xs, xs[::-1]):
            for width in (0.1, 0.125, 0.5):
                a = [math.exp(-j * j / (2 * width**2)) for j in range(1, 5)]
                result = self.grid(order, width, [0])

                def estimates(weights):
                    n = len(weights)
                    total = n + sum(x * x for x in weights)
                    pairs = sum((x - y) ** 2 for x in weights for y in weights)
                    return sum(weights) / (2 * total), pairs / (8 * (n - 1) * total)

                offset, c = estimates(a)
                omitted = [estimates(a[:i] + a[i + 1 :]) for i in range(4)]
                errors = math.sqrt(3) * np.std(omitted, axis=0)
                np.testing.assert_allclose(
                    [
                        result[k]["estimate"][0]
                        for k in ("ordinary", "connected", "plugin")
                    ],
                    [0.25 + offset, c, 0.75 * c],
                    rtol=2e-13,
                    atol=0,
                )
                np.testing.assert_allclose(
                    [result[k]["se"][0] for k in ("ordinary", "connected")],
                    errors,
                    rtol=2e-13,
                    atol=0,
                )

    def test_dominant_gaussian_refits_shifted_ratio(self):
        xs = [[-j, -j, j, j] for j in range(1, 5)]
        for order in (xs, xs[::-1]):
            values = self.grid(order, 1.0, [1e-8, 0.0, -1e-8], tile=1)
            np.testing.assert_allclose(
                values["ordinary"]["se"],
                [2.7562057671738132e-17, 0, 2.7562057671738132e-17],
                rtol=2e-13,
                atol=0,
            )

    def test_window_and_time_contrasts(self):
        xs = [[0, 0, j, j] for j in range(1, 5)]
        values = self.grid(
            xs,
            0.1,
            [0.0, 1e-8],
            contrasts=[[1, 0], [0, 1]],
            against=dict(times=[0.0, 1e-8], window=hard(-0.5, 0.5)),
        )
        a = math.exp(-50) / 8
        loss = a * 2 * math.sin(2.5e-9) ** 2
        for name in ("estimate", "se"):
            np.testing.assert_allclose(
                values["paired_ordinary"][name], [a, a], rtol=2e-13, atol=0
            )
            np.testing.assert_allclose(
                values["delta_ordinary"][name],
                [-loss if name == "estimate" else loss, loss],
                rtol=2e-13,
                atol=0,
            )

    def test_one_effective_gaussian_row_per_omission(self):
        xs = [[j / 2, j / 2, j / 2 + 0.5, j / 2 + 0.5] for j in range(5)]
        result = self.grid(xs, 0.001, [0.0])
        self.assertEqual(result["connected"]["se"], [0.0])
        self.assertEqual(result["ordinary"]["se"], [0.0])

    def test_damped_and_center_traces_at_origin(self):
        xs = [np.array([0.0, 0.0, j, j]) for j in range(1, 5)]
        windows = [power.level_weights(x, window=gaussian(0.1)) for x in xs]
        rows = [
            power.trace_pair(x, widths=np.ones(4), arguments=[0.0], window=w)
            for x, w in zip(xs, windows, strict=True)
        ]
        values = power.paired_power(
            rows, dimension=4, windows=windows, multiplicity=2
        ).values
        np.testing.assert_allclose(
            values["ordinary_se"], math.exp(-50) / 8, rtol=2e-13, atol=0
        )
        np.testing.assert_allclose(
            values["connected"], math.exp(-100) / 16, rtol=2e-13, atol=0
        )
        np.testing.assert_array_equal(values["contrast_se"], 0)

    def test_standalone_population_deletions(self):
        for n in (4, 31):
            for shift in (2.0**-54, 2.0**-5):
                rows = transfer(n, shift)
                for sample in (rows, rows[::-1]):
                    result = populations(sample)
                    np.testing.assert_allclose(
                        result["populations_se"][:, 0],
                        [0.0, shift / n, shift / n, 0.0],
                        rtol=2e-12,
                        atol=0,
                    )

    def test_nonlinear_deletions_at_uniform_mean(self):
        shift = 2.0**-54
        for n in (4, 31):
            rows = transfer(n, shift)
            for sample in (rows, rows[::-1]):
                result = populations(sample)
                a = 2 * shift**2 / (n * (n - 1))
                np.testing.assert_allclose(
                    [
                        result[k + "_se"][0]
                        for k in ("purity", "entropy", "hs_baseline", "kl_baseline")
                    ],
                    [a, 2 * a, a, 2 * a],
                    rtol=2e-12,
                    atol=0,
                )
                row_errors = {k: e[0] for k, _, e in state_grid._row_statistics(sample)}
                np.testing.assert_allclose(
                    [
                        row_errors[k]
                        for k in (
                            "mean_row_purity",
                            "mean_row_entropy",
                            "distinct_purity",
                        )
                    ],
                    [a * (n - 1), 2 * a * (n - 1), 0],
                    rtol=2e-12,
                    atol=0,
                )

    def test_identical_rows_have_identical_omissions(self):
        for row in ([0.4, 0.6], [0.0625, 0.075, 0.75, 0.1125]):
            rows = np.array([row] * 31)[:, :, None]
            result = populations(rows)
            for name in (
                "populations_se",
                "purity_se",
                "entropy_se",
                "populations_spread",
            ):
                np.testing.assert_array_equal(result[name], 0)
            for _, _, se in state_grid._row_statistics(rows):
                np.testing.assert_array_equal(se, 0)

    def test_gaussian_opening_contrast(self):
        from rmtpy.families import open_powers

        def opening(scale):
            x = {i: np.array([0.0, 0.0, i * scale, i * scale]) for i in range(1, 5)}
            widths = {i: np.zeros(4) for i in x}
            windows = {
                i: power.level_weights(row, window=gaussian(0.1)) for i, row in x.items()
            }
            view = open_powers.View(x, widths, windows, np.array([0.0]), 2, {})
            return open_powers._reduce(view, list(x), slice(None))

        a, b = opening(1), opening(2)
        for first, second, sign in ((a, b, 1), (b, a, -1)):
            point, error = open_powers._difference(first, second, "ordinary")
            np.testing.assert_allclose(
                point, sign * math.exp(-50) / 8, rtol=2e-13, atol=0
            )
            np.testing.assert_allclose(error, math.exp(-50) / 8, rtol=2e-13, atol=0)
