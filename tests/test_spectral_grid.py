import math
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, draws, multiplets, sampling, solves
from rmtpy.families import spectra
from tests.test_ensemble_power import doublets
from tests.test_indexed_spectrum import GUE_INPUT, PAIRED_INPUT, indexed_plan


def selected_levels(rows):
    def draw(sequence, *, index, frame):
        levels = np.array(rows[index - 1], float)
        return draws.Draw(
            sequence,
            index,
            sequence.key(index, 3),
            draws.level_fingerprint(levels),
            levels=levels,
            frame_key=sequence.key(index, 4),
        )

    return draw


def hard(left, right):
    return dict(kind="hard", left=left, right=right, closed=True)


class SpectralGrid(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work, self.store = root / "scratch", root / "store"
        self.work.mkdir()
        self.store.mkdir()
        self.plan = indexed_plan(PAIRED_INPUT | dict(num_majoranas=6, radius=4.0))
        self.gse = indexed_plan(GUE_INPUT | dict(num_majoranas=6, law="GSE"))

    def grid(self, **stat):
        return api.ensemble(
            self.plan, statistic=stat, count=4, scratch=self.work, store=self.store
        )

    def test_pooled_window_variance_and_deletions(self):
        weights = np.array([[1, 0.5], [0.25, 0.5], [1, 0.25], [0.125, 0.5]])
        rows = np.repeat(np.sort(np.sqrt(-2 * np.log(weights))), 2, axis=1)
        with patch.object(sampling, "draw", selected_levels(rows)):
            result = self.grid(
                kind="power",
                window=dict(kind="gaussian", center=0.0, width=1.0),
                times=[0],
            )
        for name, point, variance in (
            ("ordinary", 61 / 148, Fraction(37777, 32718400)),
            ("connected", 131 / 2220, Fraction(1709731, 1570483200)),
        ):
            c = result.values[name]
            self.assertAlmostEqual(c["estimate"][0], point, delta=2e-14)
            self.assertAlmostEqual(c["se"][0], math.sqrt(variance), delta=2e-14)
        self.assertGreater(
            abs(result.values["ordinary"]["estimate"][0] - 139 / 340), 0.003
        )

    def test_narrow_one_empty_and_all_windows(self):
        rows = np.repeat([[-3, -1], [-2, 2], [1, 3], [0.5, 2.5]], 2, axis=1)
        with patch.object(sampling, "draw", selected_levels(rows)):
            single = self.grid(kind="power", window=hard(-1.1, -0.9), times=[0, 0.5])
            empty = self.grid(kind="power", window=hard(5.0, 6.0), times=[0])
            narrow = self.grid(kind="power", window=hard(-2.0, 1.0), times=[0])
        self.assertAlmostEqual(single.values["ordinary"]["estimate"][0], 0.25)
        self.assertEqual(single.values["ordinary"]["se"], [None, None])
        self.assertEqual(empty.values["ordinary"]["estimate"], [None])
        self.assertEqual(empty.metadata["diagnostics"]["nonempty"], 0)
        self.assertEqual(narrow.values["ordinary"]["estimate"], [0.25])
        self.assertEqual(narrow.metadata["diagnostics"]["nonempty"], 4)

    def test_stable_windowed_contrast_and_phase_veto(self):
        self.plan = self.gse
        with patch.object(sampling, "draw", doublets(np.diag([-1.0, 1.0]))):
            for time in (2.0**-30, 2.0**-300):
                out = self.grid(
                    kind="power",
                    times=[0.0, 2 * time, 1e308],
                    window=hard(-5.0, 5.0),
                    contrasts=[[1, 0], [0, 1], [2, 1]],
                    tile=1,
                )
                curve = out.values["delta_ordinary"]
                loss = 7.5 * time**2 / 2
                expected_se = math.sqrt(129 / 12) * time**2 / 2
                np.testing.assert_allclose(
                    curve["estimate"][:2], [-loss, loss], rtol=5e-14, atol=0
                )
                np.testing.assert_allclose(
                    curve["se"][:2], [expected_se] * 2, rtol=5e-14, atol=0
                )
                self.assertEqual(curve["status"][2], "phase_unresolved")
                self.assertIsNone(curve["estimate"][2])

    def test_unresolved_multiplet_preserves_complete_spectrum(self):
        self.plan = self.gse
        with patch.object(multiplets, "centers", return_value=np.full(4, np.nan)):
            complete = self.grid(kind="power", times=[0, 0.5])
            selected = self.grid(kind="power", times=[0], window=hard(-2.0, 2.0))
        self.assertEqual(complete.values["ordinary"]["estimate"][0], 1.0)
        self.assertEqual(
            complete.metadata["diagnostics"]["unresolved_multiplets"], [1, 2, 3, 4]
        )
        self.assertEqual(selected.values["ordinary"]["status"], ["unresolved_multiplets"])
        self.assertIsNone(selected.values["ordinary"]["estimate"][0])

    def test_shared_support_and_literal_paired_omissions(self):
        rows = np.repeat([[-3.0, 1.0], [-2.0, 2.0], [-1.0, 3.0], [-0.5, 0.5]], 2, axis=1)
        times = np.array([0.0, 0.5, 0.9])
        against = dict(times=times, window=dict(kind="gaussian", center=0.25, width=2.0))
        with patch.object(sampling, "draw", selected_levels(rows)):
            result = self.grid(
                kind="power", times=times, against=against, contrasts=[[2, 1]], tile=2
            )

        def reference(energies):
            weights = np.exp(-0.5 * ((energies - 0.25) / 2) ** 2)
            z = (np.exp(-1j * energies[:, :, None] * times)).sum(axis=1)
            w = (weights[:, :, None] * np.exp(-0.5j * energies[:, :, None] * times)).sum(
                axis=1
            )
            norm = 8 * np.mean((weights**2).sum(axis=1))
            power = np.mean(abs(z) ** 2, axis=0) / 16
            c = z.var(axis=0, ddof=1) / 16
            return np.r_[
                power - np.mean(abs(w) ** 2, axis=0) / norm,
                c - w.var(axis=0, ddof=1) / norm,
                power[2] - power[1],
                c[2] - c[1],
            ]

        point = reference(rows)
        se = math.sqrt(3) * np.std(
            [reference(np.delete(rows, i, axis=0)) for i in range(4)], axis=0
        )
        for name, expected in (("estimate", point), ("se", se)):
            actual = np.concatenate(
                [
                    result.values[k][name]
                    for k in (
                        "paired_ordinary",
                        "paired_connected",
                        "delta_ordinary",
                        "delta_connected",
                    )
                ]
            )
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12)

    def test_failed_draw_keeps_stratum_and_original_index(self):
        self.plan = indexed_plan(GUE_INPUT)
        solve = spectra.eigensystem
        indices = iter(range(1, 5))

        def selective(matrix, *, vectors):
            if next(indices) == 2:
                return solves.Eigensystem(
                    np.full(len(matrix), np.nan), None, 1, "solver_status"
                )
            return solve(matrix, vectors=vectors)

        with patch.object(spectra, "eigensystem", selective):
            result = self.grid(kind="power", times=[0.0, 1.0], strata=[[1, 3], [2, 4]])
        d = result.metadata["diagnostics"]
        self.assertEqual(d["0"]["exclusions"], [])
        self.assertEqual(d["1"]["exclusions"], [[2, "solver_status"]])
        self.assertEqual(result.values["stratum1_connected"]["estimate"], [None, None])
        self.assertEqual(result.values["stratum1_ordinary"]["se"], [None, None])

    def test_histogram_edges_and_conditional_density(self):
        rows = np.repeat([[-2, -1], [-2, 0], [0, 1], [-1, 2]], 2, axis=1)
        with patch.object(sampling, "draw", selected_levels(rows)):
            for conditional in (False, True):
                out = self.grid(
                    kind="histogram", edges=[-1.0, 0.0, 1.0], conditional=conditional
                )
                curve = out.values["density"]
                np.testing.assert_array_equal(
                    curve["estimate"], [0.5 if conditional else 0.25] * 2
                )
                self.assertEqual(out.metadata["diagnostics"]["underflow"], 4)
                self.assertEqual(out.metadata["diagnostics"]["overflow"], 4)
            gaps = self.grid(
                kind="histogram", quantity="distinct_gaps", edges=[0.0, 1.5, 4.0]
            )
            spacings = self.grid(
                kind="histogram", quantity="state_spacings", edges=[0.0, 1.5, 4.0]
            )
        self.assertNotEqual(gaps.values, spacings.values)

    def test_row_equivalence_coordinates_and_coefficients(self):
        run = api.save(
            api.sample(self.plan, indices=range(1, 5), workers=1), store=self.store
        )
        for mapping in (
            {},
            dict(coordinate="ensemble"),
            dict(coordinate="fit", degree=1),
        ):
            for window in (
                None,
                hard(-1.0, 1.0),
                dict(kind="gaussian", center=0.125, width=0.75),
            ):
                req = dict(kind="power", times=[0.0, -0.5, 0.5], window=window, **mapping)
                row = api.estimate(run, statistic=req, uncertainty="delete_draw")
                compact = self.grid(**req)
                for key in ("ordinary", "connected"):
                    np.testing.assert_allclose(
                        np.asarray(compact.values[key]["estimate"], float),
                        row.payload[key],
                        rtol=2e-10,
                        atol=2e-12,
                    )
                    np.testing.assert_allclose(
                        np.asarray(compact.values[key]["se"], float),
                        row.payload[key + "_se"],
                        rtol=2e-10,
                        atol=2e-12,
                    )
        for k in (0, 1, 2):
            options = dict(degree=k, grid=[-2.0, 0.0, 2.0])
            row = api.coefficient_statistics(run, **options)
            out = self.grid(kind="coefficients", **options)
            np.testing.assert_allclose(out.values["coefficients"]["estimate"], row.mean)
            np.testing.assert_allclose(out.values["coefficients"]["se"], row.se)
            np.testing.assert_allclose(
                out.values["profile"]["estimate"], row.mean_profile
            )
            options = dict(edges=[-1.0, 0.0, 1.0], quantity="coefficient", coefficient=k)
            hist = api.histogram(run, **options)
            out = self.grid(kind="histogram", **options)
            np.testing.assert_allclose(out.values["density"]["estimate"], hist.density)
