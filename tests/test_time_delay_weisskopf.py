import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt

from rmtpy import api
from rmtpy.delay_coordinates import unfold
from rmtpy.ensembles import GOE
from tests import delay_views as delay
from tests.support import PlotTestCase, no_sampling


class WeisskopfReferenceTests(unittest.TestCase):
    def test_physical_units_all_channels_sorted_energies_and_effective_couplings(self):
        source = GOE(num_majoranas=8, seed=123)
        energies = np.array([0.2, -0.1, 0.0])
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(
                root, source=source, energies=energies, multipliers=[0.5, 2.0]
            )
            with no_sampling():
                data = delay.estimate(run, "adjusted", transmission="semicircle").values
            R = source.spectral_radius
            t_H = (
                2
                * np.pi
                * source.dimension
                * source.spectral_density.weight_pdf(energies)
            )
            for i, m in enumerate(run.plan.multipliers):
                k = (m * run.plan.contacts.norms) ** 2 / R
                r = np.sqrt(1 - (energies[:, None] / R) ** 2)
                T = 4 * k * r / (1 + k**2 + 2 * k * r)
                np.testing.assert_allclose(data["T"][i], T)
                np.testing.assert_allclose(data["heisenberg"][i], t_H)
                np.testing.assert_allclose(data["reference"][i], t_H / T.sum(axis=-1))
                self.assertFalse(data["reference"].flags.writeable)
            self.assertEqual(source.sequence, run.plan.sequence)

    def test_unavailable_references_and_singleton_energy(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, energies=[1.0e3, 0.0, -1.0e3])
            data = delay.estimate(
                run, "adjusted", transmission=np.full((1, 3, 2), 0.5)
            ).values
            self.assertTrue(np.isnan(data["reference"][0, [0, 2]]).all())
            self.assertGreater(data["reference"][0, 1], 0)
            single = delay.saved(root)
            for T in (0.0, np.nan):
                data = delay.estimate(
                    single, "adjusted", transmission=np.full((1, 1, 2), T)
                ).values
                self.assertTrue(np.isnan(data["reference"]).all())
            for T in (-1.0, np.inf):
                with self.assertRaises(ValueError):
                    delay.estimate(single, "adjusted", transmission=np.full((1, 1, 2), T))

    def test_unfold_each_realization_before_averaging_and_reject_invalid_cdfs(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, energies=[-0.4, 0.7], indices=range(1, 13))
            data = delay.estimate(run, coordinate="fit", degree=1).values
            for i in range(2):
                refs = data["draw_reference"][:, 0, i]
                self.assertGreater(np.nanstd(refs), 0)
                self.assertAlmostEqual(np.nanmean(refs), data["reference"][0, i])
                self.assertAlmostEqual(
                    np.nanstd(refs, ddof=1) / np.sqrt(np.isfinite(refs).sum()),
                    data["reference_se"][0, i],
                )
            for cdf in (lambda x: -x, lambda x: x * np.nan, lambda x: x * 0.0):
                self.assertTrue(
                    np.isnan(
                        unfold(
                            [2.0], energies=0.2, cdf=cdf, support=(-1.0, 1.0), dimension=2
                        )
                    ).all()
                )

    def test_saved_unequal_runs_pool_references_without_theory_or_sampling(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = (delay.saved(root, indices=idx) for idx in ([1], [2, 3, 4]))
            models = [delay.reopen(r, delay.prediction(r)) for r in (a, b)]
            np.testing.assert_array_equal(models[0].values["T"], models[1].values["T"])
            with (
                no_sampling(),
                patch(
                    "rmtpy.delay_coordinates.predict_contacts", side_effect=AssertionError
                ),
            ):
                run = api.save(api.pool([b, a]), store=root)
                view = delay.reopen(
                    run,
                    delay.estimate(run, "adjusted", transmission=models[0].values["T"]),
                )
                self.assertAlmostEqual(
                    view.values["reference"].item(), 4 / models[0].values["T"].sum()
                )
                self.assertEqual(view.values["retained"].item(), 4)


class WeisskopfHistogramTests(unittest.TestCase):
    def test_invalid_and_out_of_range_markers_and_weighted_merge(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            spacing = np.array([[1.0], [2.0], [4.0], [8.0]])
            result = delay.estimate(run, spacing=spacing, edges=[100.0, 1000.0])
            self.assertAlmostEqual(
                result.values["reference"].item(), np.mean(np.pi / spacing)
            )
            for d in (-1.0, 0.0, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    delay.estimate(run, spacing=d)


class WeisskopfPlotTests(PlotTestCase):
    def test_all_variants_draw_on_foreground_axis_in_histogram_coordinates(self):
        with tempfile.TemporaryDirectory() as root:
            source = GOE(num_majoranas=8, seed=202)
            run = delay.saved(root, source=source)
            overlay = delay.saved_overlay(root, source)
            for observable, settings in (
                ("proper", {}),
                ("adjusted", dict(transmission="semicircle")),
            ):
                for coord, degree in (("raw", None), ("ensemble", None), ("fit", 1)):
                    result = delay.estimate(
                        run, observable, coordinate=coord, degree=degree, **settings
                    )
                    for power in (None, overlay):
                        fig = delay.figure(result, overlay=power, scale=2.0)
                        for ax in fig.axes[-2:]:
                            for marker, key, style in (
                                (ax.lines[-1], "mean", "-"),
                                (ax.lines[-2], "reference", "--"),
                            ):
                                np.testing.assert_allclose(
                                    marker.get_xdata(), result.values[key].item() / 2
                                )
                                self.assertEqual(marker.get_linestyle(), style)
                        plt.close(fig)

    def test_unavailable_reference_has_no_line_or_legend_entry(self):
        with tempfile.TemporaryDirectory() as root:
            result = delay.estimate(delay.saved(root, energies=[1.0e3]))
            top = delay.figure(result).axes[0]
            self.assertFalse(any(line.get_linestyle() == "--" for line in top.lines))
            self.assertFalse(
                any("mathrm" in text.get_text() for text in top.get_legend().get_texts())
            )

    def test_nonpositive_means_are_omitted_and_out_of_range_means_keep_limits(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, multipliers=[0.0, 1.0])
            result = delay.estimate(run)
            for i in (0, 1):
                ax = delay.figure(result, strength=i, xlim=(1.0e5, 1.0e6)).axes[0]
                self.assertEqual(
                    len([line for line in ax.lines if "overline" in line.get_label()]), i
                )
                np.testing.assert_array_equal(ax.get_xlim(), [1.0e5, 1.0e6])

    def test_normalized_labels_match_ticks_and_preserve_custom_captions(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            for coord in ("raw", "ensemble"):
                result = delay.estimate(
                    run, "adjusted", transmission="semicircle", coordinate=coord
                )
                ax = delay.figure(
                    result, mean_label="average ", reference_label="comparison ", scale=2
                ).axes[0]
                self.assertTrue(ax.lines[-1].get_label().startswith("average "))
                self.assertTrue(ax.lines[-2].get_label().startswith("comparison "))
                np.testing.assert_allclose(
                    ax.lines[-1].get_xdata(), result.values["mean"].item() / 2
                )
                np.testing.assert_allclose(
                    ax.lines[-2].get_xdata(), result.values["reference"].item() / 2
                )

    def test_labels_use_five_significant_digits_for_small_and_large_times(self):
        with tempfile.TemporaryDirectory() as root:
            result = delay.estimate(delay.saved(root))
            for scale in (1.0e-8, 1.0e8):
                ax = delay.figure(result, scale=scale).axes[0]
                for marker, key in ((ax.lines[-1], "mean"), (ax.lines[-2], "reference")):
                    value = result.values[key].item() / scale
                    self.assertIn(
                        f"{value:.5g}".replace("e+0", "e")
                        .replace("e+", "e")
                        .replace("e-0", "e-"),
                        marker.get_label(),
                    )
