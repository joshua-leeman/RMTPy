import json
import tempfile
import warnings

import numpy as np
from matplotlib import pyplot as plt

from rmtpy import api
from rmtpy.ensembles import GOE
from tests import delay_views as delay
from tests.support import PlotTestCase, no_sampling


class DelayLogAxesTests(PlotTestCase):
    def test_adjusted_delay_errors_identify_fixed_transmission(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, energies=(-0.2, 0.0, 0.2))
            for source, transmission in (
                ("supplied", np.full((1, 3, 2), 0.5)),
                ("semicircle", "semicircle"),
            ):
                data = delay.reopen(
                    run, delay.estimate(run, "adjusted", transmission=transmission)
                )
                for view in ("energy", "distribution"):
                    for show in (True, False):
                        fig = delay.figure(data, view=view, uncertainty=show)
                        ax = fig.axes[0]
                        text = ax.get_title() + " ".join(
                            item.get_text() for item in ax.legend_.texts
                        )
                        self.assertEqual("pointwise SE" in text, show)
                        self.assertEqual(f"fixed T ({source})" in text, show)
                        plt.close(fig)

    def test_every_variant_has_stacked_density_axes_with_optional_sff(self):
        with tempfile.TemporaryDirectory() as root:
            source = GOE(num_majoranas=8, seed=202)
            run = delay.saved(root, source=source)
            overlay = delay.saved_overlay(root, source)
            for coord, degree in (("raw", None), ("ensemble", None), ("fit", 1)):
                for observable, settings in (
                    ("proper", {}),
                    ("adjusted", dict(transmission="semicircle")),
                ):
                    result = delay.estimate(
                        run, observable, coordinate=coord, degree=degree, **settings
                    )
                    for power in (None, overlay):
                        fig = delay.figure(result, overlay=power)
                        top, bottom = fig.axes[:2]
                        self.assertEqual(len(fig.axes), 4 if power else 2)
                        self.assertTrue(top.get_shared_x_axes().joined(top, bottom))
                        self.assertAlmostEqual(
                            top.get_position().height, bottom.get_position().height
                        )
                        self.assertEqual(top.get_yscale(), "linear")
                        self.assertEqual(bottom.get_yscale(), "log")
                        self.assertEqual(bottom.yaxis.get_transform().base, 10)
                        self.assertEqual(top.get_ylim()[0], 0.0)
                        self.assertGreater(bottom.get_ylim()[0], 0.0)
                        for ax in (top, bottom):
                            self.assertEqual(ax.get_xscale(), "log")
                            np.testing.assert_allclose(
                                ax.get_xlim(), result.values["edges"][[0, -1]]
                            )
                            self.assertFalse(len(ax.xaxis.get_minorticklocs()))

                        def bars(axis):
                            return [
                                (p.get_x(), p.get_width(), p.get_height())
                                for p in axis.patches
                                if p.get_height() > 0
                            ]

                        np.testing.assert_allclose(bars(top), bars(bottom))
                        plt.close(fig)

    def test_zero_bins_and_reference_values_are_masked_without_changing_statistics(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            view = delay.estimate(run)
            curve = delay.prediction(run)
            counts = view.values["counts"].copy()
            top, bottom = delay.figure(view, curve).axes
            self.assertLess(len(bottom.patches), len(top.patches))
            self.assertTrue(all(p.get_height() > 0 for p in bottom.patches))
            self.assertTrue(
                np.ma.getmaskarray(
                    next(
                        line
                        for line in bottom.lines
                        if line.get_label().startswith("Eq.")
                    ).get_ydata()
                ).any()
            )
            np.testing.assert_array_equal(view.values["counts"], counts)

    def test_empty_histogram_uses_positive_dimensionless_fallback_without_warnings(self):
        with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            run = delay.saved(root, multipliers=[0.0])
            for coord in ("raw", "ensemble"):
                data = delay.estimate(run, coordinate=coord)
                fig = delay.figure(data)
                fig.canvas.draw()
                np.testing.assert_allclose(fig.axes[1].get_ylim(), [1.0e-3, 1.0])

    def test_explicit_limits_are_positive_and_retain_physical_units(self):
        with tempfile.TemporaryDirectory() as root:
            data = delay.estimate(delay.saved(root))
            for limits in ((2.0, 1.0), (1.0, np.inf), (-1.0, 2.0), (1.0,)):
                for key in ("xlim", "ylim", "log_ylim"):
                    with self.assertRaises(ValueError):
                        delay.figure(data, **{key: limits})
            with self.assertRaises(ValueError):
                delay.figure(data, log_ylim=(0.0, 1.0))
            fig = delay.figure(
                data, xlim=(0.2, 20.0), ylim=(0.0, 5.0), log_ylim=(0.1, 6.0)
            )
            fig.canvas.draw()
            np.testing.assert_array_equal(fig.axes[1].get_xlim(), [0.2, 20.0])
            np.testing.assert_array_equal(fig.axes[0].get_ylim(), [0.0, 5.0])
            np.testing.assert_array_equal(fig.axes[1].get_ylim(), [0.1, 6.0])


class DelayReferenceEdgesTests(PlotTestCase):
    def test_edges_reach_fixed_log_floor_without_extrapolation(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            x = np.geomspace(1.0e-10, 1.0e10, 64)
            for t in (1.0, 0.33, 0.04, 0.001):
                T = np.full((1, 1, 2), t)
                for coord in ("raw", "ensemble"):
                    prediction = delay.prediction(
                        run, transmission=T, coordinate=coord, x=x
                    )
                    for j, obs in enumerate(("proper", "adjusted")):
                        result = delay.estimate(
                            run,
                            obs,
                            coordinate=coord,
                            edges=x,
                            **(dict(transmission=T) if j else {}),
                        )
                        fig = delay.figure(result, prediction, log_ylim=(0.001, 1000))
                        ax = fig.axes[1]
                        np.testing.assert_array_equal(ax.get_ylim(), [0.001, 1000])
                        curve = next(
                            line
                            for line in ax.lines
                            if line.get_label().startswith("Eq.")
                        )
                        times = curve.get_xdata()
                        values = curve.get_ydata()
                        lower, upper = prediction.values["edge_x"][0, 0, j, :, 0]
                        self.assertGreater(len(times), len(x))
                        np.testing.assert_array_equal(
                            np.ma.getmaskarray(values), (times < lower) | (times > upper)
                        )
                        self.assertTrue(np.all(values.data[values.mask] == 0))
                        for edge in (lower, upper):
                            self.assertEqual(values[times == edge].item(), 0.0)
                            self.assertLess(
                                curve.get_transform().transform([[edge, 0.0]])[0, 1],
                                ax.bbox.ymin,
                            )
                        if t == 1.0:
                            clock = 4.0 if coord == "raw" else 2 * np.pi
                            np.testing.assert_allclose(
                                [lower, upper],
                                np.array([3 - np.sqrt(8), 3 + np.sqrt(8)]) * clock / 2,
                            )
                        plt.close(fig)

    def test_automatic_log_window_is_frozen_before_refining_edges(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            data = delay.estimate(run)
            curve = delay.prediction(run)
            heights = np.r_[
                data.values["density"].ravel(), curve.values["proper"].ravel()
            ]
            positive = heights[heights > 0]
            expected = 10.0 ** np.array(
                [np.floor(np.log10(positive.min())), np.ceil(np.log10(positive.max()))]
            )
            np.testing.assert_allclose(
                delay.figure(data, curve).axes[1].get_ylim(), expected
            )

    def test_support_outside_the_displayed_time_range_is_clipped(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            x = np.geomspace(1.0, 5.0, 10)
            fig = delay.figure(
                delay.estimate(run, edges=x),
                delay.prediction(run, x=x, transmission=np.ones((1, 1, 2))),
            )
            curve = next(
                line for line in fig.axes[1].lines if line.get_label().startswith("Eq.")
            )
            self.assertTrue(np.all((curve.get_xdata() >= 1) & (curve.get_xdata() <= 5)))


class CurrentDelayArchiveTests(PlotTestCase):
    def test_manifest_requires_exact_current_configuration_keys(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            path = run.store / "objects" / run.id / "manifest.json"
            manifest = json.loads(path.read_bytes())
            for change in (dict(extra=True), dict(hbar=2)):
                path.write_text(json.dumps(manifest | change))
                with no_sampling(), self.assertRaises(ValueError):
                    api.load(run.id, store=root)

    def test_archive_requires_exact_current_fields(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            view = delay.reopen(run, delay.estimate(run))
            directory = run.store / "objects" / view.id
            for name in ("mean", "counts", "edges", "mass_se"):
                p = directory / (name + ".npy")
                old = p.read_bytes()
                p.unlink()
                with self.assertRaises(ValueError):
                    api.load(view.id, store=root)
                p.write_bytes(old)

    def test_additional_datasets_are_rejected_instead_of_skipped(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            for key in (run.id, delay.reopen(run, delay.estimate(run)).id):
                directory = run.store / "objects" / key
                np.savez(directory / "extra.npz", counts=np.arange(4))
                with no_sampling(), self.assertRaises(ValueError):
                    api.load(key, store=root)
