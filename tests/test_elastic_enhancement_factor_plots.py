import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.ensembles import SYK
from rmtpy.theory.sweep import dense_multipliers
from tests.support import PlotTestCase
from tests.test_scattering_correlations_plots import (
    assert_bars,
    changed,
    measured,
    render,
)


class EnhancementPlotTests(PlotTestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.parent, cls.data = measured(cls.root, "enhancement")
        cls.curves = []
        for branch in ("GOE", "GUE"):
            model = dict(
                branch=branch,
                law="optical",
                multipliers=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
                inner_order=16,
            )
            prediction = api.predict(cls.parent, model=model, reference=None)
            cls.curves.append(
                api.load(api.attach(cls.parent, prediction), store=cls.root)
            )

    def test_syk_extensions_cover_both_branches_with_real_transmission(self):
        ensemble = SYK(
            num_majoranas=8,
            q=4,
            is_even_parity=False,
            seed=123,
            max_spectral_polynomial_degree=0,
        )
        contact = SYKCompoundEnsemble(
            ensemble=ensemble,
            num_free_complex_fermions=1,
            couplings=np.sqrt(ensemble.spectral_radius),
        )
        plan = api.plan(
            ensemble,
            "enhancement",
            sequence=ensemble.sequence,
            measurements=dict(
                fields=["amplitudes"],
                coordinate="raw",
                contacts=contact,
                directions=[(0, 1)],
                multipliers=[0.1, 1.0, 10.0],
            ),
        )
        run = api.save(api.sample(plan, indices=range(1, 7), workers=1), store=self.root)
        data = api.estimate(
            run, statistic=dict(kind="enhancement", groups=3), uncertainty="delete_group"
        )
        model = dict(
            branch="bulk",
            law="self_consistent",
            dyson_index=ensemble.dyson_index,
            multipliers=[0.01, 0.1, 1.0, 10.0, 100.0],
        )
        curve = api.predict(run, model=model, reference=None)
        saved = api.load(api.attach(run, curve), store=self.root)
        axis = render(data, [saved], horizontal="transmission")
        x = axis.lines[-1].get_xdata()
        assert_allclose(x, curve.values["T"].mean(axis=1))
        self.assertTrue(np.diff(x).min() < 0 < np.diff(x).max())

    def test_zero_baseline_uses_visible_central_values_and_theory(self):
        for show in (True, False):
            ax = render(
                changed(self.data, F=1.0, plugin=2.0, se=0.0),
                self.curves,
                show_uncertainty=show,
            )
            self.assertEqual(ax.get_ylim()[0], 0)
            self.assertGreater(ax.get_ylim()[1], 2.0)
            self.assertEqual(ax.containers[0].has_yerr, show)

    def test_ericson_excluded_negative_measurements_do_not_change_baseline(self):
        altered = changed(self.data, F=[1.0, 2.0, -100.0], plugin=1.0, se=0.0)
        axis = render(altered, horizontal="transmission", weak_only=True)
        self.assertEqual(axis.get_ylim()[0], 0)
        assert_array_equal(axis.lines[0].get_ydata(), [1.0, 2.0])

    def test_negative_bias_reduced_factor_and_explicit_limits(self):
        altered = changed(self.data, F=[-5.0, 0, 1])
        self.assertLess(render(altered).get_ylim()[0], -5.0)
        assert_array_equal(render(altered, ylim=(-2, 3)).get_ylim(), [-2, 3])
        self.assertEqual(altered.point_status("F")[0, 0], "negative_correction")

    def test_coupling_uses_computed_goe_gue_curves_for_every_ensemble(self):
        axis = render(self.data, self.curves, index=1)
        self.assertIn("(B, A)", axis.get_ylabel())
        for line, curve in zip(axis.lines[-2:], self.curves, strict=True):
            assert_array_equal(line.get_ydata(), curve.values["F"][:, 1])
            assert_array_equal(line.get_xdata(), curve.times)
            self.assertIn(curve.details["branch"], line.get_label())

    def test_full_transmission_uses_uniform_styles_and_preserves_points_and_errors(self):
        axis = render(self.data, self.curves, horizontal="transmission")
        values = self.data.values
        for i, artist in enumerate(axis.containers):
            key = "mean_T_plugin" if i else "mean_T"
            x = values[key]
            y = values["plugin" if i else "F"][:, 0]
            assert_array_equal(artist.lines[0].get_xdata(), x)
            assert_array_equal(artist.lines[0].get_ydata(), y)
            self.assertTrue(artist.has_xerr and artist.has_yerr)
            self.assertEqual(artist.lines[0].get_marker(), "s" if i else "o")
            assert_bars(artist, y, values["se"][:, 0])
            se = values[key + "_se"]
            assert_allclose(
                np.asarray(artist.lines[2][0].get_segments())[:, :, 0],
                np.column_stack((x - se, x + se)),
            )
        self.assertIn("approx.", axis.legend_.texts[0].get_text())
        self.assertIn("shared SE", axis.legend_.texts[1].get_text())
        for artist in render(
            self.data, horizontal="transmission", show_uncertainty=False
        ).containers:
            self.assertFalse(artist.has_xerr or artist.has_yerr)
        labels = values["T_labels"][:, 0].copy()
        labels[0] = -1
        masked = changed(self.data, T_labels=labels)
        axis = render(masked, horizontal="transmission")
        assert_array_equal(axis.lines[0].get_xdata(), values["mean_T"][1:])
        assert_array_equal(axis.lines[1].get_xdata(), values["mean_T_plugin"][1:])
        self.assertIn("1 unavailable", axis.legend_.texts[0].get_text())

    def test_ericson_keeps_form_factor_curves_and_filters_alpha(self):
        for beta in (1, 2, 4):
            model = dict(branch="bulk", law="optical", dyson_index=beta)
            curve = api.predict(self.parent, model=model, reference=None)
            axis = render(self.data, [curve], horizontal="transmission", weak_only=True)
            assert_array_equal(axis.lines[0].get_xdata(), self.data.values["mean_T"][:2])
            self.assertTrue(np.isnan(axis.lines[-1].get_ydata()[-1]))
            self.assertEqual("provisional" in axis.lines[-1].get_label(), beta == 4)
            self.assertIn("weak branch", axis.get_title())

    def test_saved_figures_need_no_sampling_or_theory_and_keep_missing_errors(self):
        _, data = measured(self.root, "enhancement", count=2)
        with (
            patch("rmtpy.sampling.draw", side_effect=AssertionError),
            patch("rmtpy.api.predict", side_effect=AssertionError),
        ):
            axis = render(api.load(data.id, store=self.root))
            self.assertFalse(axis.containers[0].has_yerr)
            self.assertEqual(len(axis.lines[0].get_xdata()), 0)
            assert_array_equal(axis.lines[1].get_ydata(), data.values["plugin"][:, 0])
            self.assertIn("without y SE", axis.legend_.texts[1].get_text())
            axis.figure.savefig(self.root / "enhancement.png")

    def test_extended_references_cover_padded_views_and_keep_parametric_order(self):
        axis = render(self.data, self.curves, horizontal="transmission")
        for line, curve in zip(axis.lines[-2:], self.curves, strict=True):
            x = curve.values["T"].mean(axis=1)
            self.assertTrue(np.diff(x).min() < 0 < np.diff(x).max())
            assert_array_equal(line.get_xdata(), x)
            assert_array_equal(line.get_ydata(), curve.values["F"][:, 0])

    def test_singleton_scan_and_custom_limits_use_saved_support(self):
        _, data = measured(self.root, "enhancement", multipliers=(0.5,))
        axis = render(data, xlim=(0.1, 0.9), ylim=(-0.5, 3))
        assert_array_equal(axis.get_xlim(), [0.1, 0.9])
        assert_array_equal(axis.lines[0].get_xdata(), [0.5])
        with self.assertRaises(ValueError):
            render(data, self.curves)

    def test_auxiliary_integrity_and_pending_replot_do_not_evaluate_theory(self):
        with patch("rmtpy.api.predict", side_effect=AssertionError):
            axis = render(self.data)
            self.assertEqual(len(axis.legend_.texts), 2)
            for options in (
                dict(index=2),
                dict(component="imag"),
                dict(horizontal="total"),
            ):
                with self.assertRaises(ValueError):
                    render(self.data, **options)

    def test_custom_ericson_grid_is_extended_without_changing_input_statistics(self):
        grid = dense_multipliers(
            self.parent.plan.multipliers, baseline_alpha=-np.log10(4.0), grid=[0.25, 8.0]
        )
        assert_allclose(grid, [0.25, 0.5, 1, 2, 5, 8])
        curve = api.predict(
            self.parent,
            model=dict(law="optical", branch="bulk", dyson_index=2, multipliers=grid),
            reference=None,
        )
        axis = render(self.data, [curve])
        assert_array_equal(axis.lines[-1].get_xdata(), grid)
        assert_array_equal(axis.lines[0].get_xdata(), self.parent.plan.multipliers)

    def test_transmission_normalization_uses_physical_channel_count(self):
        axis = render(self.data, self.curves, horizontal="transmission")
        assert_allclose(axis.lines[0].get_xdata(), self.data.values["sum_T"] / 3)
        for line, curve in zip(axis.lines[-2:], self.curves, strict=True):
            assert_allclose(line.get_xdata(), curve.values["total"] / 3)

    def test_only_vertical_enhancement_errors_are_shared(self):
        axis = render(self.data, horizontal="transmission")
        plugin = axis.legend_.texts[1].get_text()
        self.assertIn("x ± SE", plugin)
        self.assertIn("y ± shared SE (approx.)", plugin)
        missing = render(changed(self.data, se=np.nan), horizontal="transmission")
        label = missing.legend_.texts[1].get_text()
        self.assertIn("without y SE", label)
        self.assertIn("x ± SE", label)
        self.assertNotIn("shared", label)

    def test_export_identifies_shared_vertical_and_distinct_horizontal_errors(self):
        for horizontal in ("transmission", "multiplier"):
            path = self.root / f"{horizontal}.csv"
            api.export(
                self.data, selection="display", destination=path, horizontal=horizontal
            )
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2 * len(self.data.times))
            for row in rows:
                i = int(row["point"])
                self.assertEqual(row["y_uncertainty"], self.data.details["uncertainty"])
                self.assertEqual(float(row["displayed_se"]), self.data.values["se"][i, 0])
                if horizontal == "transmission":
                    key = "mean_T_se" if row["field"] == "F" else "mean_T_plugin_se"
                    self.assertEqual(row["x_se_field"], key)
                    self.assertEqual(float(row["x_se"]), self.data.values[key][i])
                else:
                    self.assertEqual((row["x_se_field"], row["x_se"]), ("", ""))
