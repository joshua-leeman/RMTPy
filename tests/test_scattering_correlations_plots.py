import csv
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import FillBetweenPolyCollection
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, contacts
from rmtpy.ensembles import GUE
from tests.support import PlotTestCase


def measured(root, kind, count=9, **overrides):
    ensemble = GUE(
        num_majoranas=6, max_spectral_polynomial_degree=0, seed=111, dtype="complex128"
    )
    frame = contacts.prepare(np.eye(4, 3), ensemble=ensemble, labels=("A", "B", "C"))
    options = dict(
        fields=["amplitudes"],
        coordinate="raw",
        contacts=frame,
        multipliers=(0.5, 1.0, 5.0),
    )
    if kind == "correlations":
        options.update(
            pairs=[(0, 1, 1, 2), (1, 2, 0, 1), (0, 1, 0, 1)],
            gaps=[-1.0, 0.0, 1.0],
            units="spacing",
        )
    else:
        options.update(directions=[(0, 1), (1, 0)])
    plan = api.plan(
        ensemble, kind, sequence=ensemble.sequence, measurements=options | overrides
    )
    run = api.save(api.sample(plan, indices=range(1, count + 1), workers=1), store=root)
    estimate = api.estimate(
        run, statistic=dict(kind=kind, groups=3), uncertainty="delete_group"
    )
    return run, api.load(api.attach(run, estimate), store=root)


def changed(estimate, **overrides):
    values = estimate.values.copy()
    for name, data in overrides.items():
        array = values[name].copy()
        array[..., 0] = data
        values[name] = array
    return replace(estimate, id=None, values=values, calculation_digest=None)


def render(estimate, predictions=(), **options):
    figure, axis = plt.subplots()
    api.plot(estimate, predictions=predictions, axes=axis, **options)
    figure.canvas.draw()
    plt.close(figure)
    return axis


def bands(axis):
    return [c for c in axis.collections if isinstance(c, FillBetweenPolyCollection)]


def assert_bars(artist, y, se):
    assert_allclose(
        np.asarray(artist.lines[2][-1].get_segments())[:, :, 1],
        np.column_stack((y - se, y + se)),
    )


class ScatteringPlotTests(PlotTestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.parent, cls.data = measured(cls.root, "correlations")
        cls.curves = []
        for branch in ("GOE", "GUE"):
            curve = api.predict(
                cls.parent,
                model=dict(
                    law="optical",
                    branch=branch,
                    inner_order=16,
                    gaps=[-2.0, -1.0, 0.0, 1.0, 2.0],
                ),
                reference=None,
            )
            cls.curves.append(api.load(api.attach(cls.parent, curve), store=cls.root))

    def test_channel_factors_negative_imaginary_sign_and_error_bars(self):
        fig, axes = plt.subplots(2, sharex=True)
        api.plot(self.data, axes=axes, predictions=self.curves)
        fig.canvas.draw()
        for part, ax, factor in zip(("real", "imag"), axes, (3.0, -3.0), strict=True):
            y = factor * getattr(self.data.values["normal"][0, :, 0], part)
            errors = 3 * self.data.values[part + "_se"][0, :, 0]
            measured = ax.containers[0]
            assert_array_equal(measured.lines[0].get_ydata(), y)
            assert_bars(measured, y, errors)
            vertices = bands(ax)[0].get_paths()[0].vertices
            for x, center, se in zip(self.data.times, y, errors, strict=True):
                edge = vertices[vertices[:, 0] == x, 1]
                assert_allclose([edge.min(), edge.max()], [center - se, center + se])
            self.assertIn("(A, B); (B, C)", ax.get_ylabel())
            labels = [text.get_text() for text in ax.legend_.texts]
            self.assertTrue(
                all(
                    a.startswith(b)
                    for a, b in zip(
                        labels, ("Corrected", "Plug-in", "GOE", "GUE"), strict=True
                    )
                )
            )
            for line, curve in zip(ax.lines[-2:], self.curves, strict=True):
                assert_array_equal(line.get_xdata(), curve.times)
                assert_allclose(
                    line.get_ydata(),
                    factor * getattr(curve.values["normal"][0, :, 0], part),
                )
                self.assertGreater(measured.lines[0].get_zorder(), line.get_zorder())
        upper = api.estimate(
            self.parent,
            statistic=dict(kind="correlations", reverse=True),
            uncertainty="delete_group",
        )
        curve = changed(self.curves[0], normal=1j)
        axis = render(upper, [curve], index=1, component="imag")
        self.assertIn("upper first", axis.get_ylabel())
        assert_allclose(axis.lines[-1].get_ydata(), 3)
        assert_allclose(
            axis.lines[0].get_ydata(), 3 * self.data.values["normal"][0, :, 0].imag
        )

    def test_zero_near_zero_and_complex_intercepts_are_never_divided_out(self):
        _, pair = measured(
            self.root,
            "correlations",
            contacts=np.eye(4, 2),
            pairs=[(0, 1, 0, 1)],
        )
        ax = render(changed(pair, normal=2j, imag_se=0.25), component="imag")
        assert_array_equal(ax.lines[0].get_ydata(), -4)
        assert_bars(ax.containers[0], np.full(3, -4), np.full(3, 0.5))
        for value in (0j, 1e-15 + 2e-15j, 0.02 + 0.01j):
            data = changed(self.data, normal=value)
            for part, factor in (("real", 3), ("imag", -3)):
                ax = render(data, component=part, show_uncertainty=False)
                assert_array_equal(ax.lines[0].get_ydata(), factor * getattr(value, part))
                self.assertFalse(bands(ax))
                self.assertFalse(ax.containers[0].has_yerr)

    def test_pending_theory_plots_only_measurements_and_ignores_unavailable_curves(self):
        self.assertEqual(len(render(self.data).lines), 2)
        curve = changed(self.curves[0], valid=False)
        ax = render(self.data, [curve])
        self.assertTrue(np.isnan(ax.lines[-1].get_ydata()).all())
        self.assertIn("unavailable", ax.legend_.texts[-1].get_text())

    def test_cross_section_and_residual_values_errors_and_gaussian_reference(self):
        for quantity in ("intensity", "gaussian", "residual"):
            ax = render(
                self.data,
                self.curves if quantity == "intensity" else (),
                quantity=quantity,
                index=2,
            )
            y = 9 * self.data.values[quantity][0, :, 2]
            assert_array_equal(ax.lines[0].get_ydata(), y)
            assert_bars(
                ax.containers[0], y, 9 * self.data.values[quantity + "_se"][0, :, 2]
            )
            if quantity == "residual":
                assert_array_equal(
                    ax.lines[1].get_ydata(),
                    9 * self.data.values["residual_plugin"][0, :, 2],
                )
                assert_array_equal(ax.lines[-1].get_ydata(), 0)
            elif quantity == "intensity":
                self.assertIn("zero-mean circular Gaussian", ax.lines[-1].get_label())
                assert_allclose(
                    ax.lines[-1].get_ydata(),
                    9 * abs(self.curves[-1].values["normal"][0, :, 2]) ** 2,
                )

    def test_upper_expansion_uses_visible_errors_only(self):
        data = changed(self.data, real_se=100)
        self.assertGreater(render(data).get_ylim()[1], 290)
        self.assertLess(render(data, show_uncertainty=False).get_ylim()[1], 10)
        for invalid in (-1, np.nan, np.inf):
            self.assertFalse(
                render(changed(data, real_se=invalid)).containers[0].has_yerr
            )

    def test_upper_limits_fit_each_theory_or_measurement_peak_without_rounding(self):
        for branch in self.curves:
            ax = render(self.data, [changed(branch, normal=1.4)])
            self.assertGreater(ax.get_ylim()[1], 4.2)
            assert_allclose(ax.lines[-1].get_ydata(), 4.2)
        self.assertGreater(render(changed(self.data, normal=0.9)).get_ylim()[1], 2.7)

    def test_cross_section_upper_limit_uses_only_visible_valid_errors(self):
        data = changed(self.data, intensity_se=[-10, 1, np.nan])
        ax = render(data, quantity="intensity")
        segments = ax.containers[0].lines[2][0].get_segments()
        self.assertEqual(list(map(len, segments)), [0, 2, 0])
        self.assertGreater(ax.get_ylim()[1], 8)
        self.assertLess(
            render(data, quantity="intensity", show_uncertainty=False).get_ylim()[1], 1
        )

    def test_negative_tails_do_not_inflate_the_upper_limit(self):
        data = changed(self.data, normal=[0.01, 0, -100], real_se=[0, 0, 50])
        axis = render(data)
        self.assertLessEqual(axis.get_ylim()[0], -450.0)
        self.assertLess(axis.get_ylim()[1], 45.0)

    def test_peak_just_above_two_does_not_round_up_to_four(self):
        data = changed(
            self.data, normal=1.862556447388586 / 3, real_se=0.1683573809130417 / 3
        )
        self.assertTrue(2.03 < render(data).get_ylim()[1] < 2.5)

    def test_no_positive_finite_value_uses_the_small_fallback(self):
        for value in (-0.01, 0, np.nan, np.inf):
            axis = render(
                changed(self.data, normal=value, normal_plugin=value),
                show_uncertainty=False,
            )
            lo, hi = axis.get_ylim()
            self.assertTrue(np.isfinite([lo, hi]).all() and lo < hi and hi < 1)

    def test_near_zero_uses_both_finite_displayed_curves_over_the_entire_grid(self):
        for part, phase in (("imag", -1j), ("real", 1)):
            curves = [
                changed(self.curves[0], normal=phase * 1e-15),
                changed(self.curves[1], normal=[0, 0, 0, 0, -phase * 0.9]),
            ]
            axis = render(self.data, curves, component=part)
            assert_allclose(axis.lines[-2].get_ydata(), 3e-15)
            self.assertLessEqual(axis.get_ylim()[0], -2.7)

    def test_cross_section_threshold_uses_lambda_squared_and_residuals_are_fixed(self):
        curve = changed(self.curves[0], normal=1e-3)
        axis = render(self.data, [curve], quantity="intensity")
        assert_allclose(axis.lines[-1].get_ydata(), 9e-6)
        axis = render(
            changed(self.data, residual=-100, residual_se=200), quantity="residual"
        )
        self.assertLessEqual(axis.get_ylim()[0], -2700)
        assert_array_equal(axis.lines[-1].get_ydata(), 0)

    def test_axis_expansion_and_clipping_are_silent(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for q in ("normal", "intensity", "residual"):
                data = changed(self.data, **{q: -10})
                axis = render(data, quantity=q, ylim=(-1, 1))
                self.assertTrue(axis.lines[0].get_clip_on())
                self.assertTrue(np.all(axis.lines[0].get_ydata() < -1))

    def test_explicit_axis_overrides_take_precedence(self):
        axis = render(self.data, xlim=(-1, 3), ylim=(-2, 3))
        assert_array_equal(axis.get_xlim(), [-1, 3])
        assert_array_equal(axis.get_ylim(), [-2, 3])
        for invalid in (
            dict(index=3),
            dict(component="absolute"),
            dict(scale=0),
            dict(quantity="residual", component="imag"),
        ):
            with self.assertRaises(ValueError):
                render(self.data, **invalid)

    def test_horizontal_labels_and_zero_energy_titles(self):
        for units, symbol in (("width", "Gamma"), ("spacing", "/d"), ("energy", "[E]")):
            _, data = measured(self.root, "correlations", units=units, center=0.125)
            ax = render(data)
            self.assertIn(symbol, ax.get_xlabel())
            self.assertIn("E = 0.125", ax.get_title())
        self.assertIn("E = 0 ", render(self.data).get_title())

    def test_plotting_does_not_mutate_raw_saved_statistics(self):
        before = {k: v.copy() for k, v in self.data.payload.items()}
        with (
            patch("rmtpy.sampling.draw", side_effect=AssertionError),
            patch("rmtpy.api.predict", side_effect=AssertionError),
        ):
            for name in ("normal", "anomalous", "intensity", "gaussian", "residual"):
                render(self.data, quantity=name)
        for key, value in before.items():
            assert_array_equal(value, self.data.payload[key])

    def test_saved_figures_keep_calculated_limits_and_no_extra_padding(self):
        axis = render(self.data, self.curves)
        limits = axis.get_ylim()
        axis.figure.savefig(self.root / "correlations.png")
        assert_array_equal(axis.get_ylim(), limits)

    def test_signed_display_export_keeps_complex_covariance_and_support(self):
        path = self.root / "display.csv"
        api.export(self.data, selection="display", destination=path, component="imag")
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        for i, row in enumerate(rows[:3]):
            z = self.data.values["normal"][0, i, 0]
            self.assertEqual(complex(row["raw"]), z)
            self.assertEqual(float(row["displayed"]), -3 * z.imag)
            self.assertEqual(
                float(row["displayed_se"]), 3 * self.data.values["imag_se"][0, i, 0]
            )
            self.assertEqual(len(json.loads(row["support"])), int(row["retained"]))
            self.assertEqual(row["parent"], self.parent.id)
