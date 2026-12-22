import csv
import json
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, draws, sampling, solves
from rmtpy.families import spectra, states
from tests.cdo_support import SavedStates, state_plan


@contextmanager
def offline(*operations):
    with ExitStack() as stack:
        guards = [
            stack.enter_context(patch.object(module, name, side_effect=AssertionError))
            for module in (api, draws, sampling, solves, spectra, states)
            for name in ("sample", "draw", "_generator", "eigensystem", *operations)
            if name in vars(module)
        ]
        yield
        for guard in guards:
            guard.assert_not_called()


def estimate(run, **statistic):
    return api.estimate(
        run, statistic=statistic or dict(kind="populations"), uncertainty="delete_draw"
    )


class ResolutionViews(SavedStates):
    def publish(self, run, result):
        reopened = api.load(api.attach(run, result), store=self.store)
        self.assertEqual(reopened.details, result.details)
        for name, values in result.payload.items():
            assert_array_equal(reopened.payload[name], values)
        return reopened

    def table(self, result, selection="values_and_errors"):
        path = self.store / f"{result.id}-{selection}.csv"
        api.export(result, destination=path, selection=selection)
        with path.open() as stream:
            return list(csv.DictReader(stream))

    def test_saved_origin_mixed_and_unavailable_axes(self):
        for grid in ([0.0], [0.0, 1.0, 1e7], [1e7]):
            with self.subTest(grid=grid):
                run = self.save(state_plan(precision="float32", times=grid), range(1, 9))
                with offline():
                    observed = self.publish(run, estimate(run))
                    measured = self.publish(run, self.predict(run))
                    analytical = self.publish(run, self.predict(run, "analytical"))
                    spectrum = self.publish(
                        run,
                        estimate(run, kind="power", times=grid, window=None, single=0),
                    )
                    repeated = self.publish(
                        run, estimate(run, kind="power", times=[1.0], window=None)
                    )
                    self.assertEqual(repeated.status("ordinary"), "ok")
                    self.assertEqual(spectrum.retained, 8)
                    self.assertTrue(
                        np.isfinite(api.load(run.id, store=self.store).populations).all()
                    )
                available = np.array(grid) < 1e7
                expected = np.where(available, "ok", "phase_unresolved")
                self.assertEqual(
                    spectrum.status("ordinary"), "mixed" if len(grid) > 1 else expected[0]
                )
                for result, names in (
                    (
                        observed,
                        ("survival", "survival_se", "populations", "populations_spread"),
                    ),
                    (
                        measured,
                        (
                            "power",
                            "deficit",
                            "predicted_survival",
                            "prediction_se",
                            "contrast",
                            "contrast_se",
                        ),
                    ),
                    (
                        spectrum,
                        (
                            "ordinary",
                            "ordinary_se",
                            "ordinary_spread",
                            "connected",
                            "connected_se",
                            "plugin",
                            "single",
                            "deficit",
                            "deficit_se",
                        ),
                    ),
                ):
                    for name in names:
                        values = result.payload[name]
                        assert_array_equal(
                            result.point_status(name),
                            np.broadcast_to(expected, values.shape),
                        )
                        self.assertTrue(np.isnan(values[..., ~available]).all())
                        self.assertTrue(np.isfinite(values[..., available]).all())
                self.assertTrue(
                    np.isfinite(analytical.values["predicted_survival"]).all()
                )
                with offline("estimate", "predict", "_evaluate", "estimate_power"):
                    figure = Figure(figsize=(12, 7))
                    axes = figure.subplots(2, 2).ravel()
                    for axis, quantity in zip(
                        axes, (None, "contrast", "survival", "leakage"), strict=True
                    ):
                        artists = api.plot(
                            spectrum if not quantity else observed,
                            predictions=[measured] if quantity else [],
                            quantity=quantity,
                            axes=axis,
                        )
                        x = artists[0].lines[0].get_xdata()
                        if quantity == "leakage":
                            assert_array_equal(x, grid)
                            self.assertIn("raw diagnostic", artists[0].get_label())
                        else:
                            assert_array_equal(x, np.array(grid)[available])
                            markers = [
                                line
                                for line in axis.lines
                                if line.get_label() == "phase unresolved"
                            ]
                            if not available.all():
                                self.assertEqual(len(markers), 1)
                                assert_array_equal(markers[0].get_xdata(), [1e7])
                                self.assertLess(axis.get_xlim()[0], 1e7)
                                self.assertGreater(axis.get_xlim()[1], 1e7)
                    FigureCanvasAgg(figure).draw()
                    for result, selection in (
                        (measured, "values_and_errors"),
                        (spectrum, "all_series"),
                    ):
                        rows = self.table(result, selection)
                        late = [r for r in rows if float(r["time"]) == 1e7]
                        for row in late:
                            if row["role"] == "diagnostic":
                                self.assertIn(
                                    row["status"], ("diagnostic_only", "divergent")
                                )
                                self.assertTrue(row["value"])
                            else:
                                self.assertEqual(row["status"], "phase_unresolved")
                                self.assertFalse(
                                    row["value"] or row["spread"] or row["se"]
                                )
                                self.assertIn(
                                    row["se_status"],
                                    ("phase_unresolved", "not_applicable"),
                                )

    def test_external_phase_screen_and_pooled_reuse(self):
        plan = state_plan(
            "Poisson", frame="GUE", precision="float32", times=[0.0, 1.0, 1900.0]
        )
        low = [1, 7, 10, 20]
        high = [9, 13, 17, 19]
        a, b, c = (
            api.sample(plan, indices=indices, workers=1)
            for indices in (low[:2], low[2:], high)
        )
        with offline():
            a, b, c = (api.save(piece, store=self.store) for piece in (a, b, c))
            state = api.save(api.pool([b, a]), store=self.store)
            partial = api.save(api.pool([c, b]), store=self.store)
            self.assertLess(
                np.abs(state.energies).max() * 1900 * np.sqrt(np.finfo(np.float32).eps), 1
            )
            self.assertGreater(
                np.abs(c.energies).max() * 1900 * np.sqrt(np.finfo(np.float32).eps), 1
            )
            for run, reference, mode, overlap, expected, empirical in (
                (state, None, "measured", "paired", "ok", "ok"),
                (
                    state,
                    partial,
                    "measured",
                    "partial",
                    "reference_phase_unresolved",
                    "ok",
                ),
                (state, c, "measured", "independent", "reference_phase_unresolved", "ok"),
                (state, c, "fixed", "independent", "reference_phase_unresolved", "ok"),
                (c, state, "measured", "independent", "ok", "phase_unresolved"),
            ):
                result = self.publish(run, self.predict(run, mode, reference))
                self.assertEqual(result.details["overlap"], overlap)
                for key in ("prediction", "prediction_se"):
                    assert_array_equal(result.point_status(key)[:, -1], [expected] * 4)
                self.assertEqual(result.point_status("survival")[-1], empirical)
                observed = estimate(run)
                with offline("estimate", "predict", "_evaluate", "estimate_power"):
                    axis = Figure().subplots()
                    measured, calibrated = api.plot(
                        observed, predictions=[result], axes=axis
                    )
                    for artist, status in ((measured, empirical), (calibrated, expected)):
                        times = result.times if status == "ok" else result.times[:2]
                        assert_array_equal(artist.lines[0].get_xdata(), times)
                    rows = self.table(result)
                (row,) = [
                    r
                    for r in rows
                    if r["quantity"] == "contrast" and float(r["time"]) == 1900
                ]
                self.assertEqual(
                    row["status"], expected if empirical == "ok" else empirical
                )
                self.assertEqual(row["se_status"], row["status"])
                self.assertEqual(
                    json.loads(row["reference_ids"]),
                    [] if reference is None else [reference.id],
                )

    def test_positive_complement_and_exported_delete_draw_errors(self):
        t = 5e-9
        run = self.save(
            state_plan("Poisson", frame="GUE", times=[-t, 0.0, t]), range(1, 9)
        )
        deficits = np.array(
            [
                sum(np.sin((a - b) * t / 2) ** 2 for a, b in combinations(row, 2)) / 4
                for row in run.energies
            ]
        )
        se = deficits.std(ddof=1) / np.sqrt(len(deficits))
        with offline():
            power = self.publish(
                run, estimate(run, kind="power", times=[-t, 0.0, t], window=None)
            )
            uniform = self.publish(
                run,
                api.predict(
                    run, model=dict(law="uniform", times=[-t, 0.0, t]), reference=None
                ),
            )
            for result, expected in ((power, deficits.mean()), (uniform, 1e-16 / 4)):
                rows = [
                    r
                    for r in self.table(result, "all_series")
                    if r["quantity"] == "deficit"
                ]
                assert_allclose(
                    [float(r["value"]) for r in rows],
                    [expected, 0, expected],
                    rtol=1e-13,
                    atol=0,
                )
                if result is power:
                    assert_allclose(
                        [float(r["se"]) for r in rows], [se, 0, se], rtol=1e-13, atol=0
                    )
            for law in ("analytical", "measured", "fixed"):
                result = self.publish(run, self.predict(run, law))
                rows = self.table(result)
                q = [
                    r for r in rows if r["quantity"] == "prediction" and r["basis"] == "1"
                ]
                expected = 1e-16 / 15 if law == "analytical" else 4 * deficits.mean() / 15
                assert_allclose(
                    [float(r["value"]) for r in q],
                    [expected, 0, expected],
                    rtol=1e-13,
                    atol=0,
                )
                error = 4 * se / 15 if law == "measured" else 0
                assert_allclose(
                    [float(r["se"]) for r in q], [error, 0, error], rtol=1e-13, atol=0
                )
                for row in rows:
                    if row["quantity"] in ("kl", "kl_excess") and float(row["time"]):
                        self.assertEqual(row["status"], "ok")
                        self.assertGreater(float(row["value"]), 0)

    def test_reject_impossible_claims_and_inconsistent_uncertainty(self):
        run = self.save(state_plan(precision="float32", times=[1.0, 1e7]))
        measured = self.predict(run)
        for name, value, index in (
            ("hs", -1e-12, 0),
            ("entropy", -1e-12, 0),
            ("purity", 1 + 1e-12, 0),
            ("survival_se", 0.0, 1),
        ):
            values = measured.values.copy()
            values[name] = values[name].copy()
            values[name][index] = value
            corrupted = replace(measured, values=values, calculation_digest=None)
            with self.assertRaises(ValueError):
                api.attach(run, corrupted)
            with self.assertRaises(ValueError):
                self.table(corrupted)
        self.assertEqual(self.publish(run, measured).point_status("hs")[0], "ok")

    def test_bulk_outside_probability_domain(self):
        run = self.save(state_plan(times=[1e-16, 1e-5, 1.0]))
        result = self.publish(run, self.predict(run, "analytical"))
        self.assertLess(abs(result.values["power"][0] - 1), 8 * np.finfo(float).eps)
        self.assertLess(result.values["deficit"][0], 0)
        for key in ("power", "deficit", "power_se", "deficit_se"):
            assert_array_equal(
                result.point_status(key),
                ["outside_unit_interval", "outside_unit_interval", "ok"],
            )
        self.assertEqual(result.point_status("predicted_survival")[0], "unsupported")
        (points,) = api.plot(
            estimate(run),
            predictions=[result],
            quantity="power",
            axes=Figure().subplots(),
        )
        assert_array_equal(points.lines[0].get_xdata(), [1.0])
