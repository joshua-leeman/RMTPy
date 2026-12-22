import csv
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from tests.cdo_support import SavedStates, state_plan


class StatePresentation(SavedStates):
    def reopen(self, run, result):
        return api.load(api.attach(run, result), store=self.store)

    def test_saved_panels_errors_and_zoom_share_exact_clock(self):
        run = self.save(state_plan("Poisson", frame="GUE"))
        observed = self.reopen(
            run,
            api.estimate(
                run, statistic=dict(kind="populations"), uncertainty="delete_draw"
            ),
        )
        prediction = self.reopen(run, self.predict(run))
        analytic = self.reopen(run, self.predict(run, "analytical"))
        figures = Figure(figsize=(9, 13))
        axes = figures.subplots(4, 2, sharex=True).ravel()
        quantities = (
            "survival",
            "populations",
            "purity",
            "entropy",
            "distance",
            "hs_scaled_excess",
            "kl_normalized",
            "contrast",
        )
        with patch("rmtpy.families.states._evaluate", side_effect=AssertionError):
            for quantity, ax in zip(quantities, axes, strict=True):
                artists = api.plot(
                    observed,
                    predictions=[prediction, analytic],
                    axes=ax,
                    quantity=quantity,
                )
                expected = []
                if quantity in observed.values:
                    expected.append((observed, quantity))
                key = {"survival": "predicted_survival", "populations": "prediction"}.get(
                    quantity, quantity
                )
                if not expected or key != quantity:
                    expected.extend([(prediction, key), (analytic, key)])
                j = 0
                for source, name in expected:
                    for y, e in zip(
                        np.atleast_2d(source.values[name]),
                        np.atleast_2d(source.values[name + "_se"]),
                        strict=True,
                    ):
                        line, _, bars = artists[j].lines
                        j += 1
                        assert_array_equal(line.get_xdata(), observed.times)
                        assert_array_equal(line.get_ydata(), y)
                        assert_allclose(
                            np.array(bars[0].get_segments())[:, :, 1],
                            np.column_stack([y - e, y + e]),
                            rtol=0,
                            atol=1e-15,
                        )
                self.assertEqual(len(artists), j)
                self.assertEqual(ax.get_xscale(), "linear")
                self.assertIn("1/E", ax.get_xlabel())
                self.assertIn("5/5", ax.get_legend().get_title().get_text())
            axes[0].set_xlim(1, 3)
            assert_array_equal(axes[-1].get_xlim(), [1, 3])
            figures.savefig(self.store / "panels.png")
        self.assertGreater((self.store / "panels.png").stat().st_size, 5000)

    def test_invalid_comparison_and_unavailable_values(self):
        run = self.save()
        observed = api.estimate(
            run, statistic=dict(kind="populations"), uncertainty="delete_draw"
        )
        prediction = self.predict(run)
        ax = Figure().subplots()
        with self.assertRaises(ValueError):
            api.plot(
                observed,
                predictions=[self.predict(self.save(state_plan(seed=22)))],
                axes=ax,
            )
        with self.assertRaises(ValueError):
            api.plot(observed, predictions=[], axes=ax, quantity="contrast")
        (line,) = api.plot(observed, predictions=[prediction], axes=ax, quantity="kl")
        assert_array_equal(line.lines[0].get_xdata(), [0])
        self.assertIn("unavailable", line.get_label())
        path = self.store / "values.csv"
        api.export(prediction, selection="values_and_errors", destination=path)
        with path.open() as stream:
            table = list(csv.DictReader(stream))
        for row in table:
            self.assertEqual(row["parent_id"], run.id)
            self.assertEqual(row["time_unit"], "1/E")
            self.assertEqual(row["calibration"], "measured")
        for j in range(4):
            entries = [
                r for r in table if r["quantity"] == "prediction" and r["basis"] == str(j)
            ]
            assert_array_equal([float(r["time"]) for r in entries], prediction.times)
            assert_array_equal(
                [float(r["value"]) for r in entries], prediction.values["prediction"][j]
            )
            assert_array_equal(
                [float(r["se"]) for r in entries], prediction.values["prediction_se"][j]
            )
        kl = [r for r in table if r["quantity"] == "kl"]
        self.assertEqual(kl[1]["status"], "ok")
        self.assertEqual(kl[0]["status"], "unresolved_leakage")
        self.assertEqual(kl[0]["se_status"], "unavailable")
