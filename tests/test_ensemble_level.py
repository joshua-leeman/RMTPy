import csv
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from rmtpy import api, ensemble, reduction, sampling
from rmtpy.ensembles import GUE
from rmtpy.families import transmission


def experiment():
    model = GUE(num_majoranas=6, seed=91013001, max_spectral_polynomial_degree=0)
    W = np.array([[1, 1j, 0], [0, 1, 0.25], [0.5, 0, 1], [0, 0, 0]])
    return api.plan(
        model,
        "transmission",
        sequence=model.sequence,
        measurements=dict(
            fields=("amplitudes",),
            coordinate="raw",
            contacts=W,
            energies=(-0.1875,),
            multipliers=(0.375,),
            columns=(2,),
        ),
    )


class ChannelLevelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.store = self.root / "results"
        self.rows = self.root / "rows"
        self.scratch = self.root / "scratch"
        for path in (self.store, self.rows, self.scratch):
            path.mkdir()
        self.plan = experiment()

    def calculate(self, count=7, channel=2, **options):
        return api.ensemble(
            self.plan, count=count, channel=channel, store=self.store, **options
        )

    def controlled(self, values):
        observe = reduction.observation

        def select(plan, selection, row):
            value = values[row.index - 1]
            evidence = row.evidence.copy()
            amplitudes = row.amplitudes.copy()
            if value is None:
                evidence[0, 0, 0] = transmission.REASONS.index("size_limit")
            else:
                amplitudes[0, 0, plan.slots.index((2, 2))] = value
            return observe(
                plan, selection, replace(row, amplitudes=amplitudes, evidence=evidence)
            )

        with patch.object(reduction, "observation", select):
            obj = self.calculate(len(values))
        self.assertEqual(obj, api.load(obj.id, store=self.store))
        return obj

    def test_one_physical_setting_nonorthogonal_contacts(self):
        run = api.save(
            api.sample(self.plan, indices=range(1, 8), workers=1), store=self.rows
        )
        reference = api.estimate(
            run, statistic=dict(kind="transmission"), uncertainty="delete_draw"
        )
        solves = transmission.solves
        with (
            patch.object(solves, "amplitudes", wraps=solves.amplitudes) as requested,
            patch.object(
                transmission, "_physical", wraps=transmission._physical
            ) as sensitive,
        ):
            obj = self.calculate()
        self.assertEqual(requested.call_count + sensitive.call_count, 7)
        for call in requested.call_args_list:
            self.assertEqual(call.kwargs["multiplier"], 0.375)
            self.assertEqual(tuple(call.args[0].energies), (-0.1875,))
        for call in sensitive.call_args_list:
            self.assertEqual(call.args[3:5], (-0.1875, 0.375))
        self.assertEqual(obj.metadata["observable"], "T")
        self.assertIsNone(obj.metadata["contrast"])
        self.assertEqual(obj.metadata["plan"]["contact_record"], self.plan.contact_record)
        self.assertEqual(obj.metadata["setting_retained"], [7])
        for i, (point, error) in enumerate((("estimate", "se"), ("plugin", "plugin_se"))):
            for key, field in ((point, "T"), (error, "T_se")):
                target = reference.values[field][i, 0, 0, 2]
                self.assertAlmostEqual(obj.values[key], target, delta=2e-15 * abs(target))
        self.assertEqual(obj, api.load(obj.id, store=self.store))

    def test_level_request_rejections_precede_sampling(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for options in (
                dict(channel=True),
                dict(channel=-1),
                dict(channel=3),
                dict(channel=0.0),
                dict(groups=3),
                dict(direction=(0, 1)),
                dict(contrast=(1, 0)),
                dict(contrast=()),
                dict(contrast=(0, 0)),
            ):
                with self.assertRaises(ValueError):
                    self.calculate(**options)
            missing = replace(self.plan)
            missing.__dict__["slots"] = ((0, 0),)
            for plan in (
                missing,
                replace(self.plan, energies=(1.0, 2.0)),
                replace(self.plan, multipliers=(0.25, 1.0)),
                replace(self.plan, multipliers=(0.25, 0.5, 1.0)),
            ):
                with self.assertRaises(ValueError):
                    api.ensemble(plan, channel=2, count=3, store=self.store)
        self.assertFalse(list(self.store.iterdir()))

    def test_gaps_and_field_support(self):
        for n, status in enumerate(
            ("no_usable_draws", "insufficient_draws", "insufficient_deletions", "ok")
        ):
            obj = self.controlled([None] + [1j] * n + [None])
            self.assertEqual(
                obj.metadata["failures"], [[1, ["size_limit"]], [n + 2, ["size_limit"]]]
            )
            self.assertEqual(obj.metadata["retained"], n)
            self.assertEqual(obj.metadata["count"], n + 2)
            self.assertEqual(obj.metadata["status"], status)
            self.assertEqual(
                obj.values,
                dict(
                    estimate=0 if n >= 2 else None,
                    plugin=0 if n else None,
                    se=0 if n >= 3 else None,
                    plugin_se=0 if n >= 2 else None,
                ),
            )

    def test_finite_outside_range_and_tiny_errors(self):
        obj = self.controlled([1, -1, 1j, -1j])
        self.assertEqual(obj.metadata["status"], "outside_unit_interval")
        self.assertEqual(obj.values, dict(estimate=4 / 3, plugin=1, se=0, plugin_se=0))
        small = self.controlled([i * 2.0**-290 for i in range(1, 8)])
        unavailable = self.controlled([i * 2.0**-550 for i in range(1, 8)])
        for field in ("se", "plugin_se"):
            self.assertGreater(small.values[field], 0)
            self.assertEqual(small.values[field] ** 2, 0)
            self.assertIsNone(unavailable.values[field])
        self.assertEqual(unavailable.metadata["status"], "range")

    def test_identity_and_support_on_reopen(self):
        obj = self.calculate()
        for change in (
            dict(observable="delta_T"),
            dict(contrast=[1, 0]),
            dict(method="other"),
            dict(units="E"),
            dict(setting_retained=[7, 7]),
            dict(failures=[[1, ["ok"]]]),
            dict(failures=[[1, ["ok", "solver"]]]),
            dict(retained=5),
            dict(status="range"),
            dict(plan=obj.metadata["plan"] | dict(multipliers=[0.25])),
        ):
            with self.assertRaises(ValueError):
                ensemble.validate_record(
                    dict(metadata=obj.metadata | change, values=obj.values)
                )
        for change in (dict(plugin_se=-1.0), dict(se=None), dict(moments=[])):
            with self.assertRaises(ValueError):
                ensemble.validate_record(
                    dict(metadata=obj.metadata, values=obj.values | change)
                )

    def test_foreign_checkpoint_and_zero_redraw_publication(self):
        with (
            patch.object(os, "link", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate(scratch=self.scratch)
        (checkpoint,) = self.scratch.glob("*/checkpoint.json")
        payload = checkpoint.read_bytes()
        state = ensemble._read_checkpoint(checkpoint)
        self.assertEqual(state["completed"], 7)
        paired = replace(self.plan, multipliers=(0.5, 1.0))
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for plan, channel in (
                (paired, 2),
                (self.plan, 1),
                (replace(self.plan, energies=(0.25,)), 2),
                (replace(self.plan, multipliers=(0.5,)), 2),
            ):
                with self.assertRaises(ValueError):
                    api.ensemble(
                        plan,
                        count=7,
                        store=self.store,
                        channel=channel,
                        scratch=self.scratch,
                        resume=True,
                    )
                spec = ensemble._specification(
                    plan,
                    7,
                    None,
                    None,
                    dict(ensemble.environment()),
                    channel,
                    (1, 0) if plan is paired else None,
                )
                with self.assertRaisesRegex(ValueError, "Mismatched checkpoint"):
                    ensemble.Reduction(spec).restore(state)
                self.assertEqual(checkpoint.read_bytes(), payload)
            result = self.calculate(scratch=self.scratch, resume=True, max_attempts=0)
        self.assertFalse(list(self.scratch.iterdir()))
        self.assertEqual(result, api.load(result.id, store=self.store))
        self.assertEqual(
            set(json.loads(next(self.store.iterdir()).read_bytes())),
            {"metadata", "values"},
        )

    def test_fixed_prediction_binds_physical_inputs_and_parent(self):
        obj = self.calculate()
        other = self.calculate(count=6)
        model = {
            k: obj.metadata[k]
            for k in ("measurement_id", "units", "observable", "channel", "contrast")
        }
        model.update(law="fixed", source="Fixed control", value=0.25)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            fixed = api.predict(obj, model=model, reference=None)
            for change in (
                dict(observable="delta_T"),
                dict(contrast=[1, 0]),
                dict(channel=1),
                dict(units="E"),
                dict(law="estimated"),
                dict(
                    measurement_id=replace(self.plan, multipliers=(0.5,)).measurement_id
                ),
                dict(measurement_id=replace(self.plan, energies=(0.0,)).measurement_id),
            ):
                with self.assertRaises(ValueError):
                    api.predict(obj, model=model | change, reference=None)
            with self.assertRaises(ValueError):
                api.attach(other, fixed)
            with (
                patch.object(os, "link", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                api.attach(obj, fixed)
            self.assertEqual(obj, api.load(obj.id, store=self.store))
            key = api.attach(obj, fixed)
            self.assertEqual(api.load(key, store=self.store), fixed)

    def test_level_plot_and_csv_without_rows(self):
        obj = self.controlled([0.25j, None, 0.75, -0.5, 1])
        axes = Figure().subplots()
        output = self.root / "values.csv"
        with patch.object(sampling, "draw", side_effect=AssertionError):
            result = api.load(obj.id, store=self.store)
            artists = api.plot(result, predictions=[], axes=axes)
            api.export(result, selection="values_and_errors", destination=output)
            with self.assertRaises(ValueError):
                api.export(
                    result, selection="amplitudes", destination=self.root / "absent.csv"
                )
        self.assertEqual(axes.get_ylabel(), "T2 (m=0.375, E=-0.1875) [1]")
        self.assertLess(
            artists[0].lines[0].get_xdata()[0], artists[1].lines[0].get_xdata()[0]
        )
        self.assertEqual(axes.get_xticklabels()[0].get_text(), "4 of 5 Hamiltonians")
        with output.open() as stream:
            (row,) = csv.DictReader(stream)
        self.assertEqual(row["observable"], "T")
        self.assertEqual(row["energy_unit"], "E")
        self.assertEqual(row["channel"], "2")
        self.assertEqual(row["failures"], str([[2, ["size_limit"]]]))
        for artist, (point, error) in zip(
            artists, (("estimate", "se"), ("plugin", "plugin_se")), strict=True
        ):
            y, se = result.values[point], result.values[error]
            self.assertEqual((float(row[point]), float(row[error])), (y, se))
            self.assertIn("descriptive SE", artist.get_label())
            self.assertEqual(list(artist.lines[0].get_ydata()), [y])
            self.assertEqual(
                list(artist.lines[2][0].get_segments()[0][:, 1]), [y - se, y + se]
            )
