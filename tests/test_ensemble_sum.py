import csv
import json
import os
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from rmtpy import api, ensemble, ensemble_store, reduction, sampling
from rmtpy.ensembles import GOE
from rmtpy.families import transmission
from rmtpy.transmission_moments import TransmissionMoments
from tests.test_ensemble_level import experiment
from tests.test_ensemble_results import specification


def accumulate(rows):
    total = TransmissionMoments.empty_sum(2)
    for row in rows:
        total = total.merge(TransmissionMoments.diagonal(row))
    return total


class TransmissionSum(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.store, self.scratch = self.root / "results", self.root / "work"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = experiment()

    def calculate(self, count=7, **options):
        return api.ensemble(
            self.plan, count=count, store=self.store, observable="sum_T", **options
        )

    def test_joint_deletion_and_sum_range(self):
        z = [-1, -1, 1j, -1j]
        aligned = accumulate(zip(z, z, strict=True))
        shifted = accumulate(zip(z, z[2:] + z[:2], strict=True))
        self.assertEqual(aligned.exact(True), (2, Fraction(4, 3)))
        self.assertEqual(aligned.exact(False), (Fraction(3, 2), Fraction(16, 27)))
        self.assertEqual(shifted.exact(True), (2, 0))
        self.assertEqual(shifted.exact(False), (Fraction(3, 2), 0))
        self.assertEqual(shifted.estimates()[1]["status"], "ok")
        high = accumulate([(x, x) for x in (1, -1, 1j, -1j)])
        self.assertEqual(high.exact(True), (Fraction(8, 3), 0))
        self.assertEqual(high.estimates()[1]["status"], "outside_sum_range")
        low = accumulate([(1 + 2**-52, -1)] * 4)
        self.assertLess(low.estimates()[0]["plugin"], 0)
        self.assertEqual(low.estimates()[1]["status"], "outside_sum_range")

    def test_tiny_errors_survive_reordered_restored_partitions(self):
        for exponent in (-290, -550):
            rows = [(j * 2.0**exponent, 0.75j) for j in (0, 1, 2, 3, -1)]
            total = accumulate([])
            for part in (rows[2:], [], rows[1:2], rows[:1]):
                record = json.loads(json.dumps(accumulate(part).record()))
                total = total.merge(TransmissionMoments.restore(record, channels=2))
            self.assertEqual(total, accumulate(reversed(rows)))
            values, support = total.estimates()
            for key in ("se", "plugin_se"):
                if exponent == -290:
                    self.assertGreater(values[key], 0)
                    self.assertEqual(values[key] ** 2, 0)
                else:
                    self.assertIsNone(values[key])
                    self.assertEqual(support["status"], "range")
        with self.assertRaises(ValueError):
            total.merge(TransmissionMoments.pair(0, 1))
        with self.assertRaises(ValueError):
            TransmissionMoments.diagonal([1, complex(0, np.nan)])

    def test_nonorthogonal_basis_one_solve_per_draw_and_diagonal_slots(self):
        rows = self.root / "rows"
        rows.mkdir()
        run = api.save(api.sample(self.plan, indices=range(1, 8), workers=1), store=rows)
        reference = api.estimate(
            run, statistic=dict(kind="transmission"), uncertainty="delete_draw"
        )
        with (
            patch.object(sampling, "draw", wraps=sampling.draw) as draws,
            patch.object(
                transmission.solves, "amplitudes", wraps=transmission.solves.amplitudes
            ) as ordinary,
            patch.object(
                transmission, "_physical", wraps=transmission._physical
            ) as sensitive,
        ):
            obj = self.calculate()
        self.assertEqual(draws.call_count, 7)
        self.assertEqual(ordinary.call_count + sensitive.call_count, 7)
        self.assertEqual(obj.metadata["channels"], [0, 1, 2])
        self.assertEqual(obj.metadata["plan"]["contact_record"], self.plan.contact_record)
        self.assertEqual(obj.metadata["measurement_id"], self.plan.measurement_id)
        for i, keys in enumerate((("estimate", "se"), ("plugin", "plugin_se"))):
            for key, field in zip(keys, ("sum_T", "sum_T_se"), strict=True):
                target = reference.values[field][i, 0, 0]
                self.assertAlmostEqual(obj.values[key], target, delta=2e-15 * abs(target))
        self.assertEqual(
            obj, self.calculate(workers=2, scratch=self.scratch, checkpoint_every=3)
        )
        self.assertEqual(len(list(self.store.iterdir())), 1)
        row = run.rows[0]
        reordered = replace(self.plan)
        reordered.__dict__["slots"] = self.plan.slots[::-1]
        amplitudes = row.amplitudes[..., ::-1].copy()
        for k, (a, b) in enumerate(reordered.slots):
            if a != b:
                amplitudes[0, 0, k] = 1j
        moved = replace(row, amplitudes=amplitudes)
        self.assertEqual(
            reduction.observation(reordered, "sum_T", moved),
            reduction.observation(self.plan, "sum_T", row),
        )

    def test_reject_conflicts_before_sampling(self):
        missing = replace(self.plan)
        missing.__dict__["slots"] = self.plan.slots[1:]
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for options in (
                dict(channel=0),
                dict(contrast=(1, 0)),
                dict(groups=3),
                dict(direction=(0, 1)),
            ):
                with self.assertRaises(ValueError):
                    self.calculate(**options)
            for plan in (
                missing,
                replace(self.plan, energies=(0.0, 1.0)),
                replace(self.plan, multipliers=(0.5, 1.0)),
                specification("delays"),
                specification("enhancement"),
            ):
                with self.assertRaises(ValueError):
                    api.ensemble(plan, count=3, store=self.store, observable="sum_T")
            for observable in ("flux", "delta_T", "", (0, 1)):
                with self.assertRaises(ValueError):
                    api.ensemble(
                        self.plan, count=3, store=self.store, observable=observable
                    )
        self.assertFalse(list(self.store.iterdir()))

    def test_common_mask_distinguishes_failure_from_zero(self):
        original = reduction.observation

        def control(plan, selection, row):
            evidence = row.evidence.copy()
            amplitudes = np.zeros_like(row.amplitudes)
            if row.index in (1, 3):
                evidence[0, 0, 0] = transmission.REASONS.index("size_limit")
                amplitudes[0, 0, 1] = np.nan
            return original(
                plan, selection, replace(row, evidence=evidence, amplitudes=amplitudes)
            )

        with patch.object(reduction, "observation", control):
            for n, reason in enumerate(
                ("no_usable_draws", "insufficient_draws", "insufficient_deletions", "ok")
            ):
                obj = self.calculate(1 if n == 0 else n + 2)
                m = obj.metadata
                self.assertEqual(m["setting_retained"], [n])
                self.assertEqual(m["status"], reason)
                self.assertEqual(
                    m["failures"], [[i, ["size_limit"]] for i in ((1, 3) if n else (1,))]
                )
                self.assertEqual(
                    obj.values,
                    dict(
                        estimate=3 if n >= 2 else None,
                        se=0 if n >= 3 else None,
                        plugin=3 if n else None,
                        plugin_se=0 if n >= 2 else None,
                    ),
                )
                self.assertEqual(api.load(obj.id, store=self.store), obj)

    def test_small_sample_keeps_outlier_and_missing_error_visible(self):
        observe = reduction.observation

        def opposed(plan, selection, row):
            amplitudes = np.full_like(row.amplitudes, (-1) ** row.index)
            return observe(plan, selection, replace(row, amplitudes=amplitudes))

        with patch.object(reduction, "observation", opposed):
            obj = self.calculate(2)
        self.assertEqual(obj.metadata["status"], "insufficient_deletions")
        self.assertEqual(obj.metadata["outside_sum_range"], ["estimate"])
        self.assertEqual(obj.values, dict(estimate=6, se=None, plugin=3, plugin_se=0))
        axes = Figure().subplots()
        api.plot(obj, predictions=[], axes=axes)
        self.assertIn("outside sum range", axes.get_title())
        output = self.root / "opposed.csv"
        api.export(obj, selection="values_and_errors", destination=output)
        with output.open() as stream:
            (row,) = csv.DictReader(stream)
        self.assertEqual(row["outside_sum_range"], "['estimate']")
        self.assertEqual(row["se"], "")
        self.assertEqual(float(row["plugin_se"]), 0)
        with self.assertRaises(ValueError):
            ensemble.validate_record(
                dict(
                    metadata=obj.metadata | dict(outside_sum_range=[]), values=obj.values
                )
            )

    def test_one_channel_distinct_request_and_prediction(self):
        model = GOE(num_majoranas=6, seed=652141)
        self.plan = api.plan(
            model,
            "transmission",
            sequence=model.sequence,
            measurements=dict(
                coordinate="raw",
                fields=("amplitudes",),
                contacts=np.eye(4, 1),
                multipliers=(1.0,),
                energies=(0.137,),
            ),
        )
        obj = self.calculate()
        level = api.ensemble(self.plan, count=7, store=self.store)
        self.assertEqual(level.values, obj.values)
        self.assertNotEqual(level.id, obj.id)
        fixed = dict(
            law="fixed",
            value=0.5,
            source="test",
            units="1",
            observable="sum_T",
            channels=[0],
            measurement_id=self.plan.measurement_id,
        )
        with patch.object(sampling, "draw", side_effect=AssertionError):
            pred = api.predict(obj, model=fixed, reference=None)
            for change in (
                dict(channel=0),
                dict(observable="T"),
                dict(channels=[1]),
                dict(contrast=None),
                dict(units="E"),
            ):
                with self.assertRaises(ValueError):
                    api.predict(obj, model=fixed | change, reference=None)
            with self.assertRaises(ValueError):
                api.attach(level, pred)
            with (
                patch.object(os, "link", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                api.attach(obj, pred)
            self.assertEqual(api.load(obj.id, store=self.store), obj)
            self.assertEqual(api.load(api.attach(obj, pred), store=self.store), pred)

    def test_corrupt_checkpoint_rejected_before_resume(self):
        with (
            patch.object(sampling, "draw", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate(scratch=self.scratch)
        (path,) = self.scratch.glob("*/checkpoint.json")
        state = ensemble._read_checkpoint(path)
        record = state["moments"][0][0]
        self.assertEqual(len(record), 36)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for change in (
                dict(moments=[[record[:-1]]]),
                dict(moments=[[[*record[:-1], "1"]]]),
                dict(work="0" * 64),
                dict(retries=[["draw", 2]]),
                dict(retries=[["publication", 0]]),
                dict(failures={}),
                dict(completed=True),
            ):
                bad = state | change
                path.write_bytes(
                    ensemble_store.encode(
                        dict(state=bad, digest=ensemble_store.identity(bad))
                    )
                )
                with self.assertRaises(ValueError):
                    self.calculate(scratch=self.scratch, resume=True)
                self.assertTrue(path.exists())
        self.assertFalse(list(self.store.iterdir()))

    def test_complete_checkpoint_republishes_only_requested_summary(self):
        with (
            patch.object(os, "link", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate(scratch=self.scratch)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                api.ensemble(
                    self.plan,
                    count=7,
                    store=self.store,
                    scratch=self.scratch,
                    resume=True,
                )
            obj = self.calculate(scratch=self.scratch, resume=True, max_attempts=0)
        self.assertFalse(list(self.scratch.iterdir()))
        (path,) = self.store.iterdir()
        record = json.loads(path.read_bytes())
        self.assertEqual(set(record), {"metadata", "values"})
        for change in (
            dict(channels=[2, 1, 0]),
            dict(observable="T"),
            dict(channel=None),
            dict(contrast=[]),
            dict(status="range"),
            dict(setting_retained=[6]),
            dict(moments=[]),
        ):
            with self.assertRaises(ValueError):
                ensemble.validate_record(
                    dict(metadata=obj.metadata | change, values=obj.values)
                )

    def test_plot_and_export_after_reopening(self):
        obj = self.calculate()
        axes = Figure().subplots()
        output = self.root / "sum.csv"
        with patch.object(sampling, "draw", side_effect=AssertionError):
            obj = api.load(obj.id, store=self.store)
            artists = api.plot(obj, predictions=[], axes=axes)
            api.export(obj, selection="values_and_errors", destination=output)
        with output.open() as stream:
            (row,) = csv.DictReader(stream)
        self.assertEqual(row["channels"], "[0, 1, 2]")
        self.assertEqual(row["observable"], "sum_T")
        self.assertEqual(row["energy_unit"], "E")
        self.assertEqual(axes.get_ylabel(), "TΣ (C=3, m=0.375, E=-0.1875) [1]")
        self.assertEqual(axes.get_xticklabels()[0].get_text(), "7 of 7 Hamiltonians")
        self.assertLess(
            artists[0].lines[0].get_xdata()[0], artists[1].lines[0].get_xdata()[0]
        )
        for artist, (point, error) in zip(
            artists, (("estimate", "se"), ("plugin", "plugin_se")), strict=True
        ):
            y, se = obj.values[point], obj.values[error]
            self.assertEqual((float(row[point]), float(row[error])), (y, se))
            self.assertEqual(
                list(artist.lines[2][0].get_segments()[0][:, 1]), [y - se, y + se]
            )
