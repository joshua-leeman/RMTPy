import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rmtpy import api, ensemble, reduction, sampling
from rmtpy.ensembles import GOE


def experiment():
    model = GOE(num_majoranas=6, seed=652141)
    return api.plan(
        model,
        "transmission",
        sequence=model.sequence,
        measurements=dict(
            fields=("amplitudes",),
            coordinate="raw",
            contacts=np.eye(4, 2),
            multipliers=(0.5, 1.0),
            energies=(0.137,),
        ),
    )


class ChannelChangeTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.store, self.scratch, self.rows = (
            root / x for x in ("results", "scratch", "rows")
        )
        for path in (self.store, self.scratch, self.rows):
            path.mkdir()
        self.plan = experiment()

    def calculate(self, count=16, **settings):
        return api.ensemble(self.plan, count=count, store=self.store, **settings)

    def test_both_channels_and_orders_against_public_rows(self):
        run = api.save(
            api.sample(self.plan, indices=range(1, 17), workers=1), store=self.rows
        )
        row = api.estimate(
            run,
            statistic=dict(kind="transmission", contrast=(1, 0)),
            uncertainty="delete_draw",
        )
        for channel in (0, 1):
            obj = self.calculate(channel=channel)
            reverse = self.calculate(channel=channel, contrast=(0, 1))
            for i, (point, error) in enumerate(
                (("estimate", "se"), ("plugin", "plugin_se"))
            ):
                for key, field in ((point, "delta_T"), (error, "delta_T_se")):
                    target = row.values[field][i, 0, channel]
                    self.assertAlmostEqual(
                        obj.values[key], target, delta=2e-15 * abs(target)
                    )
                self.assertEqual(reverse.values[point], -obj.values[point])
                self.assertEqual(reverse.values[error], obj.values[error])
            self.assertEqual(obj.metadata["channel"], channel)
            self.assertEqual(obj.metadata["contrast"], [1, 0])
            self.assertEqual(obj.metadata["units"], "1")
            self.assertEqual(obj.metadata["setting_retained"], [16, 16])
            self.assertEqual(obj.metadata["retained"], 16)
            self.assertEqual(obj, api.load(obj.id, store=self.store))
        self.assertEqual(len(list(self.store.iterdir())), 4)

    def test_exclusions_keep_original_indices_and_missing_fields(self):
        original = reduction.observation

        def refuse(plan, selection, row):
            if row.index in (1, 3, 4):
                evidence = row.evidence.copy()
                evidence[int(row.index != 1), 0, 0] = 3
                row = replace(row, evidence=evidence)
            return original(plan, selection, row)

        with patch.object(reduction, "observation", refuse):
            empty = self.calculate(1)
            single = self.calculate(4)
            two = self.calculate(5)
        self.assertEqual(empty.metadata["status"], "no_usable_draws")
        self.assertTrue(all(v is None for v in empty.values.values()))
        self.assertEqual(single.metadata["status"], "insufficient_draws")
        self.assertEqual(
            {k for k, v in single.values.items() if v is not None}, {"plugin"}
        )
        self.assertEqual(two.metadata["status"], "insufficient_deletions")
        self.assertEqual({k for k, v in two.values.items() if v is None}, {"se"})
        self.assertEqual(two.metadata["retained"], 2)
        self.assertEqual(two.metadata["setting_retained"], [4, 3])
        self.assertEqual(
            two.metadata["failures"],
            [[1, ["singular", "ok"]], [3, ["ok", "singular"]], [4, ["ok", "singular"]]],
        )

    def test_reject_unmeasured_or_mismatched_inputs(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for settings in (
                dict(channel=True),
                dict(channel=2),
                dict(contrast=(1, 1)),
                dict(contrast=(True, 0)),
                dict(groups=3),
                dict(direction=(0, 1)),
            ):
                with self.assertRaises(ValueError):
                    self.calculate(**settings)
            missing = replace(self.plan)
            missing.__dict__["slots"] = ((1, 1),)
            for plan in (
                missing,
                replace(self.plan, energies=(0.0, 1.0)),
                replace(self.plan, multipliers=(1.0, 0.5)),
            ):
                with self.assertRaises(ValueError):
                    api.ensemble(plan, count=3, store=self.store)
        self.assertEqual(list(self.store.iterdir()), [])

    def test_resume_uneven_prefix_and_parallel(self):
        baseline = self.calculate(11)
        original = sampling.draw

        def stop(sequence, *, index, frame):
            if index == 5:
                raise KeyboardInterrupt
            return original(sequence, index=index, frame=frame)

        with patch.object(sampling, "draw", stop), self.assertRaises(KeyboardInterrupt):
            self.calculate(11, scratch=self.scratch, checkpoint_every=4)
        (path,) = self.scratch.glob("*/checkpoint.json")
        state = ensemble._read_checkpoint(path)
        self.assertEqual(state["completed"], 4)
        self.assertEqual(len(state["moments"][0][0]), 21)
        with self.assertRaises(ValueError):
            self.calculate(11, scratch=self.scratch, resume=True, channel=1)
        with patch.object(sampling, "draw", wraps=original) as draws:
            recovered = self.calculate(
                11, scratch=self.scratch, resume=True, max_attempts=7
            )
        self.assertEqual(
            [c.kwargs["index"] for c in draws.call_args_list], list(range(5, 12))
        )
        self.assertEqual(baseline, recovered)
        parallel = self.calculate(11, scratch=self.scratch, workers=2, checkpoint_every=3)
        self.assertEqual(parallel, baseline)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_post_link_error_and_zero_draw_reopen(self):
        read = Path.read_bytes
        visible = []

        def fail(path):
            data = read(path)
            if path.parent == self.store and path.name.startswith("ensemble-"):
                visible.append(path.stem)
                raise OSError("after link")
            return data

        with (
            patch.object(Path, "read_bytes", fail),
            patch.object(sampling, "draw", wraps=sampling.draw) as draws,
            self.assertRaises(OSError),
        ):
            self.calculate(7, scratch=self.scratch, max_inodes=3)
        self.assertEqual(draws.call_count, 7)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(os, "link", side_effect=AssertionError),
        ):
            obj = self.calculate(
                7, scratch=self.scratch, max_inodes=3, resume=True, max_attempts=0
            )
        self.assertEqual(visible, [obj.id, obj.id])
        self.assertEqual([p.stem for p in self.store.iterdir()], [obj.id])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_reference_semantics_and_record_validation(self):
        obj = self.calculate()
        model = {
            k: obj.metadata[k]
            for k in ("measurement_id", "units", "channel", "contrast", "observable")
        }
        model.update(law="fixed", source="fixed zero", value=0.0)
        pred = api.predict(obj, model=model, reference=None)
        for change in (
            dict(channel=1),
            dict(channel=False),
            dict(contrast=[0, 1]),
            dict(observable="flux"),
            dict(units="1/E"),
            dict(law="estimated"),
            dict(measurement_id="wrong"),
        ):
            with self.assertRaises(ValueError):
                api.predict(obj, model=model | change, reference=None)
        with self.assertRaises(ValueError):
            api.attach(self.calculate(channel=1), pred)
        for change in (
            dict(setting_retained=[16, 14]),
            dict(failures=[[4, ["ok", "ok"]]]),
            dict(status="insufficient_draws"),
            dict(contrast=None),
            dict(channel=2),
        ):
            with self.assertRaises(ValueError):
                ensemble.validate_record(
                    dict(metadata=obj.metadata | change, values=obj.values)
                )
        for change in (dict(plugin_se=-1.0), dict(plugin_se=None), dict(amplitudes=[])):
            with self.assertRaises(ValueError):
                ensemble.validate_record(
                    dict(metadata=obj.metadata, values=obj.values | change)
                )
