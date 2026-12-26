import json
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rmtpy import api, ensemble, ensemble_store, reduction, sampling
from rmtpy.ensembles import GUE
from rmtpy.reduction import Moment


def specification(family, *, seed=91013001):
    model = GUE(num_majoranas=6, seed=seed, max_spectral_polynomial_degree=0)
    options = dict(fields=["packed"], energies=(0.0,), multipliers=(1.0,))
    if family == "enhancement":
        options = dict(
            fields=["amplitudes"],
            directions=((0, 1), (1, 0)),
            slots=tuple(np.ndindex(3, 3)),
            multipliers=(0.5, 1.0),
            units="energy",
        )
    return api.plan(
        model,
        family,
        sequence=model.sequence,
        measurements=dict(
            options, coordinate="raw", contacts=np.eye(4, 3) * [0.75, 1, 1.25]
        ),
    )


def accumulate(values):
    result = Moment()
    for x in values:
        result = result.merge(Moment.single(x))
    return result


class EnsembleResults(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.scratch = root / "store", root / "scratch"
        self.store.mkdir()
        self.scratch.mkdir()
        self.sentinel = self.scratch / "unrelated"
        self.sentinel.write_bytes(b"keep")
        self.delay = specification("delays")
        self.pair = specification("enhancement")

    def tearDown(self):
        self.assertEqual(self.sentinel.read_bytes(), b"keep")

    def calculate(self, plan=None, *, count=7, **options):
        return api.ensemble(plan or self.delay, count=count, store=self.store, **options)

    def checkpoint(self):
        (path,) = self.scratch.glob("ensemble-*/checkpoint.json")
        return path

    def test_ordinary_and_parallel_have_the_same_identity(self):
        for plan in (self.delay, self.pair):
            serial = self.calculate(plan)
            parallel = self.calculate(
                plan, workers=2, scratch=self.scratch, checkpoint_every=3
            )
            self.assertEqual(serial, parallel)
            self.assertEqual(serial, api.load(serial.id, store=self.store))
            self.assertEqual(serial.metadata["retained"], 7)
            self.assertEqual(serial.metadata["status"], "ok")
            self.assertEqual(list(self.scratch.iterdir()), [self.sentinel])
        self.assertEqual(len(list(self.store.iterdir())), 2)

    def test_large_common_offset_tiny_centered_change(self):
        x = [2.0**45 + i / 128 for i in (1, 0, 1, 2, 4, 3, 7)]
        z = [complex(a, -b) for a, b in zip(x, reversed(x), strict=True)]
        for values in (x, z):
            base = accumulate(values)
            mean = sum(map(Fraction, x)) / len(x)
            centered = sum((Fraction(a) - mean) ** 2 for a in x)
            self.assertEqual(base.real, mean)
            self.assertEqual(base.centered, centered * (2 if values is z else 1))
            for partition in (1, 3, 6):
                self.assertEqual(
                    accumulate(values[partition:]).merge(accumulate(values[:partition])),
                    base,
                )
            self.assertEqual(Moment.restore(base.record()), base)
        self.assertEqual(
            reduction.estimates([(accumulate(x),)])[0]["se"],
            float((centered / 42) ** Fraction(1, 2)),
        )

    def test_paired_cancellation_below_one_ulp_of_endpoints(self):
        groups = []
        for _ in range(3):
            scale = 2.0**-80
            x = accumulate([1 + 0j, -1 + 0j])
            y = accumulate([complex(1, scale), complex(-1, -scale)])
            groups.append((x, x, x, y, y, x))
        result = reduction.paired(groups)
        self.assertEqual(result.full, Fraction(1, 2**160))
        self.assertEqual(result.center, result.full)
        self.assertEqual(result.se, 0)
        self.assertEqual(reduction.estimates(groups)[0]["estimate"], 2.0**-160)

    def test_unavailable_support_and_lost_deletion(self):
        single = self.calculate(count=1)
        self.assertIsNotNone(single.values["estimate"])
        self.assertIsNone(single.values["se"])
        self.assertEqual(single.metadata["status"], "one_observation")
        self.assertEqual(
            self.calculate(self.pair, count=1).metadata["status"], "insufficient_support"
        )
        self.assertEqual(
            self.calculate(self.pair, count=2).metadata["status"], "insufficient_groups"
        )
        x = accumulate([0j, 1j])
        flat = accumulate([0j, 0j])
        groups = [(x, x, x, x, x, flat)] * 3
        result, meta = reduction.estimates(groups)
        self.assertEqual(meta["status"], "zero_denominator")
        self.assertIsNone(result["plugin"])
        groups[0] = (x,) * 6
        result, meta = reduction.estimates(groups)
        self.assertEqual(meta["status"], "lost_deletion")
        self.assertIsNotNone(result["plugin"])
        self.assertIsNone(result["estimate"])
        self.assertIsNone(result["se"])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            reduction.paired([*groups, (*groups[0][:5], Moment())])

    def test_joint_support_and_original_labels(self):
        original = reduction.observation

        def refusal(plan, direction, row):
            if row.index in (2, 6):
                evidence = row.evidence.copy()
                evidence[int(row.index == 6), :, :, 0] = 3
                row = replace(row, evidence=evidence)
            return original(plan, direction, row)

        with patch.object(reduction, "observation", refusal):
            result = self.calculate(self.pair, count=11, groups=4)
        self.assertEqual(
            result.metadata["failures"],
            [[2, ["singular", "ok"]], [6, ["ok", "singular"]]],
        )
        self.assertEqual(result.metadata["retained"], 9)
        self.assertEqual(result.metadata["sizes"], [3, 1, 3, 2])
        self.assertEqual(result.metadata["status"], "ok")

    def test_wrong_openings_direction_slots_and_receipt(self):
        for plan in (
            replace(self.pair, multipliers=(1.0, 0.5)),
            replace(self.pair, slots=self.pair.slots[2:]),
            replace(self.pair, directions=((1, 0),)),
            replace(self.delay, energies=(0.0, 1.0)),
        ):
            with (
                patch.object(sampling, "draw", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                self.calculate(plan)
        actual = sampling._worker

        def switched(plan, assignment):
            return replace(actual(plan, assignment), plan_id="foreign")

        with (
            patch.object(sampling, "_worker", switched),
            self.assertRaisesRegex(ValueError, "Mismatched"),
        ):
            self.calculate(self.pair)
        self.assertFalse(list(self.store.iterdir()))

    def test_receipt_replay_after_restart(self):
        spec = {"count": 7, "groups": None}
        state = ensemble.Reduction(spec)
        receipt = ensemble.Contribution(state.work, 1, (Moment.single(5),), ())
        state.accept(receipt)
        fresh = ensemble.Reduction(spec)
        fresh.restore(state.snapshot())
        fresh.accept(receipt)
        self.assertEqual(state.snapshot(), fresh.snapshot())
        for wrong in (
            replace(receipt, work="foreign"),
            replace(receipt, slots=(Moment.single(4),)),
            replace(receipt, index=3),
        ):
            with self.assertRaises(ValueError):
                fresh.accept(wrong)
        self.assertEqual(state.snapshot(), fresh.snapshot())

    def test_count_elapsed_and_combined_thresholds(self):
        original = ensemble._checkpoint
        for every, seconds, expected in (
            (1, None, [0, 1, 2, 3, 4, 5, 6, 7]),
            (3, None, [0, 3, 6, 7]),
            (None, 2, [0, 2, 4, 6, 7]),
            (5, 2, [0, 2, 4, 6, 7]),
            (2, 5, [0, 2, 4, 6, 7]),
        ):
            seen = []

            def record(state, space, seen=seen):
                original(state, space)
                seen.append(state.completed)

            with (
                patch.object(ensemble, "_checkpoint", record),
                patch.object(ensemble, "monotonic", side_effect=range(30)),
            ):
                self.calculate(
                    scratch=self.scratch,
                    checkpoint_every=every,
                    checkpoint_seconds=seconds,
                )
            self.assertEqual(seen, expected)

    def test_interrupt_and_missing_indices_only(self):
        reference = self.calculate(self.pair)
        original = sampling.draw

        def stop(sequence, *, index, frame):
            if index == 5:
                raise KeyboardInterrupt
            return original(sequence, index=index, frame=frame)

        options = dict(scratch=self.scratch, checkpoint_every=2)
        with patch.object(sampling, "draw", stop), self.assertRaises(KeyboardInterrupt):
            self.calculate(self.pair, **options)
        path = self.checkpoint()
        self.assertEqual(ensemble._read_checkpoint(path)["completed"], 4)
        with self.assertRaises(FileExistsError):
            self.calculate(self.pair, **options)
        with self.assertRaises(ValueError):
            self.calculate(self.pair, **options, resume=True, direction=(1, 0))
        with patch.object(sampling, "draw", wraps=original) as draw:
            recovered = self.calculate(self.pair, **options, resume=True, max_attempts=3)
        self.assertEqual([x.kwargs["index"] for x in draw.call_args_list], [5, 6, 7])
        self.assertEqual(recovered, reference)
        self.assertFalse(path.exists())

    def test_failed_checkpoint_replacement_preserves_prior_prefix(self):
        original = ensemble_store.os.replace

        def fail(source, path):
            if json.loads(source.read_bytes())["state"]["completed"] == 4:
                raise OSError("checkpoint fault")
            original(source, path)

        with (
            patch.object(ensemble_store.os, "replace", fail),
            self.assertRaisesRegex(OSError, "checkpoint fault"),
        ):
            self.calculate(scratch=self.scratch, checkpoint_every=2, retries=0)
        path = self.checkpoint()
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(ensemble._read_checkpoint(path)["completed"], 2)
        damaged = json.loads(path.read_bytes())
        damaged["state"]["completed"] += 1
        path.write_bytes(ensemble_store.encode(damaged))
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "checksum"),
        ):
            self.calculate(scratch=self.scratch, resume=True)
        self.assertTrue(path.exists())

    def test_default_draw_retry_and_zero_retry_within_budget(self):
        original = sampling.draw
        for retries, cap, success in ((None, 8, True), (0, 8, False), (1, 7, False)):
            seen = []

            def fail_once(sequence, *, index, frame, seen=seen):
                seen.append(index)
                if seen == [1, 2, 3]:
                    raise OSError("unfinished")
                return original(sequence, index=index, frame=frame)

            options = {} if retries is None else {"retries": retries}
            with patch.object(sampling, "draw", fail_once):
                if success:
                    obj = self.calculate(max_attempts=cap, **options)
                    self.assertEqual(obj.metadata["retries"], [["draw", 3]])
                    self.assertEqual(obj.metadata["retained"], 7)
                    self.assertEqual(seen, [1, 2, 3, 3, 4, 5, 6, 7])
                else:
                    with self.assertRaisesRegex(OSError, "unfinished"):
                        self.calculate(max_attempts=cap, **options)
                    self.assertEqual(seen, [1, 2, 3])
        self.assertEqual(obj.values, self.calculate().values)

    def test_write_retry_and_later_retry_without_redraw(self):
        original = ensemble_store.os.link
        attempts = []

        def fail_once(source, target):
            attempts.append(target)
            if len(attempts) == 1:
                raise OSError("link fault")
            original(source, target)

        with (
            patch.object(ensemble_store.os, "link", fail_once),
            patch.object(sampling, "draw", wraps=sampling.draw) as draw,
        ):
            saved = self.calculate(scratch=self.scratch, max_attempts=7)
        self.assertEqual(draw.call_count, 7)
        self.assertEqual(saved.metadata["retries"], [["publication", 7]])
        self.assertEqual(len(attempts), 2)
        with (
            patch.object(ensemble_store.os, "link", side_effect=OSError("write")),
            self.assertRaisesRegex(OSError, "write"),
        ):
            self.calculate(self.pair, scratch=self.scratch, retries=0)
        self.assertEqual(ensemble._read_checkpoint(self.checkpoint())["completed"], 7)
        self.assertEqual(api.load(saved.id, store=self.store), saved)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            other = self.calculate(
                self.pair, scratch=self.scratch, resume=True, max_attempts=0
            )
        self.assertEqual(other.metadata["retained"], 7)
        self.assertEqual(len(list(self.store.iterdir())), 2)

    def test_explicit_scratch_paths_and_pressure(self):
        link = self.scratch.parent / "symlink"
        link.symlink_to(self.scratch, target_is_directory=True)
        locked = self.scratch.parent / "locked"
        locked.mkdir(mode=0o500)
        self.addCleanup(locked.chmod, 0o700)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for path in (
                None,
                self.store,
                link,
                locked,
                self.sentinel,
                self.scratch / "missing",
            ):
                with self.assertRaises((ValueError, PermissionError)):
                    self.calculate(scratch=path, checkpoint_every=2)
            for caps in (
                dict(max_bytes=1),
                dict(max_inodes=0),
                dict(max_inodes=2, scratch=self.scratch),
            ):
                with self.assertRaises(ensemble_store.CapacityError):
                    self.calculate(**caps)
            for free in ((None, None), (10, 1000), (100000, 0), (None, 1000)):
                with (
                    patch.object(ensemble_store, "available", return_value=free),
                    self.assertRaises(ensemble_store.CapacityError),
                ):
                    self.calculate()
            with (
                patch.object(ensemble_store, "available", return_value=(0, 200)),
                self.assertRaises(ensemble_store.CapacityError),
            ):
                self.calculate(max_bytes=10**6)
        with patch.object(ensemble_store, "available", return_value=(None, None)):
            self.calculate(max_bytes=10**6, max_inodes=3, scratch=self.scratch)

    def test_staging_and_recovery_are_charged_together(self):
        space = ensemble_store.Space(max_inodes=2, work=self.scratch)
        with self.assertRaisesRegex(ensemble_store.CapacityError, "inodes"):
            space.check(self.store, 10)
        space = ensemble_store.Space(
            max_bytes=max(4096, self.store.stat().st_blksize), work=self.scratch
        )
        with self.assertRaisesRegex(ensemble_store.CapacityError, "bytes"):
            space.check(self.store, 10)
        with (
            patch.object(ensemble_store, "available", return_value=(0, 50)),
            self.assertRaises(ensemble_store.CapacityError),
        ):
            ensemble_store.write(
                self.sentinel, b"lost", ensemble_store.Space(), replace=True
            )

    def test_saved_identity_and_unsupported_analyses(self):
        obj = self.calculate()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "new run"):
                api.pool([obj])
            with self.assertRaisesRegex(ValueError, "new run"):
                api.continue_sequence(obj, sequence=self.delay.sequence, count=2)
            with self.assertRaisesRegex(ValueError, "new run"):
                api.histogram(obj)
            obj.values["estimate"] = 1234.0
            with self.assertRaisesRegex(ValueError, "Modified"):
                api.export(
                    obj, selection="values_and_errors", destination=self.store / "bad.csv"
                )
            path = self.store / f"{obj.id}.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                api.load(obj.id, store=self.store)

    def test_strict_schema_including_absent_slots_and_metadata(self):
        obj = self.calculate(self.pair)
        for change in (
            dict(retained=0),
            dict(sizes=[3, 3, 1]),
            dict(status="lost_deletion"),
            dict(extra=[1.0]),
            dict(failures=[[3, ["ok", "ok"]]]),
            dict(direction=[2, 1]),
            dict(method="intensities"),
        ):
            record = dict(values=obj.values, metadata=obj.metadata | change)
            with self.assertRaises(ValueError):
                ensemble.validate_record(record)
        with self.assertRaises(ValueError):
            ensemble.validate_record(
                dict(metadata=obj.metadata, values=obj.values | {"deleted": []})
            )
        ref = dict(
            law="fixed",
            source="fixture",
            value=1.0,
            measurement_id=obj.metadata["measurement_id"],
            units="1",
            direction=[0, 1],
        )
        prediction = api.predict(obj, model=ref, reference=None)
        key = api.attach(obj, prediction)
        with self.assertRaises(ValueError):
            api.attach(self.calculate(self.pair, direction=(1, 0)), prediction)
        self.assertEqual(api.load(key, store=self.store), prediction)

    def test_gap_is_retained_without_a_substitution_or_retry(self):
        def missing(plan, direction, row):
            return (), ("singular",)

        with (
            patch.object(reduction, "observation", missing),
            patch.object(sampling, "draw", wraps=sampling.draw) as draws,
        ):
            obj = self.calculate(count=3)
        self.assertEqual(draws.call_count, 3)
        self.assertEqual(
            obj.metadata["failures"], [[i, ["singular"]] for i in range(1, 4)]
        )
        self.assertEqual(obj.metadata["status"], "no_support")
        self.assertEqual(obj.values, dict(estimate=None, se=None))

    def test_failing_final_space_check_preserves_only_recovery_evidence(self):
        original = ensemble_store.available

        def pressure(root):
            if root == self.store.resolve() and list(
                self.scratch.glob("ensemble-*/checkpoint.json")
            ):
                return 0, 0
            return original(root)

        with (
            patch.object(ensemble_store, "available", pressure),
            self.assertRaises(ensemble_store.CapacityError),
        ):
            self.calculate(scratch=self.scratch, checkpoint_every=1)
        self.assertFalse(list(self.store.iterdir()))
        self.assertEqual(ensemble._read_checkpoint(self.checkpoint())["completed"], 7)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            self.calculate(scratch=self.scratch, resume=True, max_attempts=0)
        self.assertEqual(list(self.scratch.iterdir()), [self.sentinel])
