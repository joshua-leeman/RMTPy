import json
import os
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble, ensemble_store, sampling
from rmtpy.ensemble import _measure
from rmtpy.ensemble_store import encode, identity
from rmtpy.transmission_moments import TransmissionMoments
from tests.delay_views import plan
from tests.test_ensemble_results import specification


def lose_worker(p, s, work, i, env):
    if i == 1:
        try:
            Path(os.environ["RMTPY_TEST_LOSS"]).touch(exist_ok=False)
        except FileExistsError:
            pass
        else:
            os._exit(73)
    return _measure(p, s, work, i, env)


def fail_first(p, s, work, i, env):
    if i == 1:
        raise OSError("first draw")
    return _measure(p, s, work, i, env)


class EnsembleRecovery(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = self.root / "results", self.root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.p = specification("delays")
        self.marker = self.root / "interrupted"
        self.enterContext(patch.dict(os.environ, RMTPY_TEST_LOSS=str(self.marker)))

    def calculate(self, **kw):
        return api.ensemble(self.p, count=4, store=self.store, scratch=self.work, **kw)

    def checkpoint(self):
        (path,) = self.work.glob("*/checkpoint.json")
        return path

    def complete(self):
        with (
            patch.object(ensemble_store, "_publish", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate()
        return self.checkpoint()

    def test_actual_worker_loss_default_and_zero(self):
        with patch.object(ensemble, "_measure", lose_worker):
            result = self.calculate(workers=2, max_attempts=6)
            self.assertTrue(self.marker.exists())
            self.assertGreaterEqual(result.execution["attempts"], 5)
            self.assertLessEqual(result.execution["attempts"], 6)
            self.assertEqual(result.metadata["retries"][0], ["worker", 1])
            self.marker.unlink()
            with self.assertRaises(BrokenProcessPool):
                self.calculate(workers=2, retries=0, max_attempts=4)
            self.assertTrue(self.marker.exists())
        again = self.calculate(resume=True)
        self.assertEqual(again.values, result.values)

    def test_completed_out_of_order_survives_two_interruptions(self):
        with (
            patch.object(ensemble, "_measure", fail_first),
            self.assertRaisesRegex(OSError, "first draw"),
        ):
            self.calculate(workers=2, max_attempts=4)
        path = self.checkpoint()
        state = ensemble._read_checkpoint(path)
        self.assertEqual([x["index"] for x in state["waiting"]], [2])
        save = ensemble._checkpoint

        def halt(state, space):
            save(state, space)
            raise KeyboardInterrupt

        with (
            patch.object(ensemble, "_checkpoint", halt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate(checkpoint_every=1, resume=True, max_attempts=3)
        self.assertEqual(ensemble._read_checkpoint(path)["completed"], 1)
        with patch.object(sampling, "draw", wraps=sampling.draw) as draw:
            obj = self.calculate(resume=True, max_attempts=2)
            self.assertEqual([c.kwargs["index"] for c in draw.call_args_list], [3, 4])
        self.assertEqual(obj.values, self.calculate().values)

    def test_joint_receipt_preserves_both_rows_and_rejects_duplicates(self):
        self.p = plan(energies=(0.0, 0.125), multipliers=(0.5, 1.0))
        stat = dict(
            kind="delays",
            observable="adjusted",
            transmission="joint",
            estimator="distinct",
            edges=[0.25, 1.0, 2.0],
            model="mean",
        )
        with (
            patch.object(ensemble, "_measure", fail_first),
            self.assertRaisesRegex(OSError, "first draw"),
        ):
            self.calculate(workers=2, statistic=stat, retries=0)
        path = self.checkpoint()
        before = path.read_bytes()
        data = ensemble._read_checkpoint(path)
        self.assertEqual(len(data["waiting"][0]["rows"]), 2)
        for wrong in (data["waiting"] * 2, [data["waiting"][0] | dict(index=3)]):
            damaged = data | dict(waiting=wrong)
            path.write_bytes(encode(dict(state=damaged, digest=identity(damaged))))
            with (
                patch.object(sampling, "draw", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                self.calculate(resume=True, statistic=stat)
        path.write_bytes(before)
        a = self.calculate(statistic=stat, resume=True, max_attempts=3)
        self.assertEqual(a.execution["attempts"], 3)
        self.assertEqual(a.values, self.calculate(statistic=stat).values)

    def test_retention_is_owned_and_requires_verified_publication(self):
        result = self.calculate(retention="manual")
        cp = self.checkpoint()
        original = cp.read_bytes()
        unrelated = cp.parent / "unrelated"
        unrelated.write_text("keep")
        with self.assertRaises(ValueError):
            api.cleanup_ensemble(result, scratch=self.work)
        self.assertEqual(unrelated.read_text(), "keep")
        self.assertEqual(cp.read_bytes(), original)
        unrelated.unlink()
        path = self.store / (result.id + ".json")
        payload = path.read_bytes()
        path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            api.cleanup_ensemble(result, scratch=self.work)
        self.assertEqual(cp.read_bytes(), original)
        path.write_bytes(payload)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            same = self.calculate(resume=True, max_attempts=0, retention="manual")
        self.assertEqual(same, result)
        self.assertEqual(same.execution["reused"], 4)
        self.assertTrue(api.cleanup_ensemble(result, scratch=self.work))
        self.assertFalse(api.cleanup_ensemble(result, scratch=self.work))
        self.assertEqual(list(self.work.iterdir()), [])

    def test_retention_of_completion_receipt_only(self):
        result = self.calculate(retention="receipt")
        (folder,) = self.work.iterdir()
        self.assertEqual(list(folder.iterdir()), [])
        with self.assertRaises(FileExistsError):
            self.calculate()
        self.assertTrue(api.cleanup_ensemble(result, scratch=self.work))
        for retention in ("receipt", "manual"):
            with self.assertRaises(ValueError):
                api.ensemble(self.p, count=3, store=self.store, retention=retention)

    def test_checkpoint_replacement_binds_previous_and_candidate(self):
        path = self.complete()
        saved = path.read_bytes()
        data = json.loads(saved)["state"] | dict(last="0" * 64)
        other = encode(dict(state=data, digest=identity(data)))
        prefix = sha256(saved).hexdigest()
        suffix = sha256(other).hexdigest()
        for key in (prefix, "1" * 64):
            stage = path.with_name(f".checkpoint-next-{key}-{suffix}-{identity(data)}")
            stage.write_bytes(other)
            with self.assertRaises(ValueError):
                self.calculate(resume=True, max_attempts=0)
            self.assertEqual(path.read_bytes(), saved)
            self.assertEqual(stage.read_bytes(), other)
            stage.unlink()
        stage = path.with_name(f".checkpoint-next-{prefix}-{suffix}-{identity(data)}")
        stage.write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            self.calculate(resume=True, max_attempts=0)
        self.assertEqual(stage.read_bytes(), b"unrelated")
        stage.write_bytes(other[:24])
        self.calculate(resume=True, max_attempts=0)
        self.assertFalse(path.exists())

    def test_repeated_failure_of_initial_write_leaves_no_unusable_root(self):
        with (
            patch.object(os, "replace", side_effect=OSError("first")),
            self.assertRaisesRegex(OSError, "first"),
        ):
            self.calculate()
        self.assertFalse(list(self.work.iterdir()))
        original = os.replace
        calls = []

        def fail(a, b):
            original(a, b)
            calls.append(b)
            if len(calls) == 1:
                raise OSError("lost acknowledgement")

        with patch.object(os, "replace", fail):
            result = self.calculate()
        self.assertEqual(result.metadata["retries"], [["checkpoint", 0]])

    def test_cleanup_can_resume_with_or_without_final_checkpoint(self):
        unlink = Path.unlink

        def stop(path, *args, **kw):
            if path.name == "checkpoint.json":
                raise KeyboardInterrupt
            unlink(path, *args, **kw)

        for fault in (
            patch.object(Path, "unlink", stop),
            patch.object(Path, "rmdir", side_effect=KeyboardInterrupt),
        ):
            with fault, self.assertRaises(KeyboardInterrupt):
                self.calculate()
            with patch.object(sampling, "draw", side_effect=AssertionError):
                result = self.calculate(resume=True, max_attempts=0)
            self.assertEqual(result.execution["attempts"], 0)
            self.assertEqual(list(self.work.iterdir()), [])

    def test_partial_publication_and_conflict_with_existing_target(self):
        path = self.complete()
        other = api.ensemble(self.p, count=4, store=self.store)
        payload = (self.store / (other.id + ".json")).read_bytes()
        staged = path.with_name("." + other.id + ".json")
        staged.write_bytes(b"conflict")
        with self.assertRaises(ValueError):
            self.calculate(resume=True, max_attempts=0)
        self.assertTrue(path.exists())
        self.assertEqual(staged.read_bytes(), b"conflict")
        staged.write_bytes(payload[:30])
        self.assertEqual(self.calculate(resume=True, max_attempts=0), other)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_changed_result_during_stage_cleanup_preserves_complete_work(self):
        path = self.complete()
        saved = path.read_bytes()
        other = api.ensemble(self.p, count=4, store=self.store)
        target = self.store / (other.id + ".json")
        stage = path.with_name("." + target.name)
        stage.write_bytes(target.read_bytes()[:30])
        unlink = Path.unlink

        def damage(item, *args, **kwargs):
            unlink(item, *args, **kwargs)
            if item == stage:
                target.write_bytes(b"conflict")

        with (
            patch.object(Path, "unlink", damage),
            self.assertRaisesRegex(ValueError, "changed during stage cleanup"),
        ):
            self.calculate(resume=True, max_attempts=0)
        self.assertEqual(path.read_bytes(), saved)
        target.rename(self.root / "conflict")
        with patch.object(sampling, "draw", side_effect=AssertionError):
            self.assertEqual(self.calculate(resume=True, max_attempts=0), other)

    def test_ambiguous_interrupted_fragment_is_held_and_charged(self):
        path = self.complete()
        fragment = b'{"digest":"aa'
        stage = path.with_name(".checkpoint-next")
        stage.write_bytes(fragment)
        with self.assertRaises(ensemble_store.CapacityError):
            self.calculate(resume=True, max_attempts=0, max_inodes=3)
        self.assertTrue(path.exists())
        (kept,) = self.work.glob(".held-*")
        self.assertEqual(kept.read_bytes(), fragment)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            result = self.calculate(resume=True, max_attempts=0, max_inodes=4)
        self.assertEqual(result.execution["held"], [kept.name])
        self.assertEqual(result.execution["peak_inodes"], 4)
        self.assertEqual(kept.read_bytes(), fragment)

    def test_condensed_transmission_receipt_checks_products(self):
        item = TransmissionMoments.diagonal([0.5, 1j, 0])
        q = item.moments
        bad = replace(
            item, moments=replace(q, products=(*q.products[:-1], q.products[-1] + 1))
        )
        with self.assertRaises(ValueError):
            ensemble.Contribution("same", 1, (bad,), ()).digest()

    def test_publication_change_before_unlink_preserves_complete_work(self):
        rename = Path.rename

        def damage(source, target):
            directory = rename(source, target)
            (result,) = self.store.iterdir()
            result.write_bytes(b"conflict")
            return directory

        with (
            patch.object(Path, "rename", damage),
            self.assertRaisesRegex(ValueError, "changed before cleanup"),
        ):
            self.calculate()
        held = self.checkpoint()
        self.assertEqual(ensemble._read_checkpoint(held)["completed"], 4)
        (obj,) = self.store.iterdir()
        self.assertEqual(obj.read_bytes(), b"conflict")
        obj.rename(self.root / "retained")
        with patch.object(sampling, "draw", side_effect=AssertionError):
            result = self.calculate(resume=True, max_attempts=0)
            self.assertEqual(result.execution["reused"], 4)
        self.assertEqual(api.load(result.id, store=self.store), result)
        self.assertEqual(list(self.work.iterdir()), [])
