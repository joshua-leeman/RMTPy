import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rmtpy import api, ensemble, ensemble_store, sampling
from tests.test_ensemble_results import specification


class PublicationTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.store = root / "results"
        self.scratch = root / "scratch"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = specification("delays")

    def run_plan(self, **options):
        return api.ensemble(self.plan, count=5, store=self.store, **options)

    def test_verification_retries_the_original_bytes(self):
        for family in ("delays", "enhancement"):
            self.plan = specification(family)
            folder = self.store
            for failure in (1, 2):
                self.store = folder / f"{family}{failure}"
                self.store.mkdir()
                seen = []
                read = Path.read_bytes

                def fail(path, seen=seen, failure=failure, read=read):
                    data = read(path)
                    if path.name.startswith("ensemble-"):
                        self.assertEqual(
                            path.stem, "ensemble-" + sha256(data).hexdigest()
                        )
                        seen.append(path.stem)
                        if len(seen) == failure:
                            raise OSError("verification")
                    return data

                with (
                    patch.object(Path, "read_bytes", fail),
                    patch.object(sampling, "draw", wraps=sampling.draw) as draws,
                    patch.object(os, "link", wraps=os.link) as links,
                ):
                    obj = self.run_plan(max_inodes=1, max_attempts=5)
                self.assertEqual(links.call_count, 1)
                self.assertEqual(draws.call_count, 5)
                self.assertEqual(seen, [obj.id] * (failure + 2))
                self.assertEqual(obj.metadata["retries"], [])
                self.assertEqual(obj.publication_events, (("verification", 5),))
                self.assertEqual([p.stem for p in self.store.iterdir()], [obj.id])
                loaded = api.load(obj.id, store=self.store)
                self.assertEqual(loaded, obj)
                self.assertEqual(loaded.publication_events, ())
            self.store = folder

    def test_earlier_failure_is_durable_before_next_link(self):
        targets = []
        link = os.link

        def lose_ack(stage, path):
            targets.append(path)
            if len(targets) == 1:
                raise OSError("no link")
            link(stage, path)
            raise OSError("acknowledgment")

        with (
            patch.object(os, "link", lose_ack),
            patch.object(sampling, "draw", wraps=sampling.draw) as draws,
            self.assertRaisesRegex(OSError, "acknowledgment") as error,
        ):
            self.run_plan(scratch=self.scratch, max_inodes=3)
        self.assertEqual(
            error.exception.publication_events, (("publication", 5), ("verification", 5))
        )
        self.assertEqual(draws.call_count, 5)
        self.assertEqual(len(targets), 2)
        self.assertNotEqual(*targets)
        self.assertEqual(list(self.store.iterdir()), targets[1:])
        (checkpoint,) = self.scratch.glob("*/checkpoint.json")
        self.assertEqual(
            ensemble._read_checkpoint(checkpoint)["retries"], [["publication", 5]]
        )
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(os, "link", side_effect=AssertionError),
        ):
            obj = self.run_plan(
                scratch=self.scratch, max_inodes=3, max_attempts=0, resume=True
            )
        self.assertEqual(obj.id, targets[1].stem)
        self.assertEqual(obj.metadata["retries"], [["publication", 5]])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_repeated_read_errors_and_conflict_keep_checkpoint(self):
        read = Path.read_bytes

        def fail(path):
            if path.name.startswith("ensemble-"):
                raise OSError("unreadable")
            return read(path)

        with patch.object(Path, "read_bytes", fail), self.assertRaises(OSError) as error:
            self.run_plan(scratch=self.scratch, max_inodes=3)
        self.assertEqual(error.exception.publication_events, (("verification", 5),) * 2)
        (target,) = self.store.iterdir()
        (checkpoint,) = self.scratch.glob("*/checkpoint.json")
        saved = read(checkpoint)
        original = read(target)
        target.write_bytes(b"invalid")
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Damaged"):
                self.run_plan(scratch=self.scratch, max_attempts=0, resume=True)
            self.assertEqual(read(checkpoint), saved)
            self.assertEqual(read(target), b"invalid")
            target.write_bytes(original)
            for pressure in (dict(max_inodes=2), dict(max_bytes=1)):
                with self.assertRaises(ensemble_store.CapacityError):
                    self.run_plan(
                        scratch=self.scratch, max_attempts=0, resume=True, **pressure
                    )
                self.assertEqual(read(checkpoint), saved)
            obj = self.run_plan(
                scratch=self.scratch, max_inodes=3, max_attempts=0, resume=True
            )
        self.assertEqual(obj.id, target.stem)
        self.assertEqual(list(self.store.iterdir()), [target])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_reused_stage_link_failure_fits_checkpoint_budget(self):
        stage = []

        def stop(source, target):
            stage.append((source, source.read_bytes()))
            if len(stage) == 1:
                raise OSError("before link")
            raise KeyboardInterrupt

        with patch.object(os, "link", stop), self.assertRaises(KeyboardInterrupt):
            self.run_plan(scratch=self.scratch, max_inodes=3)
        path, payload = stage[1]
        path.write_bytes(payload)
        calls = []
        link = os.link

        def retry(source, target):
            calls.append(source)
            if len(calls) == 1:
                self.assertEqual(source, path)
                raise OSError("relink")
            link(source, target)

        with (
            patch.object(os, "link", retry),
            patch.object(sampling, "draw", side_effect=AssertionError),
        ):
            obj = self.run_plan(
                scratch=self.scratch, max_inodes=3, max_attempts=0, resume=True
            )
        self.assertEqual(obj.metadata["retries"], [["publication", 5]] * 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual([p.stem for p in self.store.iterdir()], [obj.id])
