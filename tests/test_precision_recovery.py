import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble, ensemble_store, precision, sampling
from tests.test_indexed_spectrum import GUE_INPUT, indexed_plan
from tests.test_precision import bounded


class PrecisionRecovery(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root / "store"
        self.work = self.root / "work"
        self.store.mkdir()
        self.work.mkdir()
        self.p = indexed_plan(GUE_INPUT)
        self.request = bounded(
            quantity="ordinary", positions=[1, 0], difference=1, scope="simultaneous"
        )

    def measure(self, **kw):
        opts = dict(
            count=5,
            precision=self.request,
            statistic=dict(kind="power", times=[0, 0.5]),
            store=self.store,
            scratch=self.work,
            checkpoint_every=2,
        )
        return api.ensemble(self.p, **(opts | kw))

    def test_prefix_and_incompatible_precision(self):
        draw = sampling.draw
        seen = []

        def interrupt(sequence, *, index, frame):
            if index == 3:
                raise KeyboardInterrupt
            seen.append(index)
            return draw(sequence, index=index, frame=frame)

        with (
            patch.object(sampling, "draw", interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.measure()
        path = next(self.work.glob("*/checkpoint.json"))
        saved = path.read_bytes()
        self.assertEqual(seen, [1, 2])
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for option in (
                dict(positions=[0, 1]),
                dict(level=0.9),
                dict(difference=0.5),
                dict(scope="pointwise"),
            ):
                with self.assertRaises(ValueError):
                    self.measure(resume=True, precision=self.request | option)
            with self.assertRaises(ValueError):
                self.measure(resume=True, max_attempts=2)
        self.assertEqual(path.read_bytes(), saved)
        with patch.object(sampling, "draw", wraps=draw) as generated:
            recovered = self.measure(resume=True, max_attempts=3)
            self.assertEqual(
                [c.kwargs["index"] for c in generated.call_args_list], [3, 4, 5]
            )
        self.assertEqual(recovered, self.measure())

    def test_publication_retry_and_no_redraw(self):
        with (
            patch.object(ensemble_store, "_publish", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.measure(retries=0)
        checkpoint = next(self.work.glob("*/checkpoint.json"))
        saved = checkpoint.read_bytes()
        checkpoint.write_bytes(saved + b"!")
        with self.assertRaises(ValueError):
            self.measure(resume=True)
        checkpoint.write_bytes(saved)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(sampling, "_worker", side_effect=AssertionError),
        ):
            r = self.measure(resume=True, max_attempts=0)
            self.assertTrue(r.metadata["precision"]["supported"])
            self.assertEqual(
                api.assess(r, precision=self.request), r.metadata["precision"]
            )
        self.assertFalse(checkpoint.exists())

    def test_reopen_and_csv(self):
        r = self.measure()
        self.work.rmdir()
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(sampling, "_worker", side_effect=AssertionError),
        ):
            y = api.load(r.id, store=self.store)
            target = self.root / "precision.csv"
            api.export(y, selection="precision", destination=target)
            with target.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["position"] for row in rows], ["1", "0"])
            self.assertEqual([float(row["x"]) for row in rows], [0.5, 0.0])
            self.assertTrue(
                all(row["id"] == y.id and row["scope"] == "simultaneous" for row in rows)
            )
            with self.assertRaises(FileExistsError):
                api.export(y, selection="precision", destination=target)

    def test_no_extra_raw_record_and_derived_status_checked(self):
        r = self.measure()
        data = json.loads((self.store / (r.id + ".json")).read_bytes())
        report = data["metadata"]["precision"]
        self.assertFalse(set(report) & {"rows", "omissions", "moments", "receipts"})
        for field, value in [
            ("position", 0),
            ("reason", "altered"),
            ("lower", 0),
            ("target", 0),
            ("required_count", False),
        ]:
            point = report["points"][0]
            saved = point[field]
            point[field] = value
            with self.assertRaises(ValueError):
                ensemble.validate_record(data)
            point[field] = saved
        ensemble.validate_record(data)
        r.values["ordinary"]["estimate"][0] = True
        with self.assertRaises(ValueError):
            api.assess(r, precision=self.request)

    def test_explicit_capacity(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaises(ensemble_store.CapacityError):
                self.measure(max_inodes=2)
            with self.assertRaises(ensemble_store.CapacityError):
                self.measure(max_bytes=4096)
            with patch.object(precision.psutil, "virtual_memory") as memory:
                memory.return_value.available = 1
                with self.assertRaises(MemoryError):
                    api.ensemble(
                        self.p,
                        count=5,
                        store=self.store,
                        scratch=self.work,
                        observable="ordinary",
                        time=0.0,
                        precision=bounded(),
                    )
        self.assertEqual(list(self.store.iterdir()), [])
        self.assertEqual(list(self.work.iterdir()), [])
