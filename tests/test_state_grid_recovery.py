import copy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from matplotlib.figure import Figure

from rmtpy import api, ensemble_grid, ensemble_store, sampling
from rmtpy.ensemble import validate_record
from rmtpy.families import states
from tests.cdo_support import state_plan


class GridRecovery(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work, self.store = root / "scratch", root / "store"
        self.work.mkdir()
        self.store.mkdir()
        self.plan = state_plan("GUE", times=[0.0, 0.5, -1, 1e9])
        self.stat = dict(
            kind="populations",
            law="measured",
            states=[1, 2, 3, 4, 5],
            reference=[3, 4, 5, 6, 7],
            contrasts=[[1, 0], [0, 1], [3, 1]],
        )

    def measure(self, stat=None, **settings):
        return api.ensemble(
            self.plan,
            store=self.store,
            statistic=stat or self.stat,
            count=7,
            scratch=self.work,
            checkpoint_every=5,
            **settings,
        )

    def test_reopen_and_analytical_retry(self):
        result = self.measure()
        self.work.rmdir()
        with (
            patch.object(states, "eigensystem", side_effect=AssertionError),
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(api.objects, "load", side_effect=AssertionError),
        ):
            parent = api.load(result.id, store=self.store)
            model = dict(law="analytical", quantity="survival")
            prediction = api.predict(parent, model=model, reference=None)
            with (
                patch.object(ensemble_store, "_link", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                api.attach(parent, prediction)
            self.assertEqual(parent, api.load(parent.id, store=self.store))
            key = api.attach(parent, prediction)
            self.assertEqual(key, api.attach(parent, prediction))
            self.assertEqual(api.load(key, store=self.store), prediction)
            self.assertTrue(
                api.plot(
                    parent,
                    predictions=[prediction],
                    axes=Figure().subplots(),
                    quantity="survival",
                )
            )
            for out in (parent, prediction):
                api.export(
                    out,
                    selection="values_and_errors",
                    destination=self.store / (out.id + ".csv"),
                )
            with (self.store / (parent.id + ".csv")).open() as stream:
                counts = {r["quantity"]: int(r["count"]) for r in csv.DictReader(stream)}
            self.assertEqual(
                (counts["survival"], counts["power"], counts["contrast"]), (5, 5, 7)
            )
            for change in (
                {"law": "measured"},
                {"units": "E"},
                {"parent_id": "elsewhere"},
                {"value": [0.0] * 4},
            ):
                with self.assertRaises(ValueError):
                    api.predict(parent, model=prediction.model | change, reference=None)
            with self.assertRaises(ValueError):
                api.predict(parent, model=model, reference=parent)
            for p in self.store.glob("*.json"):
                text = p.read_text()
                for field in (
                    "receipts",
                    "observations",
                    "moments",
                    "deletions",
                    "energies_raw",
                    "fingerprint",
                    "raw_rows",
                ):
                    self.assertNotIn('"' + field + '":', text)

    def test_membership_conflict_and_missing_suffix(self):
        draw = sampling.draw
        indices = []

        def stop(sequence, *, index, frame):
            if index == 6:
                raise InterruptedError
            indices.append(index)
            return draw(sequence, index=index, frame=frame)

        with patch.object(sampling, "draw", stop), self.assertRaises(InterruptedError):
            self.measure(retries=0)
        self.assertEqual(indices, list(range(1, 6)))
        checkpoint = next(self.work.glob("*/checkpoint.json"))
        original = checkpoint.read_bytes()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                self.measure(self.stat | dict(states=[1, 2, 3, 4, 6]), resume=True)
            with self.assertRaises(ValueError):
                self.measure(resume=True, max_attempts=1)
        self.assertEqual(original, checkpoint.read_bytes())
        with (
            patch.object(sampling, "draw", wraps=draw) as draws,
            patch.object(states, "eigensystem", wraps=states.eigensystem) as solves,
        ):
            out = self.measure(resume=True, max_attempts=2)
        self.assertEqual([c.kwargs["index"] for c in draws.call_args_list], [6, 7])
        self.assertEqual(solves.call_count, 2)
        self.assertFalse(list(self.work.iterdir()))
        baseline = self.measure()
        self.assertEqual(out.values, baseline.values)

    def test_memory_and_space_before_draw(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                api.ensemble(self.plan, statistic=self.stat, count=7, store=self.store)
            with self.assertRaises(ensemble_store.CapacityError):
                self.measure(max_bytes=2048)
            with (
                patch.object(ensemble_grid.psutil, "virtual_memory") as memory,
                self.assertRaises(MemoryError),
            ):
                memory.return_value.available = 1
                self.measure()

    def test_integrity(self):
        r = self.measure()
        for field in (
            "status",
            "coordinate",
            "phase",
            "count",
            "pair",
            "leak",
            "units",
            "attempted",
            "origin",
            "unrelated",
        ):
            record = copy.deepcopy(dict(metadata=r.metadata, values=r.values))
            v = record["values"]
            d = record["metadata"]["diagnostics"]
            if field == "status":
                v["entropy"]["status"][1] = "no_support"
            if field == "coordinate":
                d["coordinates"][0] = "direct"
            if field == "phase":
                v["purity"]["estimate"][3] = 0.0
                v["purity"]["status"][3] = "ok"
            if field == "count":
                v["power"]["retained"][0] = 7
            if field == "pair":
                v["delta_survival"]["estimate"][1] = v["delta_survival"]["estimate"][0]
            if field == "leak":
                d["individuals"] = []
            if field == "units":
                v["hs"]["units"] = "E"
            if field == "attempted":
                d["shared_attempted"] = 5
            if field == "origin":
                v["survival"]["estimate"][0] = 0.0
                v["populations_0"]["estimate"][0] = 0.0
            if field == "unrelated":
                v["unknown"] = v["power"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_record(record)

    def test_reference_veto_law_and_support(self):
        result = self.measure()
        same = self.measure(dict(kind="populations", law="measured"))
        singleton = self.measure(
            self.stat | dict(states=[1, 2, 3, 4, 5, 6], reference=[2, 3, 4, 5, 6, 7])
        )
        for parent, name, field, i in (
            (same, "power", "estimate", 3),
            (result, "predicted_survival", "estimate", 3),
            (singleton, "contrast", "se", 1),
        ):
            data = copy.deepcopy(dict(metadata=parent.metadata, values=parent.values))
            curve = data["values"][name]
            curve[field][i] = 0.1
            curve["status" if field == "estimate" else "se_status"][i] = "ok"
            with self.assertRaises(ValueError):
                validate_record(data)
        model = api.predict(
            result, model=dict(law="analytical", quantity="survival"), reference=None
        ).model
        with self.assertRaises(ValueError):
            ensemble_grid.compatible(result, model | dict(law="bulk"))
