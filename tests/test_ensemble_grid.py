import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from rmtpy import api, ensemble_grid, ensemble_store, sampling
from rmtpy.ensemble import validate_record
from rmtpy.families import spectra
from tests.test_indexed_spectrum import PAIRED_INPUT, indexed_plan


class GridWorkflow(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work, self.store = root / "scratch", root / "store"
        self.work.mkdir()
        self.store.mkdir()
        self.plan = indexed_plan(PAIRED_INPUT)
        self.request = dict(
            kind="power",
            times=[0.0, -0.5, 0.5, 1.0],
            window=dict(kind="gaussian", center=0.5, width=0.8),
            contrasts=[[2, 1], [3, 0]],
        )

    def calculate(self, request=None, **opts):
        return api.ensemble(
            self.plan,
            statistic=self.request if request is None else request,
            count=5,
            store=self.store,
            scratch=self.work,
            **opts,
        )

    def test_preflight(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for key, value in (
                ("times", [1, True]),
                ("times", []),
                ("times", [np.nan]),
                ("degree", 2),
                ("coordinate", "fit"),
                ("window", {}),
                ("single", 1),
                ("strata", [[1], [1, 3]]),
                ("strata", [[0]]),
                ("contrasts", [[True, 2]]),
                ("contrasts", [[2, 4]]),
                ("against", dict(times=[0.0])),
                ("tile", 0),
            ):
                with self.assertRaises(ValueError):
                    self.calculate(self.request | {key: value})
            for req in (
                {},
                dict(kind="histogram", edges=[0, 0]),
                dict(kind="coefficients", degree=-1, grid=[0.0]),
            ):
                with self.assertRaises(ValueError):
                    self.calculate(req)
            with self.assertRaises(ValueError):
                api.ensemble(self.plan, count=1, statistic=self.request, store=self.store)
            with self.assertRaises(ensemble_store.CapacityError):
                self.calculate(max_inodes=2)
            with (
                patch.object(ensemble_grid.psutil, "virtual_memory") as memory,
                self.assertRaises(MemoryError),
            ):
                memory.return_value.available = 1
                self.calculate()
        self.assertFalse(list(self.store.iterdir()))

    def test_compact_reopen_and_prediction(self):
        result = self.calculate()
        self.work.rmdir()
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(api.objects, "load", side_effect=AssertionError),
            patch.object(spectra, "eigensystem", side_effect=AssertionError),
        ):
            reopened = api.load(result.id, store=self.store)
            model = dict(law="paired_uniform", quantity="connected")
            prediction = api.predict(reopened, model=model, reference=None)
            with (
                patch.object(ensemble_store, "_link", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                api.attach(reopened, prediction)
            self.assertEqual(reopened, api.load(result.id, store=self.store))
            key = api.attach(reopened, prediction)
            self.assertEqual(api.attach(reopened, prediction), key)
            with patch.object(spectra, "predict", side_effect=AssertionError):
                self.assertEqual(api.load(key, store=self.store), prediction)
            self.assertTrue(
                api.plot(
                    reopened,
                    predictions=[prediction],
                    axes=Figure().subplots(),
                    quantity="connected",
                )
            )
            api.export(
                reopened,
                selection="values_and_errors",
                destination=self.store / "grid.csv",
            )
            api.export(
                prediction,
                selection="values_and_errors",
                destination=self.store / "prediction.csv",
            )
            with (self.store / "prediction.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)
            for k, value in (
                ("units", "E"),
                ("parent_id", "ensemble-" + "0" * 64),
                ("value", [0.0] * 4),
            ):
                with self.assertRaises(ValueError):
                    api.predict(
                        reopened, model=prediction.model | {k: value}, reference=None
                    )
            with self.assertRaises(ValueError):
                api.predict(reopened, model=model, reference=result)
        for path in self.store.glob("*.json"):
            data = path.read_text()
            for name in (
                "observations",
                "receipts",
                "moments",
                "maps",
                "scaled_squared_weights",
                "deletions",
            ):
                self.assertNotIn('"' + name + '":', data)

    def test_grid_shape_and_status_integrity(self):
        out = self.calculate()
        for issue in (
            "status",
            "length",
            "support",
            "uncertainty",
            "clock",
            "extra",
            "times",
        ):
            record = copy.deepcopy(dict(metadata=out.metadata, values=out.values))
            m, c = record["metadata"], record["values"]["connected"]
            if issue == "status":
                c["status"][0] = "no_support"
            elif issue == "length":
                c["x"].pop()
            elif issue == "support":
                c["retained"][0] = 0
            elif issue == "uncertainty":
                c["se"][0] = -1.0
            elif issue == "clock":
                m["diagnostics"]["argument_divisor"] = 1
            elif issue == "extra":
                m["diagnostics"]["rows"] = [1]
            else:
                m["statistic"]["times"].reverse()
            with self.assertRaises(ValueError):
                validate_record(record)

    def test_recovery_receipt_corruption_and_zero_redraw(self):
        with (
            patch.object(ensemble_store, "_publish", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.calculate(retries=0, checkpoint_every=2)
        path = next(self.work.glob("*/checkpoint.json"))
        saved = path.read_bytes()
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for key, value in (
                ("work", "unrelated"),
                ("retries", [["draw", 0]]),
                ("receipts", []),
            ):
                obj = json.loads(saved)
                obj["state"][key] = value
                obj["digest"] = ensemble_store.identity(obj["state"])
                path.write_bytes(ensemble_store.encode(obj))
                with self.assertRaises(ValueError):
                    self.calculate(resume=True, max_attempts=0)
            path.write_bytes(saved)
            with self.assertRaises(ValueError):
                self.calculate(
                    self.request | dict(times=[0.0, 1.0, 2.0, 3.0]), resume=True
                )
            result = self.calculate(resume=True, max_attempts=0)
        self.assertEqual(result, self.calculate())
        self.assertEqual(list(self.work.iterdir()), [])

    def test_tile_parity_and_strata(self):
        grid = self.request | dict(
            times=np.linspace(-1.0, 1.0, 139).tolist(),
            contrasts=[[0, 138], [38, 4]],
            strata=[[1], [2, 3, 4, 5]],
        )
        a, b = (self.calculate(grid | dict(tile=tile)) for tile in (1, 128))
        self.assertEqual(a.metadata["input_digest"], b.metadata["input_digest"])
        self.assertEqual(a.metadata["diagnostics"], b.metadata["diagnostics"])
        for name, c in a.values.items():
            self.assertEqual(c["status"], b.values[name]["status"])
            self.assertEqual(c["retained"], b.values[name]["retained"])
            for key in ("estimate", "se"):
                np.testing.assert_allclose(
                    np.asarray(c[key], float),
                    np.asarray(b.values[name][key], float),
                    rtol=2e-10,
                    atol=2e-12,
                )
        self.assertEqual(a.values["stratum0_ordinary"]["se"], [None] * 139)
        self.assertTrue(
            api.predict(
                a, model=dict(law="uniform", quantity="stratum1_ordinary"), reference=None
            )
        )

    def test_uneven_overlap_layout_matches_serial(self):
        a = self.calculate()
        b = self.calculate(workers=2, checkpoint_every=3)
        self.assertEqual(a, b)
