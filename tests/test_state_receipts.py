import json
import logging
import os
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling, solves
from rmtpy.simulations.realizations import payload_hash
from slurm import runtime
from tests.test_state_workers import request


class IndexedTransferChecks:
    def reject(self, fault):
        with self.subTest(fault=fault):
            with (
                self.assertRaises(ValueError) as raised,
                patch.object(
                    api, "save", side_effect=AssertionError("Incomplete transfer")
                ),
            ):
                runtime.merge_production(self.work)
            self.assertTrue(self.work.is_dir())
            self.assertFalse((self.store / "objects").exists())
            logging.info("Rejected %s with %s", fault, raised.exception)

    def repaired(self):
        with patch.object(sampling, "draw", side_effect=AssertionError("Resampled")):
            path = runtime.merge_production(self.work)
            self.assertFalse(self.work.exists())
            run = api.load(path.name, store=self.store)
        self.assertEqual(run.membership, ((231, 0, 1), (231, 0, 2), (231, 0, 3)))
        return run

    def test_all_ranks_and_row_evidence_required(self):
        ranks = self.workers()
        for rank in (0, 4):
            original = ranks[rank]
            hidden = original.rename(self.work.parent / "absent")
            self.reject(f"lost rank {rank}")
            hidden.rename(original)
        extra = shutil.copytree(ranks[3], ranks[3].with_name("job_5_outputs"))
        self.reject("duplicate rank")
        extra.rename(self.work.parent / "extra")
        marker = ranks[0] / "receipt.json"
        original = marker.read_bytes()
        marker.write_bytes((ranks[1] / "receipt.json").read_bytes())
        self.reject("foreign rank")
        for field, value in dict(
            observed=[2],
            assigned=[2],
            attempt="foreign",
            plan="foreign",
            environment={},
            rank=False,
            elapsed_ns=True,
            count=True,
            failures=[{}],
        ).items():
            marker.write_text(json.dumps(json.loads(original) | {field: value}))
            self.reject(field)
        for kind in ("lost", "duplicate", "overlap", "foreign key", "axes"):
            record = json.loads(original)
            rows = record["rows"]
            if kind == "lost":
                rows.clear()
            elif kind == "duplicate":
                rows.append(rows[0])
            elif kind == "overlap":
                rows[0]["index"] = 2
            elif kind == "foreign key":
                rows[0]["key_digest"] = "a" * 64
            else:
                record["layout"][self.field]["axes"].reverse()
            marker.write_text(json.dumps(record))
            self.reject(kind)
        marker.write_bytes(original)
        run = self.repaired()
        self.assertEqual([r.indices for r in run.receipts], [(1,), (2,), (3,), (), ()])


class StateReceiptTests(IndexedTransferChecks, TestCase):
    field = "populations"

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = root / "store"
        self.work = root / "work"

    def workers(self, tasks=5):
        self.spec = request(self.store, realizs=3, tasks=tasks)
        runtime.prepare_workspace(self.work, self.spec)
        ranks = {}
        for rank in reversed(range(tasks)):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(tasks)):
                ranks[rank] = runtime.run_production_rank(self.work)
        return ranks

    def test_payload_invariants_survive_recomputed_hashes(self):
        rank = self.workers(tasks=1)[0]
        marker = rank / "receipt.json"
        original = marker.read_bytes()
        path = rank / "populations.npy"
        content = path.read_bytes()
        p = np.load(path, allow_pickle=False)
        path.unlink()
        self.reject("missing populations")
        path.write_bytes(content)
        extra = rank / "other.npy"
        extra.write_bytes(content)
        self.reject("extra array")
        extra.unlink()
        _, job = runtime._load_job(self.work)
        (receipt,) = runtime._validate_production_ranks(self.work, self.spec, job)
        for fault, values in (
            ("missing time", p[:, :, :-1]),
            ("repeated draw", p[[0, 1, 1]]),
            ("foreign order", p[::-1]),
            ("precision", p.astype("f4")),
            ("column major", np.asfortranarray(p)),
            ("short row", p[:2]),
            ("trailing data", p),
            ("truncated", p),
            ("rehashed inconsistent norm", p.copy()),
        ):
            record = json.loads(original)
            if fault == "rehashed inconsistent norm":
                values[0, 1, -1] *= 0.5
                first, *rest = receipt.observations
                forged = replace(
                    receipt, observations=(replace(first, populations=values[0]), *rest)
                )
                record["checksum"] = sampling._checksum(forged)
            np.save(path, values, allow_pickle=False)
            if fault == "trailing data":
                path.write_bytes(path.read_bytes() + b"x")
            if fault == "truncated":
                path.write_bytes(path.read_bytes()[:-1])
            record["payloads"][path.name] = payload_hash(path)
            marker.write_text(json.dumps(record))
            self.reject(fault)
        marker.write_bytes(original)
        path.write_bytes(content)
        np.testing.assert_array_equal(self.repaired().populations, p)

    def test_scientific_failure_occupies_one_slot(self):
        solve = solves.zheev

        def fail_second(*args, **kwargs):
            levels, vectors, status = solve(*args, **kwargs)
            return levels, vectors, 17 if solver.call_count == 2 else status

        with (
            patch.object(solves, "zheev", side_effect=fail_second) as solver,
            patch.object(sampling, "draw", wraps=sampling.draw) as draw,
        ):
            ranks = self.workers()
        self.assertEqual(
            [call.kwargs["index"] for call in draw.call_args_list], [3, 2, 1]
        )
        self.assertEqual(solver.call_count, 3)
        record = json.loads((ranks[1] / "receipt.json").read_text())
        self.assertEqual(record["failures"], record["rows"])
        run = self.repaired()
        np.testing.assert_array_equal(run.valid, [True, False, True])
        row = run.rows[1]
        self.assertEqual((row.index, row.status, row.reason), (2, 17, "solver_status"))
        for data in (row.energies, row.populations, row.norm_error, row.leakage):
            self.assertTrue(np.isnan(data).all())
        direct = api.save(
            api.sample(run.plan, indices=(1, 3), workers=1), store=self.store
        )
        failed, expected = [
            api.predict(r, model={"law": "measured"}, reference=None)
            for r in (run, direct)
        ]
        self.assertEqual(failed.details["failed_rows"], [[[231, 0, 2], "solver_status"]])
        self.assertEqual(failed.retained, 2)
        for key in expected.values:
            np.testing.assert_array_equal(failed.values[key], expected.values[key])
            np.testing.assert_array_equal(
                failed.point_status(key), expected.point_status(key)
            )
