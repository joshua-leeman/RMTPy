import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling, solves
from rmtpy.simulations.realizations import payload_hash
from slurm import runtime, spectra
from slurm.configuration import ScientificSpec
from tests.test_state_receipts import IndexedTransferChecks
from tests.test_state_workers import compare_rows, generated


class TransmissionWorkers(IndexedTransferChecks, TestCase):
    field = "amplitudes"

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root / "store"
        self.work = self.root / "work"
        self.frame = np.array([[1.0, 0.25j], [0.5, 0], [0, 1.0], [0.5j, 0.25]])

    def request(self, tasks=1, *, prefix=None, **changes):
        return ScientificSpec.create(
            simulation="transmission",
            ensemble=dict(name="GUE", N=6, seed=231, max_degree=0, dtype="complex128"),
            simulation_arguments=dict(
                fields=["amplitudes"],
                coordinate="raw",
                contacts=self.frame,
                multipliers=[0.0, 0.5, -0.5],
                energies=[0.5, 0.0, 0.5],
                pairs=[[0, 1, 1, 0]],
                columns=[0, 1],
            )
            | changes,
            directory=self.store,
            plot=False,
            tasks=tasks,
            prefix=prefix,
            realizs=3,
        )

    def rank(self, rank, tasks):
        with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(tasks)):
            return runtime.run_production_rank(self.work)

    def workers(self, tasks=5):
        self.spec = self.request(tasks)
        runtime.prepare_workspace(self.work, self.spec)
        return {rank: self.rank(rank, tasks) for rank in reversed(range(tasks))}

    def test_generated_signed_strengths_and_repeated_probes(self):
        spec = self.request(2)
        run, report = generated(self.root, "transmission", spec)
        self.assertEqual(report["ranks"], [(1, 2), (3,)])
        compare_rows(run, api.sample(spec.manifest.plan(), indices=[2, 1, 3], workers=1))
        self.assertEqual(run.amplitudes.shape, (3, 3, 3, 4))
        self.assertEqual(run.amplitudes.dtype, np.complex128)
        np.testing.assert_array_equal(run.amplitudes[:, 1], run.amplitudes[:, 2])
        np.testing.assert_array_equal(run.amplitudes[:, :, 0], run.amplitudes[:, :, 2])
        for slot, (a, b) in enumerate(run.plan.slots):
            np.testing.assert_array_equal(run.amplitudes[:, 0, :, slot], int(a == b))
        self.assertFalse(run.rows[0].amplitudes.flags.writeable)

    def test_missing_strength_or_exchanged_components_prevent_merge(self):
        path = self.workers(tasks=1)[0] / "amplitudes.npy"
        marker = path.with_name("receipt.json")
        original, payload = marker.read_bytes(), path.read_bytes()
        a = np.load(path, allow_pickle=False)
        _, job = runtime._load_job(self.work)
        (receipt,) = runtime._validate_production_ranks(self.work, self.spec, job)
        first, *rest = receipt.observations
        for fault, values in (
            ("missing sign", a[:, :2]),
            ("missing probe", a[:, :, :2]),
            ("exchanged components", a[..., ::-1]),
            ("duplicate draw", a[[0, 1, 1]]),
            ("reordered draws", a[::-1]),
            ("precision", a.astype("c8")),
            ("omission", a[:2]),
        ):
            np.save(path, np.ascontiguousarray(values), allow_pickle=False)
            record = json.loads(original)
            record["payloads"][path.name] = payload_hash(path)
            marker.write_text(json.dumps(record))
            self.reject(fault)
        for fault, index, value in (
            ("zero opening", (0, 0, 0), 2.0),
            ("missing amplitude", (1, 0, 1), np.nan),
            ("inconsistent signed opening", (2, 1, 0), 0.0),
        ):
            corrupted = a.copy()
            corrupted[(0, *index)] = value
            row = replace(first, amplitudes=corrupted[0])
            updated = replace(receipt, observations=(row, *rest))
            np.save(path, corrupted, allow_pickle=False)
            record = json.loads(original)
            record["payloads"][path.name] = payload_hash(path)
            record["checksum"] = sampling._checksum(updated)
            marker.write_text(json.dumps(record))
            self.reject(fault)
        marker.write_bytes(original)
        path.write_bytes(payload)
        with (
            patch.object(spectra, "_verify_publication", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            runtime.merge_production(self.work)
        self.assertEqual(path.read_bytes(), payload)
        run = self.repaired()
        np.testing.assert_array_equal(run.amplitudes, a)
        path = self.store / "objects" / run.id / path.name
        path.write_bytes(payload[:-1])
        with self.assertRaisesRegex(ValueError, "Damaged amplitudes"):
            api.load(run.id, store=self.store)

    def test_failed_worker_keeps_attempt_and_retry_uses_same_indices(self):
        spec = self.request(2)
        runtime.prepare_workspace(self.work, spec)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            self.rank(0, 3)
        rank = self.rank(1, 2)
        with (
            patch.object(sampling, "draw", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.rank(0, 2)
        self.reject("failed worker")
        (failure,) = self.work.rglob("failure.json")
        self.assertEqual(json.loads(failure.read_bytes())["assigned"], [1, 2])
        before = {p: p.read_bytes() for p in self.work.rglob("*") if p.is_file()}
        self.work = self.root / "retry"
        runtime.prepare_workspace(self.work, spec)
        self.rank(0, 2)
        retry = self.rank(1, 2)
        np.testing.assert_array_equal(
            np.load(rank / "amplitudes.npy"), np.load(retry / "amplitudes.npy")
        )
        run = self.repaired()
        compare_rows(run, api.sample(spec.manifest.plan(), indices=[1, 2, 3], workers=1))
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_failed_eigensystem_retains_key_and_reason(self):
        solve = solves.zheev

        def fail_second(*args, **kwargs):
            levels, vectors, status = solve(*args, **kwargs)
            return levels, vectors, 17 if solver.call_count == 2 else status

        with patch.object(solves, "zheev", side_effect=fail_second) as solver:
            ranks = self.workers()
        self.assertEqual(solver.call_count, 3)
        record = json.loads((ranks[1] / "receipt.json").read_bytes())
        self.assertEqual(record["rows"], record["failures"])
        with patch.object(solves, "eigensystem", side_effect=AssertionError):
            run = self.repaired()
        np.testing.assert_array_equal(run.valid, [True, False, True])
        row = run.rows[1]
        self.assertEqual((row.index, row.status, row.reason), (2, 17, "solver_status"))
        self.assertTrue(np.isnan(row.amplitudes).all())
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(solves, "amplitudes", side_effect=AssertionError),
        ):
            result = api.estimate(
                run,
                statistic=dict(kind="transmission", contrast=(1, 2)),
                uncertainty="delete_draw",
            )
            saved = api.load(api.attach(run, result), store=self.store)
        self.assertEqual((saved.attempted, saved.retained, saved.failed), (3, 2, 1))
        np.testing.assert_array_equal(saved.values["retained"], 2)
        np.testing.assert_array_equal(saved.values["delta_retained"], 2)
        np.testing.assert_array_equal(
            saved.point_status("T_se")[0], "insufficient_deletions"
        )
        np.testing.assert_array_equal(saved.point_status("T_se")[1], "ok")
        reference = api.sample(run.plan, indices=[1, 3], workers=1)
        for i, j in ((0, 0), (2, 1)):
            np.testing.assert_array_equal(
                run.rows[i].amplitudes, reference.rows[j].amplitudes
            )

    def test_membership_and_preparation_are_bound_before_pooling(self):
        plan = self.request().manifest.plan()
        run = api.save(api.sample(plan, indices=[1, 2], workers=1), store=self.store)
        with self.assertRaises(ValueError):
            api.pool([run, run])
        with self.assertRaises(ValueError):
            api.pool([run, api.sample(plan, indices=[2, 3], workers=1)])
        for settings in (
            dict(multipliers=[0.0, 0.5, 0.5]),
            dict(energies=[0.5, 0.5, 0.0]),
            dict(contacts=self.frame[:, ::-1]),
            dict(contacts=self.frame.conj()),
            dict(pairs=[[1, 0, 0, 1]]),
        ):
            with self.subTest(settings=settings):
                other = self.request(**settings).manifest.plan()
                self.assertNotEqual(plan.measurement_id, other.measurement_id)
                with self.assertRaises(ValueError):
                    self.request(prefix=run.id, **settings)
                with self.assertRaises(ValueError):
                    api.pool([run, api.sample(other, indices=[3], workers=1)])
