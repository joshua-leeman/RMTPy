import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, contacts, sampling
from rmtpy.families import resonances
from rmtpy.records import ResonanceResult
from rmtpy.simulations.realizations import payload_hash
from slurm import runtime, spectra
from slurm.configuration import ScientificSpec
from tests.test_state_receipts import IndexedTransferChecks
from tests.test_state_workers import compare_rows, generated


class ResonanceWorkers(IndexedTransferChecks, TestCase):
    field = "poles"

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root / "store"
        self.work = self.root / "work"
        self.columns = np.array([[1.0, 0.0], [0.0, 1j], [0.5, 0.25], [0.0, 0.5]])

    def request(self, *, tasks=1, settings=None, prefix=None, count=3, **changes):
        return ScientificSpec.create(
            simulation="resonances",
            ensemble=dict(name="GUE", N=6, seed=231, max_degree=0, dtype="complex128")
            | changes,
            simulation_arguments=dict(
                fields=["poles"],
                coordinate="raw",
                contacts=self.columns,
                multipliers=[0.5, 1.0],
            )
            | (settings or {}),
            directory=self.store,
            plot=False,
            tasks=tasks,
            prefix=prefix,
            realizs=count,
        )

    def workers(self, tasks=5):
        self.spec = self.request(tasks=tasks)
        runtime.prepare_workspace(self.work, self.spec)
        ranks = {}
        for rank in reversed(range(tasks)):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(tasks)):
                ranks[rank] = runtime.run_production_rank(self.work)
        return ranks

    def test_generated_openings_match_after_staging_removal(self):
        spec = self.request(tasks=5, settings=dict(multipliers=[0.0, 0.5, -0.5, 0.5]))
        run, report = generated(self.root, "openings", spec)
        self.assertEqual(report["ranks"], [(1,), (2,), (3,), (), ()])
        serial = api.sample(spec.manifest.plan(), indices=[3, 1, 2], workers=1)
        compare_rows(run, serial)
        for row in run.rows:
            self.assertTrue(row.valid)
            self.assertEqual(row.poles.dtype, np.complex128)
            self.assertEqual(row.evidence.dtype, np.float64)
            self.assertFalse(row.poles.flags.writeable)
            self.assertFalse(row.evidence.flags.writeable)
            for i in (2, 3):
                np.testing.assert_array_equal(row.poles[1], row.poles[i])
            self.assertTrue(np.all(resonances.opening(row, 0).widths == 0))
        self.assertEqual(
            sum(
                a.nbytes
                for a in (
                    run.energies,
                    run.poles,
                    np.stack([r.evidence for r in run.rows]),
                )
            ),
            run.plan.row_bytes * 3,
        )

    def test_partial_failure_is_retained_and_verified(self):
        lapack = resonances.zgeev

        def solve(*args, **kwargs):
            poles, left, right, status = lapack(*args, **kwargs)
            return poles, left, right, 17 if checked.call_count == 4 else status

        with patch.object(resonances, "zgeev", side_effect=solve) as checked:
            ranks = self.workers()
        self.assertEqual(checked.call_count, 6)
        meta = json.loads((ranks[1] / "receipt.json").read_text())
        self.assertEqual(meta["failures"], meta["rows"])
        with patch.object(resonances, "solve", side_effect=AssertionError):
            run = self.repaired()
        np.testing.assert_array_equal(run.valid, [True, False, True])
        row = run.rows[1]
        self.assertEqual((row.index, row.status, row.reason), (2, 17, "failed_opening"))
        self.assertTrue(resonances.opening(row, 0).valid)
        self.assertTrue(np.isnan(row.poles[1]).all())
        self.assertEqual(resonances.opening(row, 1).reason, "solver_status")
        expected = api.sample(run.plan, indices=[2], workers=1).rows[0]
        np.testing.assert_array_equal(row.poles[0], expected.poles[0])
        np.testing.assert_array_equal(row.evidence[0], expected.evidence[0])

    def test_contact_preparation_and_membership_are_bound(self):
        plan = self.request().manifest.plan()
        run = api.save(api.sample(plan, indices=[1, 2], workers=1), store=self.store)
        self.assertEqual(
            api.continue_sequence(run, sequence=plan.sequence, count=1).membership,
            ((231, 0, 3),),
        )
        with self.assertRaises(ValueError):
            api.sample(plan, indices=[3, 3], workers=1)
        with self.assertRaises(ValueError):
            api.pool([run, api.sample(plan, indices=[2, 3], workers=1)])
        with self.assertRaises(ValueError):
            api.pool([run, run])
        labeled = contacts.prepare(
            self.columns, ensemble=plan.generation, labels=["left", "right"]
        )
        for changes in (
            dict(settings=dict(contacts=labeled)),
            dict(settings=dict(contacts=self.columns[:, ::-1])),
            dict(settings=dict(contacts=self.columns.conj())),
            dict(settings=dict(multipliers=[-0.5, 1.0])),
            dict(settings=dict(multipliers=[1.0, 0.5])),
            dict(dtype="complex64"),
            dict(name="GOE"),
        ):
            with self.subTest(changes=changes):
                other = self.request(**changes).manifest.plan()
                self.assertNotEqual(other.measurement_id, plan.measurement_id)
                with self.assertRaises(ValueError):
                    api.pool([run, api.sample(other, indices=[3], workers=1)])
                with self.assertRaises(ValueError):
                    self.request(prefix=run.id, **changes)
        self.columns[:] = 0.0
        self.assertGreater(np.abs(plan.contacts.matrix).max(), 0.0)

    def test_corrupted_and_rehashed_poles_do_not_publish(self):
        rank = self.workers(tasks=1)[0]
        marker = rank / "receipt.json"
        original = marker.read_bytes()
        _, job = runtime._load_job(self.work)
        (receipt,) = runtime._validate_production_ranks(self.work, self.spec, job)
        first, *rest = receipt.observations
        for name in ("poles", "evidence"):
            path = rank / f"{name}.npy"
            content = path.read_bytes()
            a = np.load(path, allow_pickle=False)
            for fault, values in (
                ("precision", a.astype("c8" if name == "poles" else "f4")),
                ("missing pole", a[:, :, :-1]),
                ("trailing", a),
                ("forged", a.copy()),
                ("nonfinite", a.copy()),
            ):
                record = json.loads(original)
                if fault in ("forged", "nonfinite"):
                    values[0, 1, -1] = np.nan if fault == "nonfinite" else 100
                    forged = replace(
                        receipt, observations=(replace(first, **{name: values[0]}), *rest)
                    )
                    record["checksum"] = sampling._checksum(forged)
                np.save(path, np.ascontiguousarray(values))
                if fault == "trailing":
                    path.write_bytes(content + b"x")
                record["payloads"][path.name] = payload_hash(path)
                marker.write_text(json.dumps(record))
                self.reject((name, fault))
            marker.write_bytes(original)
            path.write_bytes(content)
        with (
            patch.object(spectra, "_verify_publication", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            runtime.merge_production(self.work)
        self.assertTrue(marker.exists())
        run = self.repaired()
        self.assertEqual(run.membership, ((231, 0, 1), (231, 0, 2), (231, 0, 3)))
        path = self.store / "objects" / run.id / "poles.npy"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Damaged poles"):
            api.load(run.id, store=self.store)

    def test_complex_result_has_independent_identity_and_status(self):
        plan = self.request().manifest.plan()
        run = api.save(api.sample(plan, indices=[1, 2, 3], workers=1), store=self.store)
        values = dict(
            amplitude=np.array([1j, np.nan], complex),
            mask=np.array([True, False]),
            counts=np.array([[2, 3], [0, 1]], dtype=np.int64),
        )
        result = ResonanceResult(
            parent_id=run.id,
            membership=run.membership,
            generation=plan.generation,
            retained=3,
            times=np.array([0.0, 1.0]),
            details=dict(reasons=dict(amplitude="unresolved_phase")),
            method="test",
            kind="resonances",
            values=values,
        )
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(resonances, "solve", side_effect=AssertionError),
        ):
            saved = api.load(api.attach(run, result), store=self.store)
            self.assertEqual(saved.parent_id, run.id)
            self.assertNotEqual(saved.id, run.id)
            for k, v in values.items():
                np.testing.assert_array_equal(saved.values[k], v, strict=True)
            self.assertEqual(
                saved.point_status("amplitude").tolist(), ["ok", "unresolved_phase"]
            )
            with self.assertRaises(ValueError):
                api.attach(run, replace(saved, method="changed"))
