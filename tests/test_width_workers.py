import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, contacts, sampling, solves
from rmtpy.ensembles import GUE
from rmtpy.simulations.realizations import payload_hash
from slurm import runtime, spectra
from slurm.configuration import ScientificSpec
from tests.test_state_receipts import IndexedTransferChecks
from tests.test_state_workers import compare_rows, generated, size

ENSEMBLE = dict(name="GUE", N=6, seed=231, stream=0, dtype="complex128", max_degree=0)
MEASUREMENTS = dict(
    fields=["energies", "intensity"],
    coordinate="raw",
    states=[0, 3],
    channels=[0, 1],
    totals=True,
    multipliers=[1.0],
)
SERIES = dict(
    kind="widths",
    strength=0,
    state=0,
    channel=0,
    edges=[0.0, 0.1, 0.2, 0.3, 0.4],
    scale="raw",
)


def request(store, W, *, tasks=1, stream=0, settings=None, **layout):
    return ScientificSpec.create(
        simulation="widths",
        ensemble=ENSEMBLE | dict(stream=stream),
        simulation_arguments=MEASUREMENTS | dict(contacts=W) | (settings or {}),
        directory=store,
        plot=False,
        tasks=tasks,
        **layout,
    )


def estimates(run):
    for scale in ("raw", "mean", 0.75):
        for channel in (0, 1, "total"):
            args = SERIES | dict(
                channel=channel,
                scale=scale,
                contrast=dict(state=3, channel=1, strength=0),
            )
            yield api.estimate(run, statistic=args, uncertainty="delete_draw")


def layouts(root, W, label):
    store = root / "saved"
    reports = {}
    runs = {}

    def retain(name, run, report=None):
        run = api.load(run.id, store=store)
        runs[name] = run
        reports[name] = dict(
            report or {},
            parent=run.id,
            parents=run.parents,
            bytes=size(store / "objects" / run.id),
            membership=run.membership,
            measurement=run.plan.measurement_id,
            labels=run.plan.contacts.labels,
        )
        return run

    def job(name, tasks, **layout):
        run, report = generated(
            root, label + name, request(store, W, tasks=tasks, **layout)
        )
        return retain(name, run, report)

    def pool(name, *pieces):
        return retain(name, api.save(api.pool(pieces), store=store))

    plan = request(store, W, realizs=18).manifest.plan()
    serial = retain(
        "serial18",
        api.save(api.sample(plan, indices=range(1, 19), workers=1), store=store),
    )
    full = job("generated18", 4, realizs=18)
    first = job("prefix7", 2, realizs=7)
    tail = job("tail11", 3, realizs=11, prefix=first.id)
    assert [r.index for r in tail.rows] == list(range(8, 19))
    continued = pool("continued18", first, tail)
    pooled = pool("pooled18", tail, first)
    direct = list(estimates(serial))
    for run in (full, continued, pooled):
        compare_rows(run, serial)
        for reference, result in zip(direct, estimates(run), strict=True):
            assert reference.details == result.details
            assert reference.payload.keys() == result.payload.keys()
            for name, array in result.payload.items():
                np.testing.assert_array_equal(array, reference.payload[name], strict=True)
                if name != "edges":
                    np.testing.assert_array_equal(
                        result.point_status(name), reference.point_status(name)
                    )
            assert result.parent_id == run.id and not result.reference_ids
    if label == "mixed":
        sparse = job("sparse", 5, indices=[9, 2**53 + 5, 1], stream=17)
        assert [len(r.indices) for r in sparse.receipts] == [1, 1, 1, 0, 0]
        assert sparse.rows[0].fingerprint != full.rows[0].fingerprint
        compare_rows(
            sparse, api.sample(sparse.plan, indices=[1, 9, 2**53 + 5], workers=1)
        )
    (root / (label + ".json")).write_text(json.dumps(reports, indent=2))
    return runs


class WidthWorkers(IndexedTransferChecks, unittest.TestCase):
    field = "intensity"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = self.root / "output"
        self.work = self.root / "work"
        self.w = np.array([[1.0, 0], [0, 2], [1j, 0.5], [0.25, 0.25j]])

    def test_realized_columns_and_whole_draw_errors(self):
        frame = contacts.haar(
            ensemble=GUE(num_majoranas=6), channels=2, law="unitary", seed=93
        )
        runs = layouts(self.root, frame, "haar")
        np.testing.assert_array_equal(
            frame.matrix, runs["continued18"].plan.contacts.matrix
        )
        with self.assertRaises(ValueError):
            api.pool([runs["prefix7"], api.pool([runs["pooled18"]])])

    def workers(self, tasks=5):
        self.spec = request(self.store, self.w, realizs=3, tasks=tasks)
        runtime.prepare_workspace(self.work, self.spec)
        ranks = []
        for rank in range(tasks):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(tasks)):
                ranks.append(runtime.run_production_rank(self.work))
        return ranks

    def test_substitutions_and_interrupted_verification(self):
        ranks = self.workers()
        marker = ranks[0] / "receipt.json"
        original = marker.read_bytes()
        other = request(self.store, self.w[:, ::-1], realizs=3).manifest
        marker.write_text(json.dumps(json.loads(original) | dict(plan=other.plan_id)))
        self.reject("changed contact order")
        path = ranks[0] / "intensity.npy"
        raw = path.read_bytes()
        data = np.load(path)
        for fault, values in (
            ("transpose", data.swapaxes(-1, -2)),
            ("short", data[:, :, :1]),
            ("order", data[..., ::-1]),
            ("dtype", data.astype("f4")),
            ("trailing", data),
        ):
            meta = json.loads(original)
            np.save(path, np.ascontiguousarray(values))
            if fault == "trailing":
                path.write_bytes(raw + b"x")
            meta["payloads"][path.name] = payload_hash(path)
            marker.write_text(json.dumps(meta))
            self.reject(fault)
        marker.write_bytes(original)
        path.write_bytes(raw)
        with (
            patch.object(spectra, "_verify_publication", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            runtime.merge_production(self.work)
        self.assertTrue(path.exists())
        np.testing.assert_array_equal(self.repaired().intensity[:1], data)

    def test_failed_vector_solve_keeps_its_key(self):
        solve = solves.zheev

        def fail(*args, **kwargs):
            e, v, status = solve(*args, **kwargs)
            return e, v, 17 if solver.call_count == 2 else status

        with patch.object(solves, "zheev", side_effect=fail) as solver:
            self.workers(1)
        self.assertEqual(solver.call_count, 3)
        run = self.repaired()
        row = run.rows[1]
        self.assertEqual((row.index, row.reason, row.status), (2, "solver_status", 17))
        self.assertTrue(np.isnan(row.intensity).all())
        control = api.save(
            api.sample(run.plan, indices=(1, 3), workers=1), store=self.store
        )
        for actual, expected in zip(estimates(run), estimates(control), strict=True):
            self.assertEqual(actual.details["invalid_by_reason"], {"solver_status": 1})
            for k, v in actual.payload.items():
                np.testing.assert_array_equal(v, expected.payload[k])

    def test_plan_binding_capacity_and_prefix(self):
        spec = request(self.store, self.w, realizs=3)
        plan = spec.manifest.plan()
        self.w[:] = 0
        self.assertGreater(abs(plan.contacts.matrix).max(), 0)
        run = api.save(api.sample(plan, indices=(1, 2), workers=1), store=self.store)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for change in (
                dict(states=[3, 0]),
                dict(channels=[1, 0]),
                dict(multipliers=[0.5]),
                dict(contacts=plan.contacts.matrix[:, ::-1]),
                dict(totals=False),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    request(
                        self.store,
                        plan.contacts,
                        settings=change,
                        prefix=run.id,
                        realizs=2,
                    )
            for stream in (0, 1):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    request(
                        self.store,
                        plan.contacts,
                        prefix="0" * 64 if stream == 0 else run.id,
                        stream=stream,
                        realizs=1,
                    )
            with (
                patch("slurm.runtime.shutil.disk_usage") as free,
                self.assertRaises(OSError),
            ):
                free.return_value.free = 0
                runtime.prepare_workspace(self.work, spec)
            with (
                patch("rmtpy.plans.psutil.virtual_memory") as ram,
                self.assertRaises(MemoryError),
            ):
                ram.return_value.available = 0
                api.sample(plan, indices=(1,), workers=1)
            self.assertFalse(self.work.exists())
        swapped = replace(plan, channels=(1, 0))
        wrong = api.sample(swapped, indices=(3,), workers=1)
        with self.assertRaises(ValueError):
            api.pool([run, wrong])
