import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
from scipy.linalg import expm

from rmtpy import api, sampling
from slurm.configuration import ScientificSpec
from slurm.runtime import (
    merge_production,
    prepare_workspace,
    run_local,
    run_production_rank,
)
from tests.test_indexed_scheduler import generated_job


def request(root, indices, tasks, **ensemble):
    return ScientificSpec.create(
        simulation="spectra",
        ensemble={
            "name": "GOE",
            "N": 8,
            "max_degree": 0,
            "seed": 231,
            "stream": 0,
            **ensemble,
        },
        simulation_arguments={},
        indices=indices,
        tasks=tasks,
        directory=root,
        plot=False,
    )


def estimates(run):
    return api.estimate(
        run,
        statistic=dict(
            kind="power", times=[2.0, 0.0, 1.0, 0.125], window=None, coordinate="raw"
        ),
        uncertainty="delete_draw",
    )


def explicit_power(run, times):
    if run.plan.generation.law == "GSE":
        traces = []
        for row in run.rows:
            draw = api.draw(run.plan.sequence, index=row.index)
            assert draw.fingerprint == row.fingerprint
            h = draw.matrix.astype(complex)
            traces.append([np.trace(expm(-1j * t * h)) / len(h) for t in times])
        traces = np.asarray(traces)
    else:
        traces = np.exp(-1j * run.energies[:, :, None] * times).mean(axis=1)

    def statistics(rows):
        return np.stack([(abs(rows) ** 2).mean(axis=0), rows.var(axis=0, ddof=1)])

    deleted = np.stack(
        [statistics(np.delete(traces, i, axis=0)) for i in range(len(traces))]
    )
    return np.vstack([statistics(traces), deleted.std(axis=0) * np.sqrt(len(traces) - 1)])


def compare(run, root, indices):
    serial = api.save(api.sample(run.plan, indices=indices, workers=1), store=root)
    assert run.membership == serial.membership
    for row, expected in zip(run.rows, serial.rows, strict=True):
        assert row.index == expected.index
        assert row.key_digest == expected.key_digest
        assert row.fingerprint == expected.fingerprint
        assert row.coefficient_fingerprint == expected.coefficient_fingerprint
        assert row.status == expected.status
        np.testing.assert_array_equal(row.evidence, expected.evidence)
    np.testing.assert_array_equal(run.valid, serial.valid)
    np.testing.assert_array_equal(run.energies, serial.energies)
    merged = estimates(run)
    direct = estimates(serial)
    for name in ("ordinary", "connected", "ordinary_se", "connected_se"):
        np.testing.assert_array_equal(getattr(merged, name), getattr(direct, name))
    values = np.stack(
        [merged.ordinary, merged.connected, merged.ordinary_se, merged.connected_se]
    )
    oracle = explicit_power(serial, merged.times)
    phase = np.abs(serial.energies).max() * np.abs(merged.times).max()
    tolerance = 256 * np.finfo(float).eps * (1 + serial.plan.dimension + phase)
    np.testing.assert_allclose(values, oracle, atol=tolerance, rtol=0)
    return dict(
        observations=len(run.rows),
        ranks=[list(r.indices) for r in run.receipts],
        maximum_error=float(abs(values - oracle).max()),
        tolerance=float(tolerance),
    )


def generated_layouts(root):
    results = {}

    def run(indices, tasks, **ensemble):
        spec = request(root, indices, tasks, **ensemble)
        destination = generated_job(spec)
        reopened = api.load(destination.name, store=root)
        assert reopened.plan == spec.manifest.plan()
        assert len(reopened.receipts) == tasks
        for rank, receipt in enumerate(reopened.receipts):
            assert receipt.worker == rank
            assert receipt.indices == spec.assigned_indices(rank)
            assert json.loads(receipt.attempt)["scheduler"] == "slurm"
        return reopened

    for count, tasks in [(12, 1), (12, 2), (12, 3), (12, 4), (11, 4), (3, 5)]:
        indices = range(1, count + 1)
        sample = run(indices, tasks)
        results[f"{count}/{tasks}"] = compare(sample, root, indices)
        if tasks == 1:
            results["inputs"] = [row.fingerprint for row in sample.rows]
            results["levels"] = sample.energies.tolist()

    high = [1, 2**32 + 1, 2**63 + 3]
    results["high/GSE"] = compare(run(high, 2, name="GSE", seed=2**127 + 3), root, high)
    prefix = run(range(1, 6), 2)
    extension = run(range(6, 12), 3)
    continued = api.continue_sequence(prefix, sequence=prefix.plan.sequence, count=6)
    np.testing.assert_array_equal(extension.energies, continued.energies)
    pooled = api.save(api.pool([extension, prefix]), store=root)
    results["continued"] = compare(pooled, root, range(1, 12))
    return results


class ScheduledSpectraTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = directory / "result"
        self.workspace = directory / "work"
        self.spec = request(self.root, [29, 7], 3)

    def workers(self):
        prepare_workspace(self.workspace, self.spec)
        outputs = []
        for rank in range(3):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="3"):
                outputs.append(run_production_rank(self.workspace))
        return outputs

    def test_generated_reversed_layouts_sparse_and_continuation(self):
        generated_layouts(self.root)

    def test_local_spawn_and_spectral_plot(self):
        spec = attrs.evolve(
            self.spec, plot=True, plot_arguments={"times": [2.0, 1.0, 0.0, 0.25]}
        )
        destination = run_local(spec, workspace=self.workspace)
        run = api.load(destination.name, store=self.root)
        self.assertEqual(run.membership, ((231, 0, 7), (231, 0, 29)))
        self.assertEqual([r.indices for r in run.receipts], [(7,), (29,), ()])
        attempt = json.loads(run.allocations[0].attempt)
        self.assertEqual(attempt["scheduler"], "local")
        self.assertIsNone(attempt["job_id"])
        (plot,) = self.root.glob("*.png")
        self.assertEqual(api.load(plot.stem, store=self.root).parent_id, run.id)
        self.assertTrue(plot.read_bytes().startswith(b"\x89PNG"))

    def test_rank_faults_precede_publication(self):
        first, second, empty = self.workers()

        def reject():
            with (
                self.assertRaises(ValueError),
                patch.object(
                    api, "save", side_effect=AssertionError("Early publication")
                ),
            ):
                merge_production(self.workspace)
            self.assertTrue(self.workspace.exists())

        marker = empty / "receipt.json"
        content = marker.read_bytes()
        marker.unlink()
        reject()
        marker.write_bytes(content)
        marker = second / "receipt.json"
        content = marker.read_bytes()
        marker.write_bytes((first / "receipt.json").read_bytes())
        reject()
        for name, replacement in (
            ("observed", [7]),
            ("rank", True),
            ("plan", "foreign"),
            ("attempt", "foreign"),
            ("count", True),
            ("assigned", []),
            ("rows", []),
            ("inputs", "foreign"),
            ("environment", {}),
            ("checksum", "foreign"),
        ):
            with self.subTest(name=name):
                marker.write_text(json.dumps(json.loads(content) | {name: replacement}))
                reject()
        marker.write_bytes(content)
        (second / "energies.npy").write_bytes((first / "energies.npy").read_bytes())
        reject()

    def test_reopen_before_cleanup_retry_without_resampling(self):
        self.workers()

        def fail(*args, **kwargs):
            self.assertFalse(self.workspace.exists())
            raise ValueError("Independent reopen failed")

        with (
            patch.object(api, "load", side_effect=fail),
            self.assertRaisesRegex(ValueError, "Independent reopen"),
        ):
            merge_production(self.workspace)
        self.assertTrue(self.workspace.exists())
        with patch.object(
            sampling, "draw", side_effect=AssertionError("Unexpected draw")
        ):
            destination = merge_production(self.workspace)
            self.assertFalse(self.workspace.exists())
            run = api.load(destination.name, store=self.root)
            self.assertEqual(run.membership, ((231, 0, 7), (231, 0, 29)))
            marker = destination / "manifest.json"
            manifest = json.loads(marker.read_text())
            manifest["receipts"][0]["checksum"] = "changed"
            marker.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                api.load(destination.name, store=self.root)

    def test_failed_solver_keeps_status_and_exact_slot(self):
        with patch(
            "rmtpy.solves.dsyev",
            side_effect=[(np.arange(8.0), np.eye(8), 17), (np.arange(8.0), np.eye(8), 0)],
        ) as solver:
            self.workers()
        self.assertEqual(solver.call_count, 2)
        run = api.load(merge_production(self.workspace).name, store=self.root)
        np.testing.assert_array_equal(run.valid, [False, True])
        self.assertTrue(np.isnan(run.energies[0]).all())
        self.assertEqual(run.rows[0].reason, "solver_status")
        self.assertEqual(run.rows[0].status, 17)
        self.assertEqual(run.rows[0].index, 7)
        self.assertEqual(estimates(run).retained, 1)

    def test_mixed_ensemble_workers_match_native_inputs_and_serial_rows(self):
        for name in ("GUE", "GSE", "GOE", "BdGC", "BdGD", "Poisson", "SYK"):
            with self.subTest(ensemble=name):
                extra = (
                    {"q": 4, "parity": False}
                    if name == "SYK"
                    else {"eigvec_ensemble_flag": "GSE"}
                    if name == "Poisson"
                    else {}
                )
                spec = request(
                    self.root, range(1, 5), 3, name=name, dtype="complex64", **extra
                )
                prepare_workspace(self.workspace, spec)
                for rank in (2, 0, 1):
                    with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="3"):
                        run_production_rank(self.workspace)
                result = api.load(merge_production(self.workspace).name, store=self.root)
                self.assertEqual(result.plan.generation.precision, "float32")
                compare(result, self.root, spec.indices)

    def test_spectral_request_identity_and_capacity_precede_sampling(self):
        for name, value in (("plan_id", "foreign"), ("realizs", 4), ("indices", [7, 7])):
            spec = self.spec.to_dict()
            spec["manifest"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                ScientificSpec.from_dict(spec)
        for options in (
            {"coordinate": "other"},
            {"degree": 0, "coordinate": "fit"},
            {"window": {"kind": "gaussian", "center": 0.0, "width": -1}},
        ):
            with (
                self.subTest(options=options),
                self.assertRaises((TypeError, ValueError)),
            ):
                attrs.evolve(
                    self.spec, plot=True, plot_arguments={"times": [1.0], **options}
                )
        with patch("slurm.runtime.shutil.disk_usage") as capacity:
            capacity.return_value.free = 1
            with self.assertRaises(OSError):
                prepare_workspace(self.workspace, self.spec)
        self.assertFalse(self.workspace.exists())

    def test_saved_power_can_be_requested_without_rendering(self):
        self.spec = attrs.evolve(
            self.spec, plot=False, plot_arguments={"times": [1.0, 0.0]}
        )
        self.workers()
        with patch.object(
            api, "plot", side_effect=AssertionError("Unexpected rendering")
        ):
            run_directory = merge_production(self.workspace)
        (estimate,) = set(run_directory.parent.iterdir()) - {run_directory}
        power = api.load(estimate.name, store=self.root)
        self.assertEqual(power.parent_id, run_directory.name)
        np.testing.assert_array_equal(power.times, [1.0, 0.0])
        self.assertEqual(power.ordinary[1], 1.0)
