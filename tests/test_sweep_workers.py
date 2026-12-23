import atexit
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, probes, sampling
from rmtpy.compounds import PoissonCompoundEnsemble
from rmtpy.ensembles import Poisson
from rmtpy.simulations.realizations import payload_hash
from rmtpy.theory.transmission import PreparedTransmission
from slurm import runtime
from slurm.cluster import SlurmConfig
from slurm.configuration import ScientificSpec
from slurm.script import render_job_script
from tests.test_probes import check_center, fail_grouped
from tests.test_state_receipts import IndexedTransferChecks
from tests.test_state_workers import compare_rows, generated, local_launcher


def forbid_placement():
    bind = patch.object(probes, "bind", side_effect=AssertionError("D8 rebind")).start()
    solve = patch.object(
        probes.placement, "solve", side_effect=AssertionError("D8 solve")
    ).start()

    @atexit.register
    def finish():
        path = Path(os.environ["TRACE"]) / f"placement-{os.getpid()}.json"
        path.write_text(json.dumps([bind.call_count, solve.call_count]))


def paired_request(store):
    ensemble = Poisson(
        num_majoranas=8,
        eigvec_ensemble_flag="GSE",
        seed=3,
        max_spectral_polynomial_degree=0,
    )
    contacts = PoissonCompoundEnsemble(
        ensemble=ensemble,
        num_open_channels=2,
        couplings=np.sqrt([2.0, 2.0]),
        symmetry_preserving_contacts=True,
    )
    return ScientificSpec.create(
        simulation="correlations",
        ensemble=dict(
            name="Poisson", N=8, eigvec_ensemble_flag="GSE", seed=3, max_degree=0
        ),
        simulation_arguments=dict(
            fields=["amplitudes"],
            coordinate="raw",
            contacts=contacts,
            multipliers=[1.0],
            pairs=[[0, 1, 0, 1]],
            gaps=[0.0, 0.5, 1.0],
            units="width",
            law="self_consistent",
        ),
        directory=store,
        realizs=8,
        tasks=3,
        plot=False,
    )


class SweepWorkers(IndexedTransferChecks, TestCase):
    field = "amplitudes"

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root / "store"
        self.work = self.root / "work"
        self.frame = np.eye(4, 3)

    def request(
        self, tasks=2, *, family="correlations", prefix=None, plot=False, **changes
    ):
        return ScientificSpec.create(
            simulation=family,
            ensemble=dict(name="GUE", N=6, seed=231, max_degree=0, dtype="complex128"),
            simulation_arguments=dict(
                fields=["amplitudes"],
                coordinate="raw",
                contacts=self.frame,
                multipliers=[0.5, 1.0],
                **(
                    dict(
                        pairs=[[0, 1, 1, 2]],
                        gaps=[1.0, 0.0, -1.0, 1.0],
                        units="spacing",
                        loss=0.2,
                    )
                    if family == "correlations"
                    else dict(directions=[[0, 1], [1, 0]])
                ),
            )
            | changes,
            directory=self.store,
            plot=plot,
            tasks=tasks,
            prefix=prefix,
            realizs=3,
        )

    def workers(self, tasks=5):
        self.spec = self.request(tasks)
        runtime.prepare_workspace(self.work, self.spec)
        ranks = {}
        for rank in reversed(range(tasks)):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(tasks)):
                ranks[rank] = runtime.run_production_rank(self.work)
        return ranks

    def test_failed_fast_solver_bound_once_and_preserved_on_all_ranks(self):
        with (
            patch.object(probes, "bind", wraps=probes.bind) as bind,
            patch.object(PreparedTransmission, "predict", fail_grouped),
        ):
            spec = paired_request(self.store)
            bind.assert_called_once()
        with (
            patch.object(probes, "bind", side_effect=AssertionError("Rebinding probes")),
            patch.object(
                probes.placement, "solve", side_effect=AssertionError("Recomputing width")
            ),
        ):
            saved = ScientificSpec.from_json(spec.to_json())
            plan = saved.manifest.plan()
            runtime.prepare_workspace(self.work, saved)
            for rank in (2, 0, 1):
                with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="3"):
                    runtime.run_production_rank(self.work)
            destination = runtime.merge_production(self.work)
            run = api.load(destination.name, store=self.store)
        self.assertEqual(run.plan.binding, plan.binding)
        self.assertEqual(
            [r.indices for r in run.receipts], [(1, 2, 3), (4, 5, 6), (7, 8)]
        )
        self.assertTrue(all(r.plan_id == plan.id for r in run.receipts))
        check_center(run.plan, forced=True)

    def test_generated_natural_and_forced_placement(self):
        for label, forced in (("natural", False), ("forced", True)):
            with self.subTest(label=label):
                self.check_generated_placement(label, forced)

    def check_generated_placement(self, label, forced):
        with (
            patch.object(probes, "bind", wraps=probes.bind) as bind,
            patch.object(PreparedTransmission, "predict", fail_grouped)
            if forced
            else nullcontext(),
            patch.object(sampling, "draw", side_effect=AssertionError) as draw,
        ):
            spec = paired_request(self.store)
            bind.assert_called_once()
            draw.assert_not_called()
        with (
            patch.object(probes, "bind", side_effect=AssertionError("D8 rebind")),
            patch.object(
                probes.placement, "solve", side_effect=AssertionError("D8 solve")
            ),
        ):
            plan = ScientificSpec.from_json(spec.to_json()).manifest.plan()
            check_center(plan, forced=forced)
            folder = self.root / label
            folder.mkdir()
            workspace = self.store / ".rmtpy-slurm" / label
            env = local_launcher(folder, workspace, spec.tasks)
            with (folder / "sitecustomize.py").open("a") as hook:
                hook.write(
                    "from tests.test_sweep_workers import forbid_placement\nforbid_placement()\n"
                )
            script = folder / "job.slurm"
            script.write_text(
                render_job_script(spec, SlurmConfig(tasks_per_node=spec.tasks))
            )
            process = subprocess.run(
                ["/bin/bash", str(script)],
                cwd=folder,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            for stage in ("prepare", "worker2", "worker1", "worker0", "merge", "reopen"):
                record = json.loads((folder / f"{stage}.json").read_text())
                audit = folder / f"placement-{record['pid']}.json"
                self.assertEqual(json.loads(audit.read_text()), [0, 0])
            destination = Path(process.stdout.splitlines()[-1])
            run = api.load(destination.name, store=self.store)
            self.assertEqual(run.plan.probe_record, plan.probe_record)
            self.assertEqual(run.plan.id, plan.id)
            self.assertEqual(
                [r.indices for r in run.receipts], [(1, 2, 3), (4, 5, 6), (7, 8)]
            )
            self.assertTrue(all(r.plan_id == plan.id for r in run.receipts))
            check_center(run.plan, forced=forced)

    def test_generated_signed_and_directed_plots(self):
        for family in ("correlations", "enhancement"):
            spec = self.request(family=family, plot=True)
            run, _ = generated(self.root, family, spec)
            compare_rows(
                run, api.sample(spec.manifest.plan(), indices=[1, 2, 3], workers=1)
            )
            self.assertEqual(run.amplitudes.shape, (3, *run.plan.amplitude_shape))
            self.assertEqual(
                run.amplitudes.shape[-1], 2 if family == "correlations" else 5
            )
            if family == "correlations":
                np.testing.assert_array_equal(
                    run.amplitudes[:, :, 0], run.amplitudes[:, :, 2, ::-1]
                )
            self.assertEqual(
                self.request(family=family, prefix=run.id).indices, (4, 5, 6)
            )
        self.assertEqual(len(list(self.store.glob("*.png"))), 2)

    def test_requests_cannot_replace_prepared_bindings(self):
        spec = self.request()
        with self.assertRaises(ValueError):
            self.request(binding=spec.manifest.plan().binding)
        for field in ("missing", "units", "energies", "shift"):
            data = json.loads(spec.to_json())
            request = data["manifest"]["measurements"]
            if field == "missing":
                del request["binding"]
            elif field == "energies":
                request["binding"]["energies"][0][0].reverse()
            elif field == "units":
                request["units"] = "energy"
            else:
                request["binding"]["shift"] = 0.7
            with (
                patch.object(probes, "bind", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                ScientificSpec.from_dict(data)

    def test_incompatible_units_sign_shift_and_profiles(self):
        plan = self.request().manifest.plan()
        run = api.save(api.sample(plan, indices=[1, 2], workers=1), store=self.store)
        for change in (
            dict(gaps=[-1.0, 0.0, 1.0, 1.0]),
            dict(units="energy"),
            dict(loss=0.3),
            dict(contacts=self.frame[:, ::-1]),
            dict(pairs=[[1, 2, 0, 1]]),
        ):
            with self.assertRaises(ValueError):
                self.request(prefix=run.id, **change)
            other = self.request(**change).manifest.plan()
            with self.assertRaises(ValueError):
                api.pool([run, api.sample(other, indices=[3], workers=1)])
        for indices in ([1], [2, 3]):
            with self.assertRaises(ValueError):
                api.pool([run, api.sample(plan, indices=indices, workers=1)])

    def test_rehashed_swapped_probes_slots_or_missing_gaps(self):
        directory = self.workers(tasks=1)[0]
        marker = directory / "receipt.json"
        path = directory / "amplitudes.npy"
        original = marker.read_bytes()
        payload = path.read_bytes()
        a = np.load(path, allow_pickle=False)
        for fault, values in (
            ("endpoints", a[:, :, :, ::-1]),
            ("missing gap", a[:, :, :-1]),
            ("slots", a[..., ::-1]),
            ("draws", a[::-1]),
        ):
            np.save(path, np.ascontiguousarray(values), allow_pickle=False)
            record = json.loads(original)
            record["payloads"][path.name] = payload_hash(path)
            marker.write_text(json.dumps(record))
            self.reject(fault)
        path.write_bytes(payload)
        marker.write_bytes(original)
        np.testing.assert_array_equal(self.repaired().amplitudes, a)

    def test_failed_worker_and_retry_preserve_first_attempt(self):
        spec = self.request(family="enhancement")
        runtime.prepare_workspace(self.work, spec)
        with (
            patch.dict(os.environ, SLURM_PROCID="0", SLURM_NTASKS="3"),
            patch.object(sampling, "draw", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            runtime.run_production_rank(self.work)
        with (
            patch.dict(os.environ, SLURM_PROCID="0", SLURM_NTASKS="2"),
            patch.object(sampling, "draw", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            runtime.run_production_rank(self.work)
        self.reject("failed rank")
        (failure,) = self.work.rglob("failure.json")
        self.assertEqual(json.loads(failure.read_bytes())["assigned"], [1, 2])
        before = {p: p.read_bytes() for p in self.work.rglob("*") if p.is_file()}
        self.work = self.root / "retry"
        runtime.prepare_workspace(self.work, spec)
        for rank in (1, 0):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="2"):
                runtime.run_production_rank(self.work)
        compare_rows(
            self.repaired(),
            api.sample(spec.manifest.plan(), indices=[1, 2, 3], workers=1),
        )
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
