import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rmtpy import api
from rmtpy.simulations import Simulation
from slurm.cluster import SlurmConfig
from slurm.configuration import ScientificSpec
from slurm.runtime import (
    COMPLETE_MARKER,
    PRODUCTION_DIRECTORY_NAME,
    SPEC_FILE_NAME,
    load_spec,
    merge_production,
    prepare_workspace,
    run_local,
    run_production_rank,
)
from slurm.script import render_job_script, write_job_script


def generated_job(spec: ScientificSpec, *, job_id: str = "offline-v02") -> Path:
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        launcher = directory / "srun"
        launcher.write_text(
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "for rank in reversed(range(int(os.environ['SLURM_NTASKS']))):\n"
            "    environment = dict(os.environ, SLURM_PROCID=str(rank))\n"
            "    subprocess.run(sys.argv[1:], env=environment, check=True)\n"
        )
        launcher.chmod(0o700)
        (directory / "python").symlink_to(sys.executable)
        for utility in ("uname", "file"):
            if path := shutil.which(utility):
                (directory / utility).symlink_to(path)
        script = write_job_script(
            directory / "test.slurm",
            render_job_script(spec, SlurmConfig(tasks_per_node=spec.tasks)),
            log_directory=directory / "logs",
        )
        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in ("BASH_ENV", "ENV")
            and not name.startswith(("BASH_FUNC_", "SLURM_"))
        }
        environment.update(
            PATH=str(directory),
            SLURM_SUBMIT_DIR=str(Path.cwd()),
            SLURM_JOB_ID=job_id,
            SLURM_NTASKS=str(spec.tasks),
        )
        if (
            shutil.which("srun", path=environment["PATH"]) != str(launcher)
            or shutil.which("python", path=environment["PATH"])
            != str(directory / "python")
            or not (directory / "python").samefile(sys.executable)
        ):
            raise AssertionError("Unexpected local launcher")
        result = subprocess.run(
            ["/bin/bash", str(script)], env=environment, capture_output=True, text=True
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        workspace = Path(spec.directory) / ".rmtpy-slurm" / job_id
        if workspace.exists():
            raise AssertionError("Generated job did not finish cleanup")
        return Path(result.stdout.strip().splitlines()[-1])


def fixture(directory, family="time-delay-statistics", **request):
    settings = {
        "spectra": {},
        "widths": dict(
            fields=["energies", "intensity"],
            coordinate="raw",
            contacts=[[1.0, 0.0], [0.0, 1.0]] + [[0.0, 0.0]] * 6,
            states=[0, 1],
            channels=[0, 1],
            multipliers=[1.0],
            totals=True,
        ),
        "resonances": {
            "fields": ["poles"],
            "coordinate": "raw",
            "contacts": [[1.0, 0.0], [0.0, 1.0]] + [[0.0, 0.0]] * 6,
            "multipliers": [1.0],
        },
        "enhancement": dict(
            coordinate="raw",
            fields=["amplitudes"],
            contacts=[[1.0, 0.0], [0.0, 1.0]] + [[0.0, 0.0]] * 6,
            directions=[[0, 1]],
            multipliers=[0.25, 0.7],
        ),
        "time-delay-statistics": {"energies": [-0.25, 0.0, 0.25]},
        "transmission": dict(
            fields=["amplitudes"],
            coordinate="raw",
            contacts=[[0.7, 0.0], [0.0, 0.7]] + [[0.0, 0.0]] * 6,
            multipliers=[1.0],
            energies=[-0.31, 0.17, 0.42],
            pairs=[[0, 0, 0, 0]],
        ),
        "correlations": dict(
            coordinate="raw",
            fields=["amplitudes"],
            contacts=[[1.0, 0.0], [0.0, 1.0]] + [[0.0, 0.0]] * 6,
            pairs=[[0, 0, 0, 0]],
            gaps=[0.0, 0.05, 0.1],
            multipliers=[1.0],
        ),
    }
    return ScientificSpec.create(
        simulation=family,
        ensemble={"name": "GOE", "N": 8, "max_degree": 0, "seed": 231, "stream": 0},
        compound=None
        if family
        in (
            "spectra",
            "widths",
            "resonances",
            "transmission",
            "enhancement",
            "correlations",
        )
        else {"Nf": 1, "v": 0.7},
        simulation_arguments=settings[family],
        directory=directory,
        plot=False,
        **request,
    )


class GeneratedSchedulerTests(unittest.TestCase):
    def test_generated_families_reopen_after_workspace_removal(self):
        layouts = {
            "spectra": [[1], [2], [3], [], []],
            "enhancement": [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11]],
            "resonances": [[1, 2], [3, 4]],
            "widths": [[1, 2], [3, 4]],
            "correlations": [[1, 2], [3, 4]],
            "time-delay-statistics": [[1, 2], [3, 4]],
            "transmission": [[1, 2], [3, 4]],
        }
        for family, layout in layouts.items():
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                total = sum(map(len, layout))
                spec = fixture(
                    Path(root) / "output", family, realizs=total, tasks=len(layout)
                )
                destination = generated_job(spec)
                if family in (
                    "spectra",
                    "widths",
                    "resonances",
                    "transmission",
                    "enhancement",
                    "correlations",
                ):
                    run = api.load(destination.name, store=spec.directory)
                    self.assertEqual(run.plan, spec.manifest.plan())
                    self.assertEqual([list(r.indices) for r in run.receipts], layout)
                    self.assertEqual(
                        [[row.index for row in r.observations] for r in run.receipts],
                        layout,
                    )
                    self.assertEqual(
                        [len(r.observations) for r in run.receipts],
                        list(map(len, layout)),
                    )
                    serial = api.sample(
                        spec.manifest.plan(), indices=spec.indices, workers=1
                    )
                    if family == "resonances":
                        from tests.test_state_workers import compare_rows

                        compare_rows(run, serial)
                        self.assertEqual(len(run.rows), total)
                        self.assertTrue(all(row.valid for row in run.rows))
                        self.assertEqual(
                            [bool(r.observations) for r in run.receipts],
                            list(map(bool, layout)),
                        )
                    if family in ("transmission", "enhancement", "correlations"):
                        import numpy as np

                        np.testing.assert_array_equal(run.amplitudes, serial.amplitudes)
                    if family == "widths":
                        import numpy as np

                        np.testing.assert_array_equal(run.intensity, serial.intensity)
                    self.assertEqual(run.membership, serial.membership)
                    self.assertEqual(
                        [r.fingerprint for r in run.rows],
                        [r.fingerprint for r in serial.rows],
                    )
                    continue
                restored = Simulation.load(destination)
                self.assertEqual(
                    restored.manifest.configuration, spec.manifest.configuration
                )
                self.assertEqual(restored.realizs, total)
                distributed = restored.manifest.execution["distributed"]
                receipts = distributed["receipts"]
                self.assertEqual([item["assigned"] for item in receipts], layout)
                self.assertEqual([item["observed"] for item in receipts], layout)
                self.assertEqual(
                    [item["count"] for item in receipts], list(map(len, layout))
                )
                self.assertEqual(
                    [bool(item["payloads"]) for item in receipts], list(map(bool, layout))
                )
                (sequence,) = restored.manifest.rng["sequences"]
                self.assertEqual(
                    [draw["index"] for draw in sequence["draws"]],
                    list(range(1, total + 1)),
                )
                self.assertTrue(all(data.realizs == total for data in restored))
                serial = spec.create_simulation()
                serial.execute()
                self.assertEqual(
                    sequence["draws"], serial.manifest.rng["sequences"][0]["draws"]
                )

    def test_large_words_and_sparse_assignments(self):
        with tempfile.TemporaryDirectory() as root:
            spec = ScientificSpec.create(
                simulation="spectra",
                ensemble={
                    "name": "GOE",
                    "N": 8,
                    "max_degree": 0,
                    "seed": 2**127 + 231,
                    "stream": 2**110 + 19,
                },
                simulation_arguments={},
                directory=Path(root) / "output",
                indices=[2**32 + 1, 1, 2**32 - 1],
                tasks=2,
                plot=False,
            )
            merged = api.load(generated_job(spec).name, store=spec.directory)
            self.assertEqual(
                [list(r.indices) for r in merged.receipts], [[1, 2**32 - 1], [2**32 + 1]]
            )
            sequence = merged.plan.sequence
            self.assertEqual(sequence.master_seed, 2**127 + 231)
            self.assertEqual(sequence.stream, 2**110 + 19)
            self.assertEqual(len({row.key_digest for row in merged.rows}), 3)


class SchedulerValidationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.spec = fixture(self.root / "result", tasks=3, indices=[29, 7])
        self.workspace = self.root / "work"

    def workers(self):
        prepare_workspace(self.workspace, self.spec)
        outputs = []
        for rank in range(self.spec.tasks):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="3"):
                if rank == 2:
                    with patch.object(
                        ScientificSpec,
                        "create_simulation",
                        side_effect=AssertionError("Empty rank simulated"),
                    ):
                        outputs.append(run_production_rank(self.workspace))
                else:
                    outputs.append(run_production_rank(self.workspace))
        return outputs

    def reject(self):
        with (
            self.assertRaises(ValueError),
            patch.object(
                Simulation, "aggregate", side_effect=AssertionError("Early merge")
            ),
        ):
            merge_production(self.workspace)
        self.assertTrue(self.workspace.is_dir())
        self.assertFalse(Path(self.spec.directory).exists())

    def test_local_workers_share_the_sparse_allocation_and_include_empty_ranks(self):
        with patch.dict(os.environ, SLURM_JOB_ID="irrelevant", SLURM_NTASKS="999"):
            destination = run_local(self.spec, workspace=self.workspace)
        self.assertFalse(self.workspace.exists())
        restored = Simulation.load(destination)
        distributed = restored.manifest.execution["distributed"]
        self.assertEqual(distributed["scheduler"], "local")
        self.assertIsNone(distributed["job_id"])
        self.assertEqual(
            [r["assigned"] for r in distributed["receipts"]], [[7], [29], []]
        )
        serial = self.spec.create_simulation()
        serial.execute()
        self.assertEqual(restored.manifest.rng, serial.manifest.rng)

    def test_reject_invalid_requests_before_drawing(self):
        for request in (
            {},
            {"indices": [1], "realizs": 1},
            {"indices": []},
            {"indices": [1, 1]},
            {"indices": [True]},
            {"indices": [2**64]},
            {"indices": [0]},
            {"realizs": False},
            {"realizs": 2**64},
        ):
            with (
                self.subTest(request=request),
                self.assertRaises((ValueError, TypeError)),
            ):
                fixture("unused", tasks=2, **request)

    def test_modified_spec_or_job_cannot_use_workspace(self):
        prepare_workspace(self.workspace, self.spec)
        self.assertEqual(load_spec(self.workspace), self.spec)
        with patch.dict(os.environ, SLURM_JOB_ID="copied"), self.assertRaises(ValueError):
            load_spec(self.workspace)
        path = self.workspace / SPEC_FILE_NAME
        original = json.loads(path.read_text())
        original["directory"] = str(self.root / "foreign")
        path.write_text(json.dumps(original))
        self.reject()

    def test_missing_empty_duplicate_rank_and_foreign_receipts_fail(self):
        *_, empty = self.workers()
        missing = empty / COMPLETE_MARKER
        original = missing.read_bytes()
        missing.unlink()
        self.reject()
        missing.write_bytes(original)
        production = self.workspace / PRODUCTION_DIRECTORY_NAME
        first = production / "job_0_outputs" / COMPLETE_MARKER
        second = production / "job_1_outputs" / COMPLETE_MARKER
        original = second.read_bytes()
        second.write_bytes(first.read_bytes())
        self.reject()
        for name, replacement in (
            ("attempt", "foreign"),
            ("rank", 0),
            ("rank", True),
            ("count", True),
            ("assigned", [7]),
            ("observed", [7]),
            ("inputs", "foreign"),
            ("environment", {}),
            ("plan", "foreign"),
            ("failures", [{"index": 29}]),
        ):
            with self.subTest(name=name):
                receipt = json.loads(original)
                receipt[name] = replacement
                second.write_text(json.dumps(receipt))
                self.reject()
        second.write_bytes(original)
        self.assertTrue((self.workspace / "merge-errors.log").is_file())
        self.assertEqual(Simulation.load(merge_production(self.workspace)).realizs, 2)

    def test_foreign_payload_preserves_work(self):
        left, right, _ = self.workers()
        original = next(
            p
            for p in left.rglob("*.npz")
            if p.read_bytes() != (right / p.relative_to(left)).read_bytes()
        )
        foreign = right / original.relative_to(left)
        self.assertNotEqual(original.read_bytes(), foreign.read_bytes())
        original.write_bytes(foreign.read_bytes())
        self.reject()

    def test_failed_reopen_prevents_publication_and_cleanup(self):
        self.workers()
        original = Simulation.load

        def fail_staging(directory):
            if Path(directory).is_relative_to(self.spec.directory):
                raise ValueError("Unreadable aggregate")
            return original(directory)

        with (
            patch.object(Simulation, "load", side_effect=fail_staging),
            self.assertRaisesRegex(ValueError, "Unreadable aggregate"),
        ):
            merge_production(self.workspace)
        self.assertFalse(list(Path(self.spec.directory).rglob("manifest.json")))
        self.assertTrue(self.workspace.exists())
        self.assertEqual(Simulation.load(merge_production(self.workspace)).realizs, 2)

    def test_solver_failure_retains_status_and_assignment(self):
        import numpy as np

        from rmtpy.solves import SolveError

        prepare_workspace(self.workspace, self.spec)
        with (
            patch.dict(os.environ, SLURM_PROCID="1", SLURM_NTASKS="3"),
            patch(
                "rmtpy.solves.dsyev", return_value=(np.arange(8.0), np.eye(8), 17)
            ) as solver,
            self.assertRaises(SolveError),
        ):
            run_production_rank(self.workspace)
        solver.assert_called_once()
        directory = self.workspace / PRODUCTION_DIRECTORY_NAME / "job_1_outputs"
        failure = json.loads((directory / "failure.json").read_text())
        self.assertEqual(failure["assigned"], [29])
        (attempt,) = failure["evidence"]["failures"]
        self.assertEqual(attempt["index"], 29)
        self.assertEqual(attempt["status"], 17)
        self.assertEqual(attempt["reason"], "solver_status")
        self.assertFalse((directory / COMPLETE_MARKER).exists())
        self.reject()

    def test_measurement_and_environment_checked_before_sampling(self):
        prepare_workspace(self.workspace, self.spec)
        other = fixture(self.root / "other", tasks=1, realizs=1).create_simulation()
        other.manifest.rng["measurement"] = "foreign"
        with (
            patch.dict(os.environ, SLURM_PROCID="1", SLURM_NTASKS="3"),
            patch.object(ScientificSpec, "create_simulation", return_value=other),
            patch.object(
                Simulation, "execute", side_effect=AssertionError("Unexpected sampling")
            ),
            self.assertRaisesRegex(ValueError, "measurement"),
        ):
            run_production_rank(self.workspace)
        with (
            patch.dict(
                os.environ, SLURM_PROCID="0", SLURM_NTASKS="3", OMP_NUM_THREADS="999"
            ),
            patch.object(
                ScientificSpec,
                "create_simulation",
                side_effect=AssertionError("Unexpected sampling"),
            ),
            self.assertRaisesRegex(ValueError, "environment"),
        ):
            run_production_rank(self.workspace)
        self.reject()

    def test_changed_reference_is_rejected_before_sampling(self):
        spec = fixture(self.root / "result", "resonances", tasks=2, realizs=3)
        prepare_workspace(self.workspace, spec)
        reference = self.workspace / "weisskopf_reference.npz"
        self.assertFalse(reference.exists())
        reference.write_bytes(b"changed")
        with (
            patch.dict(os.environ, SLURM_PROCID="0", SLURM_NTASKS="2"),
            self.assertRaisesRegex(ValueError, "reference"),
        ):
            run_production_rank(self.workspace)
        self.reject()
        self.assertEqual(reference.read_bytes(), b"changed")

    def test_no_cleanup_of_unowned_files(self):
        self.workers()
        extra = self.workspace / "unrelated"
        extra.write_bytes(b"keep")
        self.reject()
        self.assertEqual(extra.read_bytes(), b"keep")

    def test_reopen_rejects_modified_distributed_receipt(self):
        self.workers()
        destination = merge_production(self.workspace)
        path = destination / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["execution"]["distributed"]["receipts"][0]["observed"] = [29]
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            Simulation.load(destination)
