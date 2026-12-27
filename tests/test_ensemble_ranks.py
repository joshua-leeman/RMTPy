import io
import os
import subprocess
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble_resources, sampling
from rmtpy.ensemble_store import CapacityError
from slurm.cluster import SlurmConfig
from slurm.ensemble import (
    allocation,
    ensemble_scripts,
    memory_mib,
    render_ensemble_script,
)
from slurm.ensemble_ranks import receive, recover_exchange, send
from slurm.ensemble_runtime import capacity
from tests.test_ensemble_results import specification


class RankAllocation(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.scratch = root / "results", root / "work"
        self.store.mkdir()
        self.scratch.mkdir()
        self.plan = specification("delays")
        self.options = dict(count=7, store=self.store, scratch=self.scratch, workers=2)
        self.enterContext(patch.object(sampling, "draw", side_effect=AssertionError))

    def schedule(self, **kwargs):
        return api.plan_ensemble(self.plan, **(self.options | kwargs))

    def test_one_node_manual_continuation(self):
        with patch.object(os, "process_cpu_count", return_value=4):
            s = self.schedule()
        fresh, resume = ensemble_scripts(s)
        for script, flag in ((fresh, "false"), (resume, "true")):
            subprocess.run(["/bin/bash", "-n"], input=script, text=True, check=True)
            self.assertIn("--time=01:00:00", script)
            self.assertIn("--nodes=1", script)
            self.assertIn("--cpus-per-task=2", script)
            self.assertIn("--ntasks=2", script)
            self.assertIn('"resume":' + flag, script)
            self.assertIn(s.checksum, script)
            self.assertEqual(script.count("srun "), 1)
            for forbidden in ("sbatch", "squeue", "sacct", "scancel", "ssh "):
                self.assertNotIn(forbidden, script)

    def test_environment_setup_and_cpu_binding(self):
        config = SlurmConfig(
            tasks_per_node=2,
            memory="4GB",
            partition="batch",
            modules=("science",),
            module_purge=True,
            conda_env="simulation",
            cpu_bind="cores",
        )
        script = render_ensemble_script(self.schedule(), config)
        self.assertIn("--mem=4096M", script)
        self.assertIn("--partition=batch", script)
        self.assertIn("--cpu-bind=cores", script)
        self.assertLess(script.index("module purge"), script.index("module load science"))
        for name in (
            "NUMBA_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OMP_NUM_THREADS",
        ):
            self.assertGreater(
                script.index("export " + name + "=1"),
                script.index("conda activate simulation"),
            )
        for value in ("3.5G", "0", "1K"):
            with self.assertRaises(ValueError):
                memory_mib(value)

    def test_allocation_mismatch(self):
        for cfg in (SlurmConfig(), SlurmConfig(nodes=2), SlurmConfig(tasks_per_node=3)):
            with self.assertRaises(ValueError):
                render_ensemble_script(self.schedule(), cfg)
        s = self.schedule(budget=dict(cores=2, max_attempts=7))
        with self.assertRaises(CapacityError):
            render_ensemble_script(s, SlurmConfig(tasks_per_node=2, cpus_per_task=2))
        for attempts in (False, -1, 6, 8):
            with self.assertRaises((TypeError, ValueError)):
                render_ensemble_script(s, max_attempts=attempts)
        with self.assertRaises(ValueError):
            render_ensemble_script(s, resume=1)
        with self.assertRaises(MemoryError):
            render_ensemble_script(s, SlurmConfig(tasks_per_node=2, memory="32M"))
        with self.assertRaises(ValueError):
            self.schedule(scratch=None)
        with self.assertRaises(ValueError):
            self.schedule(scratch=self.store)
        s.request["count"] = 8
        with self.assertRaises(ValueError):
            render_ensemble_script(s)

    def test_rank_exchange_capacity(self):
        for budget in (
            dict(max_inodes=8),
            dict(max_bytes=self.schedule().selected["cost"]["peak_bytes"]),
        ):
            with self.assertRaises(CapacityError):
                render_ensemble_script(self.schedule(budget=budget))
        config, job = allocation(
            self.schedule(budget=dict(max_inodes=9)), None, False, None
        )
        self.assertEqual(config.tasks, 2)
        _, caps, limits, overhead = capacity(job)
        self.assertEqual(overhead["inodes"], 6)
        self.assertEqual(limits["max_inodes"], 3)
        self.assertEqual(caps["reserve"], 0.5)
        for detected in ((2**32, 8), (None, None)):
            with (
                patch("rmtpy.ensemble_store.available", return_value=detected),
                self.assertRaises(CapacityError),
            ):
                capacity(job)
        with (
            patch.object(
                ensemble_resources.psutil,
                "virtual_memory",
                return_value=ensemble_resources.psutil.virtual_memory()._replace(
                    available=32
                ),
            ),
            self.assertRaises(MemoryError),
        ):
            capacity(job)
        self.assertFalse(list(self.scratch.iterdir()))

    def test_wall_and_allocated_core_time(self):
        row = dict(
            workload=self.schedule().request["workload"],
            count=7,
            workers=2,
            threads=1,
            seconds=8.0,
            peak_memory=1024,
            retries=0,
            outcome="0" * 64,
            regime="fresh",
        )
        s = self.schedule(measurements=[row], budget=dict(seconds=70, core_seconds=123))
        self.assertIn("--time=00:01:01", render_ensemble_script(s))
        with self.assertRaises(CapacityError):
            render_ensemble_script(s, SlurmConfig(tasks_per_node=2, wall_time="00:00:08"))

    def test_messages_are_complete_canonical_and_bounded(self):
        stream = io.BytesIO()
        send(stream, ["job", 3])
        encoded = stream.getvalue()
        self.assertEqual(receive(io.BytesIO(encoded), len(encoded)), ["job", 3])
        for payload in (encoded.replace(b"job", b"Job"), b" " + encoded):
            with self.assertRaises(ValueError):
                receive(io.BytesIO(payload), 4096)
        with self.assertRaises(BrokenProcessPool):
            receive(io.BytesIO(encoded[:-1]), 4096)
        with self.assertRaises(ValueError):
            receive(io.BytesIO(encoded), 4)

    def test_hold_unconfirmed_or_unrelated_step(self):
        key = "a" * 64
        (self.scratch / ("ensemble-" + key)).mkdir()
        old = self.scratch / f"step-{key}_2_abcd1234"
        old.mkdir(mode=0o700)
        os.mkfifo(old / "out-0")
        with self.assertRaises(ValueError):
            recover_exchange(self.scratch, key)
        (old / "exit-1").touch()
        (old / "in-0").write_bytes(b"keep")
        with self.assertRaises(ValueError):
            recover_exchange(self.scratch, key)
        self.assertTrue((old / "out-0").is_fifo())
        self.assertEqual((old / "in-0").read_bytes(), b"keep")

    def test_empty_step_after_marker_cleanup(self):
        key = "b" * 64
        (self.scratch / ("ensemble-" + key)).mkdir()
        old = self.scratch / f"step-{key}_2_aaaa2233"
        old.mkdir(mode=0o700)
        recover_exchange(self.scratch, key)
        self.assertFalse(old.exists())

    def test_zero_attempts_only_need_coordinator(self):
        s = self.schedule(workers=1)
        fresh = allocation(s, None, False, None)[1]
        job = allocation(s, None, True, 0)[1]
        self.assertLess(job["required_memory"], fresh["required_memory"])
        with patch("rmtpy.ensemble_store.available", return_value=(0, 0)):
            self.assertEqual(capacity(job)[3], dict(bytes=0, inodes=0))

    def test_occupied_inodes_count_once(self):
        from rmtpy.ensemble import prepare
        from rmtpy.ensemble_store import identity
        from rmtpy.records import environment

        spec, _ = prepare(self.plan, count=7, system=environment(), scratch=self.scratch)
        folder = self.scratch / ("ensemble-" + identity(spec))
        folder.mkdir()
        (folder / "checkpoint.json").write_bytes(b"allocated")
        job = allocation(self.schedule(budget=dict(max_inodes=9)), None, True, 5)[1]
        with patch("rmtpy.ensemble_store.available", return_value=(2**32, 7)):
            self.assertEqual(capacity(job, launching=True)[3]["inodes"], 6)
        with (
            patch("rmtpy.ensemble_store.available", return_value=(2**32, 6)),
            self.assertRaises(CapacityError),
        ):
            capacity(job, launching=True)
